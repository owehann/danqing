"""Rendered Raster Pixel Forensics & Dual-Transport VLM Audit (`audit-vlm`) for Danqing.

Closes D-Gap 1..4 on rendered raster outputs (.png/.jpg/.tif) using:
  1. Fast deterministic raster geometry checks (`audit_png_pixel_geometry`):
     - `RASTER_BORDER_INK_CLIPPING`: foreground ink colliding with outer 2px edges (>= 12 edge px)
     - `RASTER_BLANK_CANVAS_COLLAPSE`: > 96% uniform background canvas
  2. Dual-transport multimodal Gemini Vision inspection (`DualTransportVisionClient`):
     - `vertex`: GCP Vertex AI (`aiplatform.googleapis.com`) using ADC/metadata/gcloud access token
     - `gemini_api`: AI Studio (`generativelanguage.googleapis.com`) using `GEMINI_API_KEY`
     - Enforces `max_calls` and `max_est_usd` cost circuit breakers.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

_GCLOUD_CANDIDATES = (
    str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud"),
    "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
    "/opt/homebrew/bin/gcloud",
    "/usr/local/bin/gcloud",
    "gcloud",
)

# Conservative USD / 1M-token rates for Gemini 2.5 & Gemini 4 circuit breaking
_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "flash_lite": (0.10, 0.40),
    "flash": (0.30, 2.50),
    "hydrogen": (0.35, 2.50),
    "neon": (1.25, 10.00),
    "carbon": (2.00, 12.00),
    "pro": (1.25, 10.00),
}
_SUSPENDED_GCP_PROJECTS: set[str] = set()
_MAX_SAFE_CONCURRENCY = 6


def _get_blocked_gcp_projects() -> set[str]:
    """Return blocked/suspended GCP project IDs from env or ~/.env without hardcoding account IDs."""
    blocked = set(_SUSPENDED_GCP_PROJECTS)
    raw_env = os.environ.get("DANQING_BLOCKED_GCP_PROJECTS", "").strip()
    if not raw_env:
        env_path = Path.home() / ".env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() == "DANQING_BLOCKED_GCP_PROJECTS":
                    raw_env = v.strip().strip("'\"")
                    break
    for item in raw_env.split(","):
        tok = item.strip()
        if tok:
            blocked.add(tok)
    return blocked

_VLM_ISSUE_RULE_MAP = {
    "text_element_occlusion": "VLM_TEXT_ELEMENT_OCCLUSION",
    "edge_clipping": "VLM_EDGE_CLIPPING",
    "schematic_arrow_contradiction": "VLM_SCHEMATIC_ARROW_CONTRADICTION",
    "data_caption_mismatch": "VLM_DATA_CAPTION_MISMATCH",
    "truncated_or_deceptive_axis": "VLM_TRUNCATED_OR_DECEPTIVE_AXIS",
    "low_contrast_text": "VLM_LOW_CONTRAST_TEXT",
}


def _resolve_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from environment or ~/.env without ever logging it."""
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    if val:
        return val
    env_path = Path.home() / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip("'\"")
    return ""


def _resolve_gcp_project() -> str:
    """Resolve GCP project ID from env or local gcloud configuration."""
    for key in ("GCP_PROJECT_ID", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    # Check GCE/Cloud Run metadata server quickly when running in GCP
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            proj = resp.read().decode("utf-8", errors="replace").strip()
            if proj:
                return proj
    except (OSError, urllib.error.URLError, TimeoutError, ValueError):
        pass
    for gc_bin in _GCLOUD_CANDIDATES:
        if gc_bin != "gcloud" and not Path(gc_bin).exists():
            continue
        try:
            proc = subprocess.run(
                [gc_bin, "config", "get-value", "project"],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            proj = proc.stdout.strip()
            if proc.returncode == 0 and proj and proj != "(unset)":
                return proj
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return ""


def _resolve_vertex_access_token() -> str:
    """Resolve GCP OAuth access token from env, Cloud Run metadata, or local gcloud."""
    tok = os.environ.get("GCP_ACCESS_TOKEN", "").strip()
    if tok:
        return tok
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("access_token"):
                return str(data["access_token"]).strip()
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
        pass
    for gc_bin in _GCLOUD_CANDIDATES:
        if gc_bin != "gcloud" and not Path(gc_bin).exists():
            continue
        try:
            proc = subprocess.run(
                [gc_bin, "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=12.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return ""


def _extract_json_block(text: str) -> dict[str, Any]:
    """Parse JSON object from plain JSON or fenced ```json response."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return {"issues": [], "parse_error": "unparseable_json_response", "raw_excerpt": raw[:300]}


def audit_png_pixel_geometry(
    image_path: str | Path,
    *,
    border_px: int = 2,
    edge_clip_min_pixels: int = 12,
    blank_bg_threshold: float = 0.995,
) -> list[dict[str, Any]]:
    """Run deterministic pixel-level border clipping and blank-canvas collapse checks on a raster figure."""
    p = Path(image_path).expanduser().resolve()
    findings: list[dict[str, Any]] = []
    if not p.is_file():
        findings.append(
            {
                "rule_code": "RASTER_FILE_MISSING",
                "severity": "CRITICAL",
                "line": 1,
                "file": p.name,
                "detail": f"Raster image not found: {p}",
            }
        )
        return findings

    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.int16)

    h, w, _ = arr.shape
    if h < 16 or w < 16:
        findings.append(
            {
                "rule_code": "RASTER_BLANK_CANVAS_COLLAPSE",
                "severity": "CRITICAL",
                "line": 1,
                "file": p.name,
                "detail": f"Raster dimensions too small ({w}x{h} px) for scientific figure",
            }
        )
        return findings

    corners = np.vstack([arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]])
    bg_rgb = np.median(corners, axis=0)
    dist = np.abs(arr - bg_rgb).max(axis=2)
    fg = dist > 35

    fg_frac = float(np.mean(fg))
    if fg_frac < (1.0 - blank_bg_threshold):
        findings.append(
            {
                "rule_code": "RASTER_BLANK_CANVAS_COLLAPSE",
                "severity": "CRITICAL",
                "line": 1,
                "file": p.name,
                "detail": (
                    f"Rendered canvas is {(1.0 - fg_frac) * 100:.2f}% uniform background "
                    f"(> {blank_bg_threshold * 100:.1f}% limit); check failed/empty plot render"
                ),
            }
        )

    bp = max(1, min(border_px, min(h, w) // 8))
    edges = {
        "top": int(np.sum(fg[:bp, :])),
        "bottom": int(np.sum(fg[h - bp :, :])),
        "left": int(np.sum(fg[:, :bp])),
        "right": int(np.sum(fg[:, w - bp :])),
    }
    clipped = {k: v for k, v in edges.items() if v >= edge_clip_min_pixels}
    if clipped:
        findings.append(
            {
                "rule_code": "RASTER_BORDER_INK_CLIPPING",
                "severity": "HIGH",
                "line": 1,
                "file": p.name,
                "detail": (
                    f"Foreground ink touches outer {bp}px frame ({clipped}); "
                    "axis labels, title, or colorbar ticks may be clipped at canvas border"
                ),
            }
        )
    return findings


class DualTransportVisionClient:
    """100%-stdlib Gemini Vision client supporting both GCP Vertex AI and AI Studio Gemini API."""

    def __init__(
        self,
        *,
        transport: str = "auto",
        model: str = "",
        gcp_project: str = "",
        gcp_location: str = "",
        max_calls: int = 120,
        max_est_usd: float = 2.0,
    ) -> None:
        self.requested_transport = (transport or os.environ.get("DANQING_LLM_TRANSPORT", "auto")).lower()
        self.model = model or os.environ.get("TRIAD_VLM_MODEL", "gemini-4-hydrogen")
        self.gcp_project = gcp_project or _resolve_gcp_project()
        self.gcp_location = gcp_location or os.environ.get("VERTEX_LOCATION", "global")
        self.max_calls = int(max_calls)
        self.max_est_usd = float(max_est_usd)
        self.calls_used = 0
        self.est_usd = 0.0
        self.prompt_tokens = 0
        self.output_tokens = 0

    def _estimate_call_cost(self, usage: dict[str, Any]) -> float:
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0)
        self.prompt_tokens += in_tok
        self.output_tokens += out_tok
        m_low = self.model.lower()
        if "carbon" in m_low:
            tier = "carbon"
        elif "neon" in m_low:
            tier = "neon"
        elif "hydrogen" in m_low:
            tier = "hydrogen"
        elif "flash-lite" in m_low or "flash_lite" in m_low:
            tier = "flash_lite"
        elif "pro" in m_low or "argon" in m_low:
            tier = "pro"
        else:
            tier = "flash"
        in_rate, out_rate = _USD_PER_MTOK[tier]
        return (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate

    def _resolve_order(self) -> list[str]:
        if self.requested_transport == "off":
            return []
        if self.requested_transport == "vertex":
            return ["vertex"]
        if self.requested_transport == "gemini_api":
            return ["gemini_api"]
        # Auto: if local GEMINI_API_KEY exists and gcloud/env points to a blocked project,
        # route strictly to gemini_api first and never touch the blocked project.
        has_api_key = bool(_resolve_gemini_api_key())
        if self.gcp_project in _get_blocked_gcp_projects():
            return ["gemini_api"] if has_api_key else []
        if has_api_key and not self.gcp_project:
            return ["gemini_api", "vertex"]
        if has_api_key and not _resolve_vertex_access_token():
            return ["gemini_api", "vertex"]
        return ["vertex", "gemini_api"]

    def analyze_image(
        self,
        image_path: str | Path,
        prompt: str,
        *,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        """Inspect a single image via Vertex AI or Gemini API with budget & call-count circuit breakers."""
        return self.analyze_images([image_path], prompt, timeout_s=timeout_s)

    def analyze_images(
        self,
        image_paths: Sequence[str | Path],
        prompt: str,
        *,
        timeout_s: float = 90.0,
        max_output_tokens: int = 4096,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Inspect one or more images (e.g. gold exemplars + target figure) in a single multimodal call."""
        if self.requested_transport == "off":
            return {"status": "SKIPPED_OFF", "data": {"issues": []}}
        if self.calls_used >= self.max_calls:
            return {"status": "CIRCUIT_BREAKER_MAX_CALLS", "data": {"issues": []}}
        if self.est_usd >= self.max_est_usd:
            return {"status": "CIRCUIT_BREAKER_MAX_USD", "data": {"issues": []}}
        if not image_paths:
            return {"status": "NO_IMAGES_PROVIDED", "data": {"issues": []}}

        import io as _io

        parts: list[dict[str, Any]] = []
        for raw_p in image_paths:
            p = Path(raw_p).expanduser().resolve()
            mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            raw_bytes = p.read_bytes()
            # Downscale ultra-high-DPI figures (>1568 px) cleanly in memory so multi-image VLM calls stay fast & reliable
            try:
                with Image.open(_io.BytesIO(raw_bytes)) as _im:
                    w_px, h_px = _im.size
                    if max(w_px, h_px) > 1568:
                        sc = 1568.0 / float(max(w_px, h_px))
                        resized = _im.convert("RGB").resize(
                            (max(1, int(round(w_px * sc))), max(1, int(round(h_px * sc)))),
                            Image.Resampling.LANCZOS,
                        )
                        buf = _io.BytesIO()
                        resized.save(buf, format="PNG", optimize=True)
                        raw_bytes = buf.getvalue()
                        mime = "image/png"
            except (OSError, ValueError, TypeError, ImportError):
                pass
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        parts.append({"text": prompt})

        gen_cfg: dict[str, Any] = {
            "temperature": 0.0,
            "maxOutputTokens": int(max_output_tokens),
            "responseMimeType": "application/json",
        }
        if "gemini-4" in self.model.lower():
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 512}
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        encoded = json.dumps(payload).encode("utf-8")

        order = self._resolve_order()
        if not order:
            return {
                "status": "NO_ACTIVE_TRANSPORT",
                "detail": "GCP project suspended or no transport available without GEMINI_API_KEY.",
                "data": {"issues": []},
            }

        last_err: dict[str, Any] = {"status": "NO_CREDENTIALS", "data": {"issues": []}}
        for backend in order:
            if backend == "vertex":
                token = _resolve_vertex_access_token()
                if not (self.gcp_project and token):
                    last_err = {
                        "status": "VERTEX_AUTH_OR_PROJECT_MISSING",
                        "detail": "Set GCP_PROJECT_ID and sign in with gcloud auth login or run inside Cloud Run.",
                        "data": {"issues": []},
                    }
                    continue
                host = (
                    "aiplatform.googleapis.com"
                    if self.gcp_location == "global"
                    else f"{self.gcp_location}-aiplatform.googleapis.com"
                )
                url = (
                    f"https://{host}/v1/"
                    f"projects/{self.gcp_project}/locations/{self.gcp_location}/"
                    f"publishers/google/models/{self.model}:generateContent"
                )
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                    "X-Goog-User-Project": self.gcp_project,
                }
            else:
                api_key = _resolve_gemini_api_key()
                if not api_key:
                    last_err = {
                        "status": "GEMINI_API_KEY_MISSING",
                        "detail": "GEMINI_API_KEY not found in environment or ~/.env.",
                        "data": {"issues": []},
                    }
                    continue
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent?key={api_key}"
                )
                headers = {"Content-Type": "application/json"}

            for attempt in range(max_retries + 1):
                req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    self.calls_used += 1
                    cost = self._estimate_call_cost(body.get("usageMetadata") or {})
                    self.est_usd += cost
                    text_out = ""
                    cands = body.get("candidates") or []
                    if cands:
                        resp_parts = (cands[0].get("content") or {}).get("parts") or []
                        non_thought = [str(pt.get("text") or "") for pt in resp_parts if not pt.get("thought")]
                        text_out = "\n".join(non_thought if non_thought else [str(pt.get("text") or "") for pt in resp_parts])
                    return {
                        "status": "OK",
                        "transport": backend,
                        "model": self.model,
                        "images_sent": len(image_paths),
                        "est_call_usd": round(cost, 6),
                        "data": _extract_json_block(text_out),
                    }
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                    if exc.code == 400 and "thinkingConfig" in err_body and "thinkingConfig" in payload.get("generationConfig", {}):
                        payload["generationConfig"].pop("thinkingConfig", None)
                        encoded = json.dumps(payload).encode("utf-8")
                        continue
                    if exc.code == 402:
                        last_err = {
                            "status": "PREPAY_DEPLETED_402",
                            "transport": backend,
                            "detail": (
                                "AI Studio Prepay balance is empty (HTTP 402). Either fund >= $5 prepay in "
                                "https://ai.studio/projects or run via Vertex AI (transport='vertex') on GCP billing."
                            ),
                            "data": {"issues": []},
                        }
                        break
                    if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                        time.sleep(min(6.0, 1.5 * (2**attempt)))
                        continue
                    last_err = {
                        "status": f"HTTP_ERROR_{exc.code}",
                        "transport": backend,
                        "detail": err_body,
                        "data": {"issues": []},
                    }
                    break
                except Exception as exc:
                    err_low = str(exc).lower()
                    is_transient = isinstance(
                        exc,
                        (urllib.error.URLError, TimeoutError, ConnectionError, OSError),
                    ) or any(tok in err_low for tok in ("eof", "timed out", "connection reset", "remote disconnected", "502", "503", "504"))
                    if is_transient and attempt < max_retries:
                        time.sleep(min(6.0, 1.5 * (2**attempt)))
                        continue
                    last_err = {
                        "status": "TRANSPORT_ERROR",
                        "transport": backend,
                        "detail": f"{type(exc).__name__}: {exc}",
                        "data": {"issues": []},
                    }
                    break
        return last_err


_VLM_AUDIT_PROMPT = """You are a strict CNS scientific figure reviewer inspecting a rendered publication figure or slide PNG.
Inspect BOTH visual layout geometry AND quantitative/semantic fidelity against any Companion Caption / Speaker Notes provided below.

CRITICAL RULES:
- data_caption_mismatch: Explicitly read every group label, bar/point magnitude, percentage, and higher-vs-lower ranking visible in the figure, and compare them against the Companion Caption / Speaker Notes. Flag HIGH/CRITICAL whenever the text reverses which group is higher/lower or cites swapped numbers.
- edge_clipping: Flag ONLY if text characters, axis ticks, or plot elements are visibly cut off or truncated by the outer image frame. Do NOT flag compact margins where all text and ticks sit intact inside the canvas.

Return STRICT JSON ONLY:
{
  "issues": [
    {
      "category": "text_element_occlusion | edge_clipping | schematic_arrow_contradiction | data_caption_mismatch | truncated_or_deceptive_axis | low_contrast_text",
      "severity": "CRITICAL | HIGH",
      "panel": "panel label or region",
      "detail": "concise factual description of what is visibly occluded, clipped, contradicted, or mismatched"
    }
  ]
}
If the figure has ZERO visual/semantic defects, return {"issues": []}.
Do NOT invent defects or report minor stylistic preferences as failures."""


def audit_figure_vlm(
    image_path: str | Path,
    *,
    companion_text: str = "",
    transport: str = "auto",
    model: str = "",
    max_calls: int = 120,
    max_est_usd: float = 2.0,
    client: DualTransportVisionClient | None = None,
    mock_vlm_fn: Callable[[Path, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit a single raster figure using deterministic pixel geometry + optional VLM semantic review."""
    p = Path(image_path).expanduser().resolve()
    findings = audit_png_pixel_geometry(p)

    vlm_status = "SKIPPED"
    used_transport = "deterministic_only"
    est_usd = 0.0

    prompt = _VLM_AUDIT_PROMPT
    if companion_text.strip():
        prompt += f"\n\nCompanion Caption / Speaker Notes Excerpt:\n{companion_text.strip()[:2500]}"

    if mock_vlm_fn is not None and p.is_file():
        resp = mock_vlm_fn(p, prompt)
        vlm_status = str(resp.get("status", "OK"))
        used_transport = str(resp.get("transport", "mock"))
        est_usd = float(resp.get("est_call_usd", 0.0) or 0.0)
        issues = (resp.get("data") or {}).get("issues") or []
    elif p.is_file() and transport != "off":
        active_client = client or DualTransportVisionClient(
            transport=transport,
            model=model,
            max_calls=max_calls,
            max_est_usd=max_est_usd,
        )
        resp = active_client.analyze_image(p, prompt)
        vlm_status = str(resp.get("status", "UNKNOWN"))
        used_transport = str(resp.get("transport", active_client.requested_transport))
        est_usd = float(resp.get("est_call_usd", 0.0) or 0.0)
        issues = (resp.get("data") or {}).get("issues") or []
    else:
        issues = []

    for item in issues:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "").strip().lower()
        rule_code = _VLM_ISSUE_RULE_MAP.get(cat, "VLM_VISUAL_SEMANTIC_DEFECT")
        sev = str(item.get("severity") or "HIGH").upper()
        if sev not in ("CRITICAL", "HIGH", "WARNING"):
            sev = "HIGH"
        panel = str(item.get("panel") or "figure").strip()
        detail = str(item.get("detail") or "").strip()
        if detail:
            findings.append(
                {
                    "rule_code": rule_code,
                    "severity": sev,
                    "line": 1,
                    "file": p.name,
                    "panel": panel,
                    "detail": f"[{panel}] {detail}",
                }
            )

    has_blocking = any(f.get("severity") in ("CRITICAL", "HIGH") for f in findings)
    return {
        "image": str(p.name),
        "vlm_status": vlm_status,
        "transport": used_transport,
        "est_usd": round(est_usd, 6),
        "verdict": "VISUAL-REJECTED" if has_blocking else "VISUAL-CLEAN",
        "passed": not has_blocking,
        "total_findings": len(findings),
        "findings": findings,
    }


def audit_vlm_bundle(
    images: Sequence[str | Path],
    *,
    companion_text_by_name: dict[str, str] | None = None,
    transport: str = "auto",
    model: str = "",
    max_calls: int = 120,
    max_est_usd: float = 2.0,
) -> dict[str, Any]:
    """Run audit_figure_vlm across multiple rendered PNGs sharing one cost-capped client."""
    shared_client = DualTransportVisionClient(
        transport=transport,
        model=model,
        max_calls=max_calls,
        max_est_usd=max_est_usd,
    )
    results: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    txt_map = companion_text_by_name or {}
    for img in images:
        p = Path(img)
        comp = txt_map.get(p.name, txt_map.get(p.stem, ""))
        res = audit_figure_vlm(
            p,
            companion_text=comp,
            transport=transport,
            model=model,
            client=shared_client,
        )
        results.append(res)
        all_findings.extend(res["findings"])

    has_blocking = any(f.get("severity") in ("CRITICAL", "HIGH") for f in all_findings)
    return {
        "schema_version": "danqing.vlm_forensics.v1.0",
        "transport_requested": transport,
        "model": shared_client.model,
        "images_audited": len(results),
        "vlm_calls_used": shared_client.calls_used,
        "est_total_usd": round(shared_client.est_usd, 6),
        "verdict": "VISUAL-REJECTED" if has_blocking else "VISUAL-CLEAN",
        "passed": not has_blocking,
        "total_findings": len(all_findings),
        "findings": all_findings,
        "per_image": results,
    }


def audit_vlm_comparative(
    target_images: Sequence[str | Path],
    *,
    exemplar_images: Sequence[str | Path] = (),
    prompt: str = "",
    transport: str = "auto",
    model: str = "gemini-4-neon",
    max_calls: int = 120,
    max_est_usd: float = 2.0,
    client: DualTransportVisionClient | None = None,
    mock_vlm_fn: Callable[[list[Path], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare target figures against gold exemplars or across Fig 1-N panels in one VLM call."""
    ordered_paths = [Path(p).expanduser().resolve() for p in list(exemplar_images) + list(target_images)]
    cmp_prompt = prompt.strip() or (
        "Compare the rendered scientific figures below. First images (if exemplars provided) set the target "
        "publication gold standard; inspect the remaining target figure(s) for text occlusion, clipping, "
        "cross-panel entity color drift, raw snake_case variable labels, or visual hierarchy imbalance.\n"
        + _VLM_AUDIT_PROMPT
    )
    if mock_vlm_fn is not None:
        resp = mock_vlm_fn(ordered_paths, cmp_prompt)
    elif transport == "off":
        resp = {"status": "SKIPPED_OFF", "transport": "off", "est_call_usd": 0.0, "data": {"issues": []}}
    else:
        active = client or DualTransportVisionClient(
            transport=transport,
            model=model,
            max_calls=max_calls,
            max_est_usd=max_est_usd,
        )
        resp = active.analyze_images(ordered_paths, cmp_prompt)

    issues = (resp.get("data") or {}).get("issues") or []
    findings: list[dict[str, Any]] = []
    for item in issues:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "").strip().lower()
        rule_code = _VLM_ISSUE_RULE_MAP.get(cat, "VLM_VISUAL_SEMANTIC_DEFECT")
        sev = str(item.get("severity") or "HIGH").upper()
        if sev not in ("CRITICAL", "HIGH", "WARNING"):
            sev = "HIGH"
        panel = str(item.get("panel") or "figure").strip()
        detail = str(item.get("detail") or "").strip()
        if detail:
            findings.append({
                "rule_code": rule_code,
                "severity": sev,
                "line": 1,
                "file": ordered_paths[-1].name if ordered_paths else "unknown",
                "panel": panel,
                "detail": f"[{panel}] {detail}",
            })
    has_blocking = any(f.get("severity") in ("CRITICAL", "HIGH") for f in findings)
    return {
        "schema_version": "danqing.vlm_comparative.v1.0",
        "vlm_status": str(resp.get("status", "UNKNOWN")),
        "transport": str(resp.get("transport", transport)),
        "model": str(resp.get("model", model)),
        "images_sent": len(ordered_paths),
        "est_usd": round(float(resp.get("est_call_usd") or 0.0), 6),
        "verdict": "VISUAL-REJECTED" if has_blocking else "VISUAL-CLEAN",
        "passed": not has_blocking,
        "findings": findings,
    }
