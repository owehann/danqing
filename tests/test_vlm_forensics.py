from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from danqing.vlm_forensics import (
    DualTransportVisionClient,
    audit_figure_vlm,
    audit_png_pixel_geometry,
)


def test_raster_border_clipping_and_clean_margin(tmp_path: Path) -> None:
    # 1. Clean figure with generous whitespace -> 0 pixel findings
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=100)
    ax.plot([0, 1, 2], [1, 3, 2], linewidth=2.0)
    ax.set_title("Clean Margin Figure")
    fig.tight_layout(pad=1.5)
    clean_png = tmp_path / "clean.png"
    fig.savefig(clean_png, dpi=100, facecolor="white")
    plt.close(fig)
    assert audit_png_pixel_geometry(clean_png) == []

    # 2. Clipped border figure (dark bar colliding directly into left/top outer 2px border)
    arr = np.full((200, 300, 3), 255, dtype=np.uint8)
    arr[:, :2] = 0
    arr[40:160, 60:220] = 40
    clipped_png = tmp_path / "clipped.png"
    Image.fromarray(arr).save(clipped_png)
    hits = audit_png_pixel_geometry(clipped_png)
    assert any(h["rule_code"] == "RASTER_BORDER_INK_CLIPPING" for h in hits)


def test_raster_blank_canvas_collapse(tmp_path: Path) -> None:
    arr = np.full((200, 300, 3), 255, dtype=np.uint8)
    blank_png = tmp_path / "blank.png"
    Image.fromarray(arr).save(blank_png)
    hits = audit_png_pixel_geometry(blank_png)
    assert any(h["rule_code"] == "RASTER_BLANK_CANVAS_COLLAPSE" for h in hits)


def test_audit_figure_vlm_parses_defects_and_enforces_budget(tmp_path: Path) -> None:
    arr = np.full((200, 300, 3), 255, dtype=np.uint8)
    arr[40:160, 60:220] = 30
    img_p = tmp_path / "panel.png"
    Image.fromarray(arr).save(img_p)

    def _mock_vlm(path: Path, prompt: str) -> dict:
        return {
            "status": "OK",
            "transport": "mock",
            "est_call_usd": 0.002,
            "data": {
                "issues": [
                    {
                        "category": "text_element_occlusion",
                        "severity": "HIGH",
                        "panel": "Panel B",
                        "detail": "Label 'p=0.01' overlaps scatter cluster at top right.",
                    }
                ]
            },
        }

    res = audit_figure_vlm(img_p, companion_text="Figure 2", mock_vlm_fn=_mock_vlm)
    assert res["verdict"] == "VISUAL-REJECTED"
    assert res["findings"][0]["rule_code"] == "VLM_TEXT_ELEMENT_OCCLUSION"

    client = DualTransportVisionClient(transport="gemini_api", max_calls=1, max_est_usd=0.001)
    client.est_usd = 0.002
    blocked = client.analyze_image(img_p, "check")
    assert blocked["status"] == "CIRCUIT_BREAKER_MAX_USD"
