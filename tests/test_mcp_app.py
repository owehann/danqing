"""Tests for Danqing Antigravity MCP App server protocol, resources, entrypoints, and app-only tools."""

from __future__ import annotations

from pathlib import Path

from danqing.mcp_server import APP_MIME_TYPE, APP_RESOURCE_URI, handle_jsonrpc_message

_SAMPLE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200" viewBox="0 0 320 200">
  <rect x="0" y="0" width="320" height="200" fill="#ffffff"/>
  <rect x="30" y="40" width="50" height="120" fill="#e64b35"/>
  <rect x="110" y="70" width="50" height="90" fill="#4dbbd5"/>
  <rect x="190" y="55" width="50" height="105" fill="#00a087"/>
  <text x="55" y="180" font-size="12" fill="#000000" text-anchor="middle">Control</text>
  <text x="135" y="180" font-size="12" fill="#000000" text-anchor="middle">Treated A</text>
  <text x="215" y="180" font-size="12" fill="#000000" text-anchor="middle">Treated B</text>
</svg>
"""


def test_initialize_declares_tools_and_resources() -> None:
    resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert resp is not None
    caps = resp["result"]["capabilities"]
    assert "tools" in caps
    assert "resources" in caps


def test_resources_list_and_read_mcp_app_html() -> None:
    listed = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}})
    assert listed is not None
    resources = listed["result"]["resources"]
    assert len(resources) == 1
    assert resources[0]["uri"] == APP_RESOURCE_URI
    assert resources[0]["mimeType"] == APP_MIME_TYPE

    read = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": APP_RESOURCE_URI}}
    )
    assert read is not None
    contents = read["result"]["contents"]
    assert len(contents) == 1
    html = contents[0]["text"]
    assert contents[0]["mimeType"] == APP_MIME_TYPE
    assert "<!doctype html>" in html.lower()
    assert "Danqing Studio" in html
    assert len(html.encode("utf-8")) < 10 * 1024 * 1024


def test_tools_list_entrypoints_and_visibility() -> None:
    resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}})
    assert resp is not None
    by_name = {t["name"]: t for t in resp["result"]["tools"]}

    open_tool = by_name["danqing_open_studio"]
    assert open_tool["_meta"]["ui"]["resourceUri"] == APP_RESOURCE_URI
    eps = open_tool["_meta"]["com.google.antigravity/ui"]["entrypoints"]
    assert {e["type"] for e in eps} == {"aux_pane", "global"}

    for app_only_name in ("danqing_app_preview", "danqing_app_export"):
        assert by_name[app_only_name]["_meta"]["ui"]["visibility"] == ["app"]


def test_open_studio_empty_args_succeeds() -> None:
    resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "danqing_open_studio", "arguments": {}},
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is False
    sc = resp["result"]["structuredContent"]
    assert sc["view"] == "studio"
    assert len(sc["featured_palettes"]) >= 6
    assert len(sc["styles"]) >= 4


def test_app_preview_and_export_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "sample.svg"
    dst = tmp_path / "sample_recolored.svg"
    src.write_text(_SAMPLE_SVG, "utf-8")

    prev = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "danqing_app_preview",
                "arguments": {"file_path": str(src), "palette_id": "okabe_ito"},
            },
        }
    )
    assert prev is not None
    assert prev["result"]["isError"] is False
    sc = prev["result"]["structuredContent"]
    assert sc["original_preview_uri"].startswith("data:image/png;base64,")
    assert sc["recolored_preview_uri"].startswith("data:image/png;base64,")
    assert len(sc["swatches"]) >= 3
    assert "scale_" in sc["snippets"]["r_ggplot"] or "c(" in sc["snippets"]["r_ggplot"]

    exp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "danqing_app_export",
                "arguments": {
                    "input_path": str(src),
                    "output_path": str(dst),
                    "palette_id": "okabe_ito",
                    "write_code_snippets": True,
                },
            },
        }
    )
    assert exp is not None
    assert exp["result"]["isError"] is False
    assert dst.is_file()
    assert dst.with_suffix(".palette.R").is_file()
    assert dst.with_suffix(".palette.py").is_file()
