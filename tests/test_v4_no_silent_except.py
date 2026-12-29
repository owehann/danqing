"""CI AST Guard enforcing zero broad silent `except Exception/BaseException/bare: pass/continue` in Danqing core."""
from __future__ import annotations

import ast
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parents[1] / "core" / "danqing"


def test_zero_broad_silent_except_in_all_danqing_core_modules() -> None:
    offenders: list[str] = []
    for py_file in sorted(CORE_DIR.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            )
            if is_broad and len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue)):
                exc_name = ast.unparse(node.type) if node.type is not None else "bare"
                stmt = type(node.body[0]).__name__.lower()
                offenders.append(f"{py_file.relative_to(CORE_DIR.parents[1])}:{node.lineno} except {exc_name}: {stmt}")
    assert not offenders, "Broad silent except pass/continue detected:\n" + "\n".join(offenders)
