"""Every OSS uvicorn launch runs each request in a fresh context.

Without ``reset_contextvars`` uvicorn can start a request in the context of an
earlier request on the same connection (cpython #140947), which leaked an
expired search deadline into later searches. This guard scans the package for
the launch forms in use (``uvicorn.run``, ``uvicorn.Config`` and a
``python -m uvicorn`` argv) and fails on one that does not opt in.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "reflexio"


def _launches() -> list[tuple[str, ast.AST]]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "uvicorn"
                and node.func.attr in {"run", "Config"}
            ):
                found.append(
                    (f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}", node)
                )
            elif isinstance(node, ast.List):
                values = [
                    item.value
                    for item in node.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                ]
                if any(
                    a == "-m" and b == "uvicorn"
                    for a, b in zip(values, values[1:], strict=False)
                ):
                    found.append(
                        (f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}", node)
                    )
    return found


def _opts_in(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        return any(
            keyword.arg == "reset_contextvars"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in node.keywords
        )
    assert isinstance(node, ast.List)
    return any(
        isinstance(item, ast.Constant) and item.value == "--reset-contextvars"
        for item in node.elts
    )


def test_every_uvicorn_launch_resets_contextvars() -> None:
    launches = _launches()
    # The scan must see the known launch sites, or it is checking nothing.
    sites = {site.split(":")[0] for site, _ in launches}
    assert {
        "server/__main__.py",
        "server/_embedded.py",
        "cli/commands/embeddings.py",
        "cli/run_services.py",
    } <= sites
    missing = [site for site, node in launches if not _opts_in(node)]
    assert not missing, f"uvicorn launches without reset_contextvars: {missing}"
