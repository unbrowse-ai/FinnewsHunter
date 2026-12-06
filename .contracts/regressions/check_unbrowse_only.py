#!/usr/bin/env python3
"""Standing contract: FinnewsHunter must be Unbrowse-only (no BochaAI, Jina Reader, or Playwright)."""

from __future__ import annotations

import py_compile
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
TOOLS = BACKEND / "app" / "tools"

REQUIRED_FILES = [
    TOOLS / "unbrowse" / "client.py",
    TOOLS / "unbrowse" / "__init__.py",
    TOOLS / "unbrowse_client.py",
    TOOLS / "unbrowse_search.py",
]

FORBIDDEN_PATHS = [
    TOOLS / "bochaai_search.py",
    TOOLS / "dynamic_crawler_example.py",
]

FORBIDDEN_RX = re.compile(
    r"api\.bochaai\.com|\bBOCHAAI_API_KEY\b|\bBOCHAAI_ENDPOINT\b|"
    r"\bfrom [.\w]*bochaai_search\b|\bimport bochaai_search\b|"
    r"r\.jina\.ai|\bJINA_API_KEY\b|\bJinaReaderEngine\b|"
    r"\bsync_playwright\b|\bPlaywrightEngine\b|\bfrom playwright\b|\bimport playwright\b",
)


def main() -> int:
    errors: list[str] = []
    for req in REQUIRED_FILES:
        if not req.is_file():
            errors.append(f"MISSING required file: {req.relative_to(REPO)}")
    for path in FORBIDDEN_PATHS:
        if path.exists():
            errors.append(f"FORBIDDEN legacy path still exists: {path.relative_to(REPO)}")

    for cfg in (BACKEND / "env.example", BACKEND / "requirements.txt"):
        if cfg.is_file():
            txt = cfg.read_text(encoding="utf-8", errors="ignore")
            for m in FORBIDDEN_RX.finditer(txt):
                errors.append(f"FORBIDDEN token {m.group(0)!r} in {cfg.relative_to(REPO)}")
            if cfg.name == "requirements.txt" and re.search(r"^\s*playwright\b", txt, re.M | re.I):
                errors.append("FORBIDDEN playwright dependency in backend/requirements.txt")

    py_files = sorted((BACKEND / "app").rglob("*.py"))
    for py in py_files:
        rel = py.relative_to(REPO).as_posix()
        if "app/tools/unbrowse/" in rel:
            continue
        txt = py.read_text(encoding="utf-8", errors="ignore")
        for m in FORBIDDEN_RX.finditer(txt):
            ln = txt.count("\n", 0, m.start()) + 1
            errors.append(f"FORBIDDEN token {m.group(0)!r} in {rel}:{ln}")
            if len(errors) > 40:
                break
        if len(errors) <= 40:
            try:
                py_compile.compile(str(py), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"SYNTAX error in {rel}: {exc}")

    if errors:
        print(f"FAIL: FinnewsHunter unbrowse-only check found {len(errors)} issue(s):")
        for e in errors[:40]:
            print(f"  - {e}")
        return 1

    print(
        f"PASS: FinnewsHunter is Unbrowse-only "
        f"(bochaai_search & dynamic_crawler_example removed, {len(py_files)} backend Python files compile cleanly)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
