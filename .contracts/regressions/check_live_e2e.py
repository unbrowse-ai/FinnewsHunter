#!/usr/bin/env python3
"""Standing contract: live E2E verification of FinnewsHunter search & enhanced crawler via local unbrowse-node."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
sys.path.insert(0, str(BACKEND))


def _resolve_token() -> str:
    tok = (os.environ.get("UNBROWSE_AGENT_TOKEN") or "").strip()
    if tok:
        return tok
    node_bin = "/Applications/Unbrowse.app/Contents/MacOS/unbrowse-node"
    if Path(node_bin).is_file():
        out = subprocess.run([node_bin, "agent", "token"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    return ""


def main() -> int:
    os.environ.setdefault("UNBROWSE_NODE", "http://127.0.0.1:7788")
    tok = _resolve_token()
    if tok:
        os.environ["UNBROWSE_AGENT_TOKEN"] = tok

    # Load app.tools package namespace directly so backend DB/Celery optional packages aren't needed
    for pkg, sub in (("app", BACKEND / "app"), ("app.tools", BACKEND / "app" / "tools")):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(sub)]  # type: ignore[attr-defined]
            sys.modules[pkg] = m

    from app.tools.unbrowse_search import UnbrowseSearchTool
    from app.tools.crawler_enhanced import crawl_url

    tool = UnbrowseSearchTool()
    if not tool.is_available():
        print("FAIL: UnbrowseSearchTool.is_available() returned False")
        return 1

    # 1. Live financial/tech web search via UnbrowseSearchTool
    results = tool.search("NVDA earnings stock news", count=5)
    if len(results) < 2:
        print(f"FAIL: UnbrowseSearchTool.search returned too few results: {results}")
        return 1

    # 2. Live stock news helper
    stock_hits = tool.search_stock_news("AAPL", stock_name="Apple", count=4)
    if len(stock_hits) < 1:
        print(f"FAIL: search_stock_news returned 0 results")
        return 1

    # 3. Live article crawl via EnhancedCrawler (replaces Jina Reader + Playwright)
    art = crawl_url("https://www.rust-lang.org")
    if not art.success or "rust" not in (art.title or "").lower() or art.engine != "unbrowse":
        print(f"FAIL: crawl_url failed: success={art.success} title={art.title!r} engine={art.engine!r} err={art.error!r}")
        return 1

    print(
        f"PASS: FinnewsHunter live E2E verified "
        f"(search_hits={len(results)}, stock_hits={len(stock_hits)}, top_site={results[0].site_name!r}, "
        f"crawl_title={art.title!r}, crawl_chars={len(art.content)}, engine={art.engine})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
