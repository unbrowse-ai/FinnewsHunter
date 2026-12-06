"""Unbrowse-only Web Search Tool for FinnewsHunter (replaces BochaAI)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, List, Optional
from urllib.parse import urlparse

from . import unbrowse_client

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Normalized web search result."""

    title: str
    url: str
    snippet: str
    site_name: Optional[str] = None
    date_published: Optional[str] = None


def _site_name(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


class UnbrowseSearchTool:
    """Financial web search routed exclusively through a local Unbrowse node."""

    def __init__(
        self,
        node_url: Optional[str] = None,
        agent_token: Optional[str] = None,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
    ):
        self.node_url = node_url or endpoint or os.environ.get("UNBROWSE_NODE") or unbrowse_client.DEFAULT_NODE_URL
        self.agent_token = agent_token or api_key or os.environ.get("UNBROWSE_AGENT_TOKEN") or None

    def is_available(self) -> bool:
        try:
            client = unbrowse_client.get_client(node_url=self.node_url, token=self.agent_token, timeout=10)
            return client.whoami() is not None
        except Exception:
            return False

    def search(
        self,
        query: str,
        freshness: str = "noLimit",
        count: int = 10,
        offset: int = 0,
        include_sites: Optional[str] = None,
        exclude_sites: Optional[str] = None,
    ) -> List[SearchResult]:
        q = (query or "").strip()
        if not q:
            return []
        if include_sites:
            sites = [s.strip() for s in include_sites.split(",") if s.strip()]
            if sites:
                q += " (" + " OR ".join(f"site:{s}" for s in sites[:4]) + ")"
        if exclude_sites:
            for s in [x.strip() for x in exclude_sites.split(",") if x.strip()][:5]:
                q += f" -site:{s}"
        try:
            rows = unbrowse_client.search_web(
                q,
                count=min(max(count, 1), 20),
                node_url=self.node_url,
                token=self.agent_token,
                timeout=60,
            )
        except Exception as exc:
            logger.warning("Unbrowse web search failed for %r: %s", query, exc)
            return []
        return [
            SearchResult(
                title=r["title"],
                url=r["url"],
                snippet=r.get("snippet") or "",
                site_name=_site_name(r["url"]),
                date_published=None,
            )
            for r in rows[offset : offset + count]
        ]

    def search_stock_news(
        self,
        stock_code: str,
        stock_name: Optional[str] = None,
        keywords: Optional[str] = None,
        freshness: str = "week",
        count: int = 10,
        **_kwargs: Any,
    ) -> List[SearchResult]:
        parts = [p.strip() for p in (stock_name or "", stock_code or "", keywords or "", "news") if p and p.strip()]
        return self.search(" ".join(parts), freshness=freshness, count=count)


unbrowse_search = UnbrowseSearchTool()
# Backwards-compatible aliases
BochaAISearchTool = UnbrowseSearchTool
bochaai_search = unbrowse_search
