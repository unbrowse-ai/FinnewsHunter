"""Enhanced article crawler routed exclusively through local Unbrowse node.

Replaces Jina Reader, browser automation, and raw requests scraping with
`unbrowse_client.fetch_page()`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from . import unbrowse_client

logger = logging.getLogger(__name__)


@dataclass
class Article:
    """Extracted article payload."""

    url: str
    title: str = ""
    content: str = ""
    markdown: str = ""
    raw_html: str = ""
    author: Optional[str] = None
    publish_time: Optional[datetime] = None
    site_name: str = ""
    engine: str = "unbrowse"
    how: str = "browse"
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "markdown": self.markdown,
            "site_name": self.site_name,
            "engine": self.engine,
            "how": self.how,
            "success": self.success,
            "error": self.error,
        }

    def to_markdown(self) -> str:
        if self.markdown:
            return self.markdown
        return f"# {self.title}\n\n{self.content}".strip() if self.title else self.content


class EnhancedCrawler:
    """Single- and multi-URL article crawler powered solely by local Unbrowse."""

    def __init__(
        self,
        node_url: Optional[str] = None,
        agent_token: Optional[str] = None,
        timeout: int = 60,
        **_kwargs: Any,
    ):
        self.node_url = node_url
        self.agent_token = agent_token
        self.timeout = timeout

    def crawl(self, url: str, engine: str = "unbrowse", **_kwargs: Any) -> Article:
        host = (urlparse(url).hostname or "").lower()
        site = host[4:] if host.startswith("www.") else host
        try:
            page = unbrowse_client.fetch_page(
                url,
                node_url=self.node_url,
                token=self.agent_token,
                timeout=self.timeout,
            )
            title = str(page.get("title") or "").strip()
            text = str(page.get("text") or "").strip()
            md_text = f"# {title}\n\n{text}".strip() if title else text
            return Article(
                url=str(page.get("url") or url),
                title=title,
                content=text,
                markdown=md_text,
                site_name=site,
                engine="unbrowse",
                how=str(page.get("how") or "browse"),
                success=bool(title or text),
                metadata={"links_count": len(page.get("links") or [])},
            )
        except Exception as exc:
            logger.warning("Unbrowse crawl failed for %s: %s", url, exc)
            return Article(
                url=url,
                site_name=site,
                engine="unbrowse",
                success=False,
                error=str(exc),
            )

    def crawl_batch(self, urls: List[str], **_kwargs: Any) -> List[Article]:
        return [self.crawl(u) for u in urls]


_DEFAULT_CRAWLER: Optional[EnhancedCrawler] = None


def get_crawler() -> EnhancedCrawler:
    global _DEFAULT_CRAWLER
    if _DEFAULT_CRAWLER is None:
        _DEFAULT_CRAWLER = EnhancedCrawler()
    return _DEFAULT_CRAWLER


def crawl_url(url: str, engine: str = "unbrowse") -> Article:
    return get_crawler().crawl(url, engine=engine)


def crawl_urls(urls: List[str], engine: str = "unbrowse") -> List[Article]:
    return get_crawler().crawl_batch(urls)
