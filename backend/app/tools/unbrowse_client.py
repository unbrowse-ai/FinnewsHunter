# coding=utf-8
"""Unbrowse-only HTTP/search/page retrieval client for TrendRadar.

Uses the vendored official zero-dependency `unbrowse` Python SDK against a local
Unbrowse node (`UNBROWSE_NODE` / `UNBROWSE_URL`, default `http://127.0.0.1:7788`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .unbrowse import Unbrowse, UnbrowseError

DEFAULT_NODE_URL = "http://127.0.0.1:7788"
DEFAULT_TIMEOUT = 60
MAX_UNAVAILABLE_RETRIES = 3

GOOGLE_ORGANIC_GOAL = (
    "Google organic search results for a keyword "
    "(titles, urls, snippets, people also ask)"
)
HN_GOAL = "Search recent Hacker News stories by date via Algolia API"
PAGE_GOAL = "Read page title, text content, headings, and links"

_CHALLENGE_TITLES = (
    "just a moment",
    "attention required",
    "verify you are human",
    "are you a robot",
    "access denied",
    "security check",
)
_NOISE_TEXT = re.compile(
    r"^(read more|privacy policy|terms|about|settings|help|feedback|sign in|"
    r"more results from |next|previous|images|videos|news|shopping|maps|books|flights|finance)$",
    re.IGNORECASE,
)
_CRUMB_RE = re.compile(r"(https?://[^\s›]+(?:\s*›\s*[^\s›]+)*)", re.IGNORECASE)
_REDDIT_CARD_RE = re.compile(r"^(.*?)\s+Reddit\s*·\s*(r/[A-Za-z0-9_]+)", re.IGNORECASE)
_PREFERRED_KEYS = ("organic_results", "organic", "search_results", "results", "items", "links")
_SKIP_KEYS = {"people_also_ask", "related_questions", "ads", "ad_results", "knowledge_graph", "state"}

_DOM_JS = (
    'JSON.stringify({'
    'title: document.title || "", '
    'url: location.href, '
    'links: Array.from(document.querySelectorAll("a[href]")).slice(0, 80)'
    '.map(a => ({title: (a.innerText || "").replace(/\\s+/g, " ").trim().slice(0, 180), url: a.href}))'
    '.filter(l => l.title.length >= 6 && /^https?:/i.test(l.url)), '
    'text: (document.body ? document.body.innerText : "").slice(0, 40000)'
    '})'
)

PLATFORM_URLS: Dict[str, Tuple[str, str]] = {
    "hackernews": ("https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=30", "Read Hacker News front page stories via Algolia API"),
    "github": ("https://github.com/trending", "Read GitHub trending repositories"),
    "zhihu": ("https://www.zhihu.com/hot", "Read Zhihu trending topics"),
    "weibo": ("https://s.weibo.com/top/summary", "Read Weibo hot search list"),
    "baidu": ("https://top.baidu.com/board?tab=realtime", "Read Baidu realtime hot board"),
    "bilibili-hot-search": ("https://s.search.bilibili.com/main/hotword", "Read Bilibili hot search"),
    "toutiao": ("https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc", "Read Toutiao hot board"),
    "v2ex": ("https://www.v2ex.com/?tab=hot", "Read V2EX hot topics"),
    "36kr": ("https://36kr.com/hot-list/catalog", "Read 36kr hot list"),
    "ithome": ("https://www.ithome.com/", "Read ITHome latest tech news"),
    "thepaper": ("https://www.thepaper.cn/", "Read The Paper trending news"),
    "wallstreetcn-hot": ("https://wallstreetcn.com/news/global", "Read WallstreetCN hot news"),
    "cls-hot": ("https://www.cls.cn/telegraph", "Read CLS financial telegraph"),
}


class UnbrowseRadarError(RuntimeError):
    """Raised when the local Unbrowse node cannot satisfy a request."""


def get_node_url(override: Optional[str] = None) -> str:
    raw = (override or os.environ.get("UNBROWSE_NODE") or os.environ.get("UNBROWSE_URL") or DEFAULT_NODE_URL).strip()
    p = urllib.parse.urlparse(raw)
    if p.scheme not in ("http", "https") or not p.netloc:
        return DEFAULT_NODE_URL
    return f"{p.scheme}://{p.netloc}"


def get_agent_token(override: Optional[str] = None) -> str:
    tok = (override or os.environ.get("UNBROWSE_AGENT_TOKEN") or "").strip()
    if tok and tok != "your_agent_token_here":
        return tok
    for candidate in (
        shutil.which("unbrowse-node"),
        shutil.which("unbrowse"),
        "/Applications/Unbrowse.app/Contents/MacOS/unbrowse-node",
    ):
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            proc = subprocess.run([candidate, "agent", "token"], text=True, capture_output=True, timeout=5)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip().splitlines()[-1].strip()
        except Exception:
            continue
    return ""


def get_client(
    *,
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Unbrowse:
    return Unbrowse(
        token=get_agent_token(token) or None,
        base_url=get_node_url(node_url),
        timeout=float(timeout),
    )


def _is_challenge(title: str) -> bool:
    low = (title or "").strip().lower()
    return any(tok in low for tok in _CHALLENGE_TITLES)


def _unwrap_eval(raw: Any) -> Dict[str, Any]:
    val = raw
    for _ in range(3):
        if isinstance(val, dict):
            return val
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return {}
            try:
                val = json.loads(s)
                continue
            except Exception:
                return {"text": s}
        break
    return {}


def do_goal(
    goal: str,
    url: str,
    *,
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    browser: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Tuple[Any, str]:
    client = get_client(node_url=node_url, token=token, timeout=timeout)
    last_exc: Optional[Exception] = None
    for attempt in range(MAX_UNAVAILABLE_RETRIES):
        try:
            kwargs: Dict[str, Any] = {
                "url": url,
                "fields": ["*"],
                "wait_ms": min(timeout * 1000, 180000),
            }
            if browser:
                kwargs["browser"] = browser
            res = client.do(goal, **kwargs)
            how = str(getattr(res, "how", "called") or "called")
            if how == "browse":
                raise UnbrowseRadarError(f"Page requires interaction ({getattr(res, 'why', '') or 'browse'})")
            inner = getattr(res, "result", None)
            if not inner or not getattr(inner, "ok", False):
                err = getattr(inner, "error", None) if inner else "empty response"
                raise UnbrowseRadarError(f"Unbrowse call failed: {err}")
            data = inner.data
            if isinstance(data, dict) and _is_challenge(str(data.get("title") or "")):
                raise UnbrowseRadarError(f"Challenge page returned for {url}: {data.get('title')!r}")
            return data, how
        except UnbrowseError as exc:
            last_exc = exc
            if (getattr(exc, "code", "") or "").lower() == "unavailable" and attempt + 1 < MAX_UNAVAILABLE_RETRIES:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise UnbrowseRadarError(f"Unbrowse error ({getattr(exc, 'code', 'error')}): {exc}") from exc
    raise UnbrowseRadarError(f"Unbrowse unavailable after retries: {last_exc}")


def _is_google_host(host: str) -> bool:
    h = (host or "").lower()
    return h == "google.com" or h.endswith(".google.com")


def _collapse_doubled(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    words = cleaned.split(" ")
    if len(words) >= 2 and len(words) % 2 == 0:
        half = len(words) // 2
        if " ".join(words[:half]).lower() == " ".join(words[half:]).lower():
            return " ".join(words[:half])
    return cleaned


def _parse_dom_link(text: str) -> Optional[Tuple[str, str]]:
    trimmed = re.sub(r"\s+", " ", text).strip()
    if not trimmed or _NOISE_TEXT.match(trimmed):
        return None
    m = _CRUMB_RE.search(trimmed)
    if m:
        before = trimmed[:m.start()].strip()
        parts = [p.strip() for p in re.split(r"\s*›\s*", m.group(1)) if p.strip()]
        base_part = re.sub(r"(\.\.\.|…)$", "", parts[0])
        u = urllib.parse.urlparse(base_part)
        if u.scheme in ("http", "https") and u.netloc and not _is_google_host(u.hostname or ""):
            segs = [s for s in parts[1:] if s and "..." not in s and "…" not in s]
            prefix = u.path.rstrip("/")
            path = (
                prefix + "/" + "/".join(urllib.parse.quote(s, safe="-._~()") for s in segs)
                if segs
                else (u.path or "/")
            )
            return _collapse_doubled(before or u.netloc), f"{u.scheme}://{u.netloc}{path}"
        return None
    rm = _REDDIT_CARD_RE.match(trimmed)
    if rm:
        return _collapse_doubled(rm.group(1) or rm.group(2)), f"https://www.reddit.com/{rm.group(2)}"
    return None


def extract_organic_results(data: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def rows_from(items: list) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            rt = it.get("title", "").strip() if isinstance(it.get("title"), str) else ""
            rx = it.get("text", "").strip() if isinstance(it.get("text"), str) else ""
            ru = next((it[k] for k in ("url", "link", "href") if isinstance(it.get(k), str)), "")
            sn = next((it[k] for k in ("description", "snippet", "summary") if isinstance(it.get(k), str)), "")
            url, title = ru, rt
            if url:
                u = urllib.parse.urlparse(url)
                if _is_google_host(u.hostname or ""):
                    if u.path == "/url":
                        t = (urllib.parse.parse_qs(u.query).get("q") or [""])[0]
                        if t.startswith(("http://", "https://")):
                            url = t
                        else:
                            p = _parse_dom_link(rx or rt)
                            if not p:
                                continue
                            title, url = rt or p[0], p[1]
                    elif u.path == "/goto":
                        p = _parse_dom_link(rx or rt)
                        if not p:
                            continue
                        title, url = rt or p[0], p[1]
                    else:
                        continue
            if not title and rx:
                if _NOISE_TEXT.match(rx):
                    continue
                p = _parse_dom_link(rx)
                title = p[0] if p else _collapse_doubled(rx)
            if title and url.startswith(("http://", "https://")):
                rows.append({"title": title, "url": url, "snippet": sn})
        return rows

    def walk(node: Any, key: str, depth: int) -> None:
        if depth > 8 or node is None or key in _SKIP_KEYS:
            return
        if isinstance(node, list):
            r = rows_from(node)
            if r:
                out.extend(r)
            else:
                for ch in node:
                    walk(ch, key, depth + 1)
            return
        if not isinstance(node, dict):
            return
        for pref in _PREFERRED_KEYS:
            if pref in node:
                b = len(out)
                walk(node[pref], pref, depth + 1)
                if len(out) > b:
                    return
        for k, v in node.items():
            if k not in _PREFERRED_KEYS:
                b = len(out)
                walk(v, k, depth + 1)
                if len(out) > b:
                    return

    walk(data, "", 0)
    seen = set()
    uniq: List[Dict[str, Any]] = []
    for r in out:
        k = r["url"].rstrip("/").lower()
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def search_web(
    query: str,
    *,
    count: int = 10,
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    url = "https://www.google.com/search?" + urllib.parse.urlencode({
        "q": query.strip(),
        "hl": "en",
        "gl": "us",
        "num": min(max(count, 10), 20),
    })
    data, _ = do_goal(GOOGLE_ORGANIC_GOAL, url, node_url=node_url, token=token, timeout=timeout)
    return extract_organic_results(data)[:count]


def fetch_page(
    url: str,
    *,
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    try:
        cached, how = do_goal(PAGE_GOAL, url, node_url=node_url, token=token, browser="never", timeout=min(timeout, 20))
        if isinstance(cached, dict) and (cached.get("text") or cached.get("title")):
            return {
                "url": str(cached.get("url") or url),
                "title": str(cached.get("title") or ""),
                "text": str(cached.get("text") or ""),
                "links": cached.get("links") if isinstance(cached.get("links"), list) else [],
                "how": how,
            }
    except UnbrowseRadarError:
        pass

    host = urllib.parse.urlparse(url).hostname or ""
    client = get_client(node_url=node_url, token=token, timeout=timeout)
    open_r = client.browse(["open", url], site=host, goal=PAGE_GOAL, timeout=min(timeout, 45))
    if getattr(open_r, "needs_owner", False):
        raise UnbrowseRadarError(f"Page requires owner interaction: {str(getattr(open_r, 'output', ''))[:160]}")
    ev = client.browse(["eval", _DOM_JS], site=host, timeout=min(timeout, 30))
    parsed = _unwrap_eval(getattr(ev, "output", ""))
    title = str(parsed.get("title") or "").strip()
    if _is_challenge(title):
        raise UnbrowseRadarError(f"Challenge page returned for {url}: {title!r}")
    return {
        "url": str(parsed.get("url") or url),
        "title": title,
        "text": str(parsed.get("text") or "").strip(),
        "links": parsed.get("links") if isinstance(parsed.get("links"), list) else [],
        "how": "browse",
    }


def fetch_raw_text(
    url: str,
    *,
    goal: str = "Fetch raw feed or document text",
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Fetch RSS/Atom/JSON feed text via Unbrowse `do` (with `browse` fallback)."""
    try:
        data, _ = do_goal(goal, url, node_url=node_url, token=token, timeout=timeout)
        if isinstance(data, str):
            return data
        if isinstance(data, dict):
            if isinstance(data.get("text"), str) and data["text"].strip():
                return data["text"]
            return json.dumps(data, ensure_ascii=False)
        if isinstance(data, list):
            return json.dumps(data, ensure_ascii=False)
    except UnbrowseRadarError:
        pass
    page = fetch_page(url, node_url=node_url, token=token, timeout=timeout)
    return page["text"]


def fetch_platform_items(
    platform_id: str,
    *,
    custom_api_url: Optional[str] = None,
    node_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> List[Dict[str, str]]:
    """Fetch trending items for a platform ID exclusively via local Unbrowse node."""
    pid = (platform_id or "").strip().lower()
    if custom_api_url and not custom_api_url.startswith("unbrowse://"):
        url = f"{custom_api_url}?id={urllib.parse.quote(platform_id)}&latest"
        data, _ = do_goal(f"Fetch trending news items for {platform_id}", url, node_url=node_url, token=token, timeout=timeout)
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return [
                {"title": str(i.get("title") or "").strip(), "url": str(i.get("url") or "").strip(), "mobileUrl": str(i.get("mobileUrl") or "")}
                for i in data["items"]
                if isinstance(i, dict) and i.get("title")
            ]

    if pid in ("hackernews", "hn"):
        data, _ = do_goal(
            HN_GOAL,
            "https://hn.algolia.com/api/v1/search?query=&tags=front_page&hitsPerPage=25",
            node_url=node_url,
            token=token,
            timeout=timeout,
        )
        hits = data.get("hits") if isinstance(data, dict) and isinstance(data.get("hits"), list) else []
        out = []
        for h in hits:
            if not isinstance(h, dict):
                continue
            title = str(h.get("title") or h.get("story_title") or "").strip()
            oid = str(h.get("objectID") or "")
            u = str(h.get("url") or (f"https://news.ycombinator.com/item?id={oid}" if oid else "")).strip()
            if title and u:
                out.append({"title": title, "url": u, "mobileUrl": u})
        return out

    if pid in PLATFORM_URLS:
        target_url, goal = PLATFORM_URLS[pid]
        page = fetch_page(target_url, node_url=node_url, token=token, timeout=timeout)
        links = page.get("links") or []
        return [
            {"title": str(l.get("title") or l.get("text") or "").strip(), "url": str(l.get("url") or "").strip(), "mobileUrl": ""}
            for l in links[:30]
            if isinstance(l, dict) and (l.get("title") or l.get("text")) and l.get("url")
        ]

    rows = search_web(f"{platform_id} trending news", count=10, node_url=node_url, token=token, timeout=timeout)
    return [{"title": r["title"], "url": r["url"], "mobileUrl": r["url"]} for r in rows]
