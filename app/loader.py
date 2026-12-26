"""Document loader — sitemap discovery + polite cached HTTP fetching.

Loads pages from Anthropic's docs site (which lives at platform.claude.com
since the rebrand). Three layers:

1. Sitemap parsing (URL list + lastmod hints).
2. robots.txt enforcement.
3. Cached HTTP client. Each canonical URL is fetched via its `.md` shortcut
   (Mintlify serves the original Markdown source there — no JS, no chrome).
   Cache key is sha1(canonical_url). Each cached page is stored alongside
   its response headers so we can do conditional GETs and skip downloads
   when nothing has changed upstream.

The contract: `iter_documents(...)` yields `LoadedDocument` records. The
caller doesn't care whether each one came from cache or from the network.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.parse
import urllib.robotparser
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator
from xml.etree import ElementTree

import httpx

log = logging.getLogger(__name__)

SITEMAP_URL = "https://docs.anthropic.com/sitemap.xml"  # 301s to platform.claude.com
USER_AGENT = os.environ.get(
    "RAG_USER_AGENT",
    "anthropic-docs-rag/0.2 (+https://github.com/martinpetkov02/anthropic-docs-rag)",
)
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
ALLOWED_DOC_HOSTS = frozenset({"platform.claude.com", "docs.anthropic.com", "docs.claude.com"})
MAX_RESPONSE_BYTES = 10 * 1024 * 1024

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Politeness defaults. Anthropic's docs site would tolerate far more, but
# being conservative is a free virtue and matches what you'd ship at work.
DEFAULT_TIMEOUT_S = 30
DEFAULT_DELAY_S = 0.5  # between successive requests
DEFAULT_RETRY_BACKOFFS = (1, 2, 5)  # seconds between retry attempts on 5xx
# Fallback freshness window — used when the server doesn't send ETag or
# Last-Modified (Mintlify-style sites often don't). Within this window we
# trust the cache; past it we re-fetch even without validators.
DEFAULT_CACHE_MAX_AGE = timedelta(hours=24)


# --- Data shapes ------------------------------------------------------------


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    lastmod: datetime | None  # None when sitemap doesn't carry a <lastmod>
    priority: float | None


@dataclass(frozen=True)
class LoadedDocument:
    """One fetched document.

    `url` is the canonical (citable) URL — the one that appears in the
    sitemap and that we'll show users in citations. `fetched_url` is what
    we actually GET'd; for Mintlify's `.md` shortcut these differ.
    """

    url: str  # canonical, post-redirect
    requested_url: str  # the original sitemap URL
    fetched_url: str  # what we actually downloaded (often <url>.md)
    body: str  # text body — Markdown when fetched as .md, HTML otherwise
    fetched_at: datetime
    from_cache: bool


# --- Sitemap ----------------------------------------------------------------


def _validate_doc_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_DOC_HOSTS:
        raise ValueError(f"disallowed documentation URL: {url}")
    return url


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fetch_sitemap(client: httpx.Client, sitemap_url: str = SITEMAP_URL) -> list[SitemapEntry]:
    """Parse the sitemap; follows redirects. Lightweight — one request."""
    _validate_doc_url(sitemap_url)
    resp = client.get(sitemap_url, follow_redirects=True)
    resp.raise_for_status()
    _validate_doc_url(str(resp.url))
    if len(resp.content) > MAX_RESPONSE_BYTES:
        raise ValueError("sitemap exceeds maximum allowed size")
    xml_text = resp.text
    if "<!DOCTYPE" in xml_text.upper() or "<!ENTITY" in xml_text.upper():
        raise ValueError("sitemap XML must not contain DTD or entity declarations")
    root = ElementTree.fromstring(xml_text)

    entries: list[SitemapEntry] = []
    for url_node in root.findall("sm:url", SITEMAP_NS):
        loc = url_node.findtext("sm:loc", namespaces=SITEMAP_NS)
        if not loc:
            continue
        cleaned_loc = loc.strip()
        try:
            _validate_doc_url(cleaned_loc)
        except ValueError:
            log.warning("skipping disallowed sitemap URL: %s", cleaned_loc)
            continue
        lastmod_text = url_node.findtext("sm:lastmod", namespaces=SITEMAP_NS)
        priority_text = url_node.findtext("sm:priority", namespaces=SITEMAP_NS)
        entries.append(
            SitemapEntry(
                url=cleaned_loc,
                lastmod=_parse_iso8601(lastmod_text) if lastmod_text else None,
                priority=float(priority_text) if priority_text else None,
            )
        )
    log.info("sitemap parsed: %d entries", len(entries))
    return entries


def filter_urls(entries: Iterable[SitemapEntry], path_prefixes: tuple[str, ...]) -> list[SitemapEntry]:
    """Keep only entries whose URL path starts with one of the given prefixes."""
    out = []
    for e in entries:
        path = urllib.parse.urlparse(e.url).path
        if any(path.startswith(p) for p in path_prefixes):
            out.append(e)
    log.info("filtered to %d entries (prefixes=%s)", len(out), path_prefixes)
    return out


def _parse_iso8601(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


# --- Robots.txt -------------------------------------------------------------


def load_robots(client: httpx.Client, base_url: str) -> urllib.robotparser.RobotFileParser:
    """Fetch and parse robots.txt for the given base URL host."""
    robots_url = _validate_doc_url(urllib.parse.urljoin(base_url, "/robots.txt"))
    rp = urllib.robotparser.RobotFileParser()
    try:
        resp = client.get(robots_url, follow_redirects=True, timeout=10.0)
        _validate_doc_url(str(resp.url))
        if resp.status_code >= 400 or len(resp.content) > MAX_RESPONSE_BYTES:
            log.warning("robots.txt returned %d; assuming permissive", resp.status_code)
            rp.parse([])  # empty rules = allow all
        else:
            rp.parse(resp.text.splitlines())
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("robots.txt fetch failed (%s); assuming permissive", exc)
        rp.parse([])
    return rp


# --- Cached HTTP client -----------------------------------------------------


def to_markdown_url(url: str) -> str:
    """Rewrite a Mintlify docs URL to its `.md` source.

    The `.md` endpoint serves the original Markdown — no JS hydration, no
    template streaming, no chrome. We keep the canonical URL for citations
    and DB primary keys; this just controls what we GET.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.path.endswith(".md") or parsed.path.endswith("/"):
        return url
    return urllib.parse.urlunparse(parsed._replace(path=parsed.path + ".md"))


def _cache_paths(url: str) -> tuple[Path, Path]:
    """Return (body_path, meta_path) for a URL's cache slots.

    Cache key is sha1 of the *canonical* URL — the one we cite from. The
    body file extension is `.md` since that's what we now store.
    """
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{h}.md", CACHE_DIR / f"{h}.meta.json"


def _load_meta(meta_path: Path) -> dict:
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _doc_from_cache(
    canonical_url: str, meta: dict, body_path: Path, fetched_at: datetime
) -> "LoadedDocument":
    return LoadedDocument(
        url=meta.get("final_url", canonical_url),
        requested_url=canonical_url,
        fetched_url=meta.get("fetched_url", canonical_url),
        body=body_path.read_text(encoding="utf-8"),
        fetched_at=fetched_at,
        from_cache=True,
    )


def fetch_one(
    client: httpx.Client,
    url: str,
    *,
    sitemap_lastmod: datetime | None = None,
    cache_max_age: timedelta = DEFAULT_CACHE_MAX_AGE,
    force: bool = False,
) -> LoadedDocument | None:
    """Fetch one URL, using cache when possible. Returns None on hard failure.

    `url` is the canonical URL (what's in the sitemap, what we cite). We
    rewrite to the `.md` endpoint for the actual GET.

    Skip paths in priority order:
      1. force=False AND we have a cached copy AND sitemap_lastmod is older than
         cached fetched_at  ->  use cache, no network call.
      2. We have a cached copy with an ETag/Last-Modified  ->  conditional GET;
         if 304 Not Modified, use cache.
      3. We have a cached copy without validators, AND it's younger than
         cache_max_age  ->  use cache.
      4. Otherwise, full GET.
    """
    _validate_doc_url(url)
    body_path, meta_path = _cache_paths(url)
    fetched_url = _validate_doc_url(to_markdown_url(url))
    meta = _load_meta(meta_path)
    cached_fetched_at = (
        _parse_iso8601(meta["fetched_at"]) if "fetched_at" in meta else None
    )
    has_validators = bool(meta.get("etag") or meta.get("last_modified"))

    # Path 1: sitemap says nothing has changed since our last fetch.
    if (
        not force
        and body_path.exists()
        and cached_fetched_at is not None
        and sitemap_lastmod is not None
        and sitemap_lastmod <= cached_fetched_at
    ):
        log.debug("cache hit (sitemap lastmod): %s", url)
        return _doc_from_cache(url, meta, body_path, cached_fetched_at)

    # Path 3: no validators but cache is recent enough.
    if (
        not force
        and body_path.exists()
        and cached_fetched_at is not None
        and not has_validators
        and datetime.now(timezone.utc) - cached_fetched_at < cache_max_age
    ):
        log.debug("cache hit (max-age): %s", url)
        return _doc_from_cache(url, meta, body_path, cached_fetched_at)

    # Path 2 / 4: conditional or full GET, with retry on 5xx.
    headers: dict[str, str] = {}
    if not force and body_path.exists():
        if etag := meta.get("etag"):
            headers["If-None-Match"] = etag
        if last_mod := meta.get("last_modified"):
            headers["If-Modified-Since"] = last_mod

    for attempt, backoff in enumerate((0,) + DEFAULT_RETRY_BACKOFFS):
        if backoff:
            time.sleep(backoff)
        try:
            resp = client.get(fetched_url, follow_redirects=True, headers=headers)
            _validate_doc_url(str(resp.url))
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("fetch error (attempt %d) %s: %s", attempt + 1, fetched_url, exc)
            continue

        if resp.status_code == 304 and body_path.exists():
            log.debug("304 not modified: %s", url)
            meta["fetched_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_text(meta_path, json.dumps(meta, indent=2))
            return LoadedDocument(
                url=meta.get("final_url", url),
                requested_url=url,
                fetched_url=meta.get("fetched_url", fetched_url),
                body=body_path.read_text(encoding="utf-8"),
                fetched_at=_parse_iso8601(meta["fetched_at"]),
                from_cache=True,
            )

        if 500 <= resp.status_code < 600:
            log.warning("server error %d (attempt %d) %s", resp.status_code, attempt + 1, fetched_url)
            continue

        if resp.status_code >= 400:
            log.warning("client error %d %s — skipping", resp.status_code, fetched_url)
            return None

        if len(resp.content) > MAX_RESPONSE_BYTES:
            log.warning("response too large (%d bytes) %s — skipping", len(resp.content), fetched_url)
            return None

        # 2xx: persist the body and metadata atomically.
        now = datetime.now(timezone.utc)
        _atomic_write_text(body_path, resp.text)
        _atomic_write_text(
            meta_path,
            json.dumps(
                {
                    "requested_url": url,
                    "fetched_url": fetched_url,
                    "final_url": url,  # we keep the canonical URL for citations
                    "fetched_at": now.isoformat(),
                    "status": resp.status_code,
                    "etag": resp.headers.get("etag"),
                    "last_modified": resp.headers.get("last-modified"),
                    "content_type": resp.headers.get("content-type"),
                },
                indent=2,
            ),
        )
        return LoadedDocument(
            url=url,                    # canonical, for citations
            requested_url=url,
            fetched_url=str(resp.url),  # what we actually downloaded
            body=resp.text,
            fetched_at=now,
            from_cache=False,
        )

    log.error("giving up on %s after retries", url)
    return None


# --- Top-level driver -------------------------------------------------------


def make_client() -> httpx.Client:
    return httpx.Client(
        headers={
            "User-Agent": USER_AGENT,
            # We accept Markdown and plain text since the .md endpoint serves
            # text/markdown.
            "Accept": "text/markdown, text/plain, text/html;q=0.5",
        },
        timeout=DEFAULT_TIMEOUT_S,
        http2=False,
    )


def iter_documents(
    entries: list[SitemapEntry],
    *,
    delay_s: float = DEFAULT_DELAY_S,
    force: bool = False,
) -> Iterator[LoadedDocument]:
    """Yield documents for the given sitemap entries.

    Honors robots.txt (per host), spaces requests by `delay_s` seconds for
    network fetches (cache hits don't sleep), and skips entries that fail
    or are disallowed.
    """
    if not entries:
        return

    with make_client() as client:
        # Build a robots.txt cache keyed by netloc so we don't hammer it.
        robots_by_host: dict[str, urllib.robotparser.RobotFileParser] = {}

        for entry in entries:
            parsed = urllib.parse.urlparse(entry.url)
            host = f"{parsed.scheme}://{parsed.netloc}"
            # Plain dict lookup, not setdefault — setdefault evaluates its
            # default eagerly and would refetch robots.txt on every call.
            if host not in robots_by_host:
                robots_by_host[host] = load_robots(client, host)
            rp = robots_by_host[host]
            if not rp.can_fetch(USER_AGENT, entry.url):
                log.warning("robots.txt disallows: %s", entry.url)
                continue

            doc = fetch_one(
                client,
                entry.url,
                sitemap_lastmod=entry.lastmod,
                force=force,
            )
            if doc is None:
                continue
            yield doc

            if not doc.from_cache:
                time.sleep(delay_s)
