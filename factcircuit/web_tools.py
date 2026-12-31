"""Async web-grounded tools for FactCircuit MCP: Cofacts lookup & URL snapshots.

Uses only the Python standard library and an injectable async HTTP fetcher so
the exact same logic runs in Cloudflare Python Workers (via JS ``fetch``) and
in CPython unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import ipaddress
import json
import re
from typing import Any, Awaitable, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request as UrlRequest, build_opener

from newsverify import __version__
from newsverify.core import _canonical_url, _timestamp

DEFAULT_COFACTS_API_URL = "https://api.cofacts.tw/graphql"
COFACTS_WEB_BASE = "https://cofacts.tw"
USER_AGENT = f"FactCircuit-MCP/{__version__} (+https://github.com/superwesleyhys-ux/factcircuit)"

MAX_SNAPSHOT_RAW_BYTES = 512 * 1024  # 512 KiB
MAX_COFACTS_RAW_BYTES = 512 * 1024
MAX_REDIRECTS = 5
MAX_EXTRACTED_LINKS = 25
DEFAULT_TIMEOUT_SECONDS = 12.0

_BLOCKED_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "instance-data",
})
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_UNREADABLE_STATUSES = frozenset({401, 403, 407, 410, 451})
_SUPPORTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "application/json")
_COFACTS_REPLY_TYPES = ("RUMOR", "NOT_RUMOR", "OPINIONATED", "NOT_ARTICLE")

_COFACTS_LIST_ARTICLES_QUERY = """
query FactCircuitCofactsLookup($text: String!, $first: Int!) {
  ListArticles(
    filter: { moreLikeThis: { like: $text } }
    orderBy: [{ _score: DESC }]
    first: $first
  ) {
    totalCount
    edges {
      score
      node {
        id
        text
        createdAt
        replyCount
        articleReplies(statuses: [NORMAL]) {
          replyType
          positiveFeedbackCount
          negativeFeedbackCount
          createdAt
          reply {
            id
            type
            text
            reference
            createdAt
            hyperlinks {
              url
              title
              summary
            }
          }
        }
      }
    }
  }
}
""".strip()


@dataclass(frozen=True)
class FetchResult:
    """Normalized HTTP response returned by a runtime-specific async fetcher."""

    url: str
    status: int
    headers: dict[str, str]
    body: bytes
    truncated: bool = False


AsyncFetcher = Callable[
    [str, str, dict[str, str], bytes | None, float, int, bool],
    Awaitable[FetchResult],
]


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


async def _urllib_fetch(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    max_bytes: int,
    follow_redirects: bool,
) -> FetchResult:
    """Fallback HTTP fetcher for CPython environments outside Cloudflare Workers."""
    req = UrlRequest(url, data=body, headers=dict(headers), method=method)
    opener = build_opener() if follow_redirects else build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
            truncated = len(raw) > max_bytes
            data = raw[:max_bytes] if truncated else raw
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return FetchResult(
                url=str(resp.geturl() or url),
                status=int(resp.status),
                headers=resp_headers,
                body=data,
                truncated=truncated,
            )
    except HTTPError as exc:
        raw = b""
        try:
            raw = exc.read(max_bytes + 1)
        except Exception:
            raw = b""
        truncated = len(raw) > max_bytes
        data = raw[:max_bytes] if truncated else raw
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return FetchResult(
            url=str(exc.geturl() or url),
            status=int(exc.code),
            headers=resp_headers,
            body=data,
            truncated=truncated,
        )
    except URLError as exc:
        raise RuntimeError(f"Network fetch failed: {exc.reason}") from None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_public_url(url: str) -> str:
    """Canonicalize and validate that a URL points to a public HTTP(S) host."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a nonempty string")
    canonical = _canonical_url(url.strip())
    parsed = urlsplit(canonical)
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host in _BLOCKED_HOSTS or any(host.endswith(suffix) for suffix in _BLOCKED_SUFFIXES):
        raise ValueError("url host is not a public internet host")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        # Domain name (not an IP literal); require at least one dot to block intranet shortnames.
        if "." not in host:
            raise ValueError("url host must be a fully qualified public domain")
    else:
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            raise ValueError("url IP address is not publicly routable")
    return canonical


# ---------------------------------------------------------------------------
# HTML Text, Metadata & Link Extraction (pure stdlib)
# ---------------------------------------------------------------------------

class _SnapshotHtmlParser(HTMLParser):
    """Extract readable text, basic metadata, and outbound links from HTML."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "section", "article", "main", "header", "footer",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "blockquote", "pre",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.text_parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lower == "title":
            self._in_title = True
        elif lower == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").strip().lower()
            content = attr_map.get("content", "").strip()
            if key and content and key not in self.meta:
                self.meta[key] = content
        elif lower == "a":
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                self.links.append(href)
        elif lower == "br":
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if lower == "title":
            self._in_title = False
        elif not self._skip_depth and lower in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def _clean_extracted_text(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs).strip()


def _parse_optional_iso(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    try:
        parsed = _timestamp(candidate, "timestamp")
    except ValueError:
        # Handle bare YYYY-MM-DD dates by pinning to UTC midnight only if exact date.
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            return f"{candidate}T00:00:00Z"
        return None
    return parsed.isoformat().replace("+00:00", "Z")


def _decode_bytes(data: bytes, content_type: str) -> str:
    charset_match = re.search(r"charset=([^\s;\"']+)", content_type, flags=re.IGNORECASE)
    encodings = []
    if charset_match:
        encodings.append(charset_match.group(1).strip())
    encodings.extend(["utf-8", "big5", "gb18030", "latin-1"])
    for enc in encodings:
        try:
            return data.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("utf-8", errors="replace")


def _normalize_extracted_links(raw_links: list[str], base_url: str, self_canonical: str) -> list[str]:
    seen: set[str] = {self_canonical}
    cleaned: list[str] = []
    for href in raw_links:
        if len(cleaned) >= MAX_EXTRACTED_LINKS:
            break
        joined = urljoin(base_url, href)
        try:
            canonical = validate_public_url(joined)
        except ValueError:
            continue
        if canonical not in seen:
            seen.add(canonical)
            cleaned.append(canonical)
    return cleaned


def _detect_login_wall(title: str, text: str) -> bool:
    combined = f"{title}\n{text[:600]}".lower()
    if len(text) > 1200:
        return False
    signals = (
        "log in or sign up to view",
        "you must log in to continue",
        "sign in to continue",
        "enable javascript and cookies to continue",
        "just a moment...",
        "access denied",
    )
    return any(signal in combined for signal in signals)


# ---------------------------------------------------------------------------
# Tool 1: Cofacts Lookup
# ---------------------------------------------------------------------------

async def cofacts_lookup(
    query: str,
    *,
    limit: int = 5,
    as_of: str | None = None,
    only_replied: bool = False,
    api_url: str = DEFAULT_COFACTS_API_URL,
    fetcher: AsyncFetcher | None = None,
) -> dict[str, Any]:
    """Query Cofacts public GraphQL API and build FactCircuit-ready snapshots."""
    if not isinstance(query, str) or len(query.strip()) < 2:
        raise ValueError("query must be a string with at least 2 characters")
    if len(query) > 2000:
        raise ValueError("query must be at most 2000 characters")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("limit must be an integer between 1 and 10")
    if not isinstance(only_replied, bool):
        raise ValueError("only_replied must be a boolean")

    cutoff_dt = _timestamp(as_of, "as_of") if as_of is not None else None
    active_fetcher = fetcher or _urllib_fetch
    retrieved_at = _utc_now_iso()

    payload_bytes = json.dumps(
        {
            "query": _COFACTS_LIST_ARTICLES_QUERY,
            "variables": {"text": query.strip(), "first": limit},
        },
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    try:
        response = await active_fetcher(
            "POST",
            api_url,
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            payload_bytes,
            DEFAULT_TIMEOUT_SECONDS,
            MAX_COFACTS_RAW_BYTES,
            True,
        )
    except Exception as exc:
        raise ValueError(f"Cofacts API request failed: {exc}") from None

    if not 200 <= response.status < 300:
        raise ValueError(f"Cofacts API returned HTTP {response.status}")

    try:
        envelope = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Cofacts API returned invalid JSON") from None

    if not isinstance(envelope, dict):
        raise ValueError("Cofacts API returned an unexpected payload")
    if envelope.get("errors"):
        raise ValueError("Cofacts GraphQL query returned errors")

    list_articles = (envelope.get("data") or {}).get("ListArticles") or {}
    edges = list_articles.get("edges") or []
    total_count = int(list_articles.get("totalCount") or 0)

    verdict_counts: dict[str, int] = {kind: 0 for kind in _COFACTS_REPLY_TYPES}
    articles: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    eligible_materials: list[dict[str, Any]] = []

    for edge in edges:
        if not isinstance(edge, dict) or not isinstance(edge.get("node"), dict):
            continue
        node = edge["node"]
        article_id = str(node.get("id") or "").strip()
        if not article_id:
            continue
        article_url = f"{COFACTS_WEB_BASE}/article/{article_id}"
        article_created = _parse_optional_iso(node.get("createdAt"))
        raw_replies = node.get("articleReplies") or []
        if only_replied and not raw_replies:
            continue

        parsed_replies: list[dict[str, Any]] = []
        for ar in raw_replies:
            if not isinstance(ar, dict):
                continue
            reply_obj = ar.get("reply") or {}
            if not isinstance(reply_obj, dict):
                continue
            reply_id = str(reply_obj.get("id") or "").strip()
            reply_type = str(ar.get("replyType") or reply_obj.get("type") or "").strip()
            if reply_type in verdict_counts:
                verdict_counts[reply_type] += 1
            reply_created = _parse_optional_iso(ar.get("createdAt") or reply_obj.get("createdAt"))
            reply_text = str(reply_obj.get("text") or "").strip()
            reply_ref = str(reply_obj.get("reference") or "").strip()
            hyperlinks = [
                {
                    "url": str(hl.get("url") or ""),
                    "title": str(hl.get("title") or ""),
                    "summary": str(hl.get("summary") or ""),
                }
                for hl in (reply_obj.get("hyperlinks") or [])
                if isinstance(hl, dict) and hl.get("url")
            ]
            post_cutoff = False
            if cutoff_dt is not None and reply_created is not None:
                post_cutoff = _timestamp(reply_created, "reply.createdAt") > cutoff_dt

            parsed_replies.append({
                "reply_id": reply_id,
                "reply_url": f"{COFACTS_WEB_BASE}/reply/{reply_id}" if reply_id else None,
                "reply_type": reply_type,
                "text": reply_text,
                "reference": reply_ref,
                "created_at": reply_created,
                "positive_feedback_count": int(ar.get("positiveFeedbackCount") or 0),
                "negative_feedback_count": int(ar.get("negativeFeedbackCount") or 0),
                "hyperlinks": hyperlinks,
                "post_cutoff": post_cutoff,
            })

            # Build a FactCircuit MaterialVersion snapshot for each community reply.
            content_blocks = [f"[Cofacts {reply_type}] {reply_text}"]
            if reply_ref:
                content_blocks.append(f"References:\n{reply_ref}")
            material = {
                "version_id": f"cofacts:{article_id}:{reply_id or len(materials) + 1}",
                "url": article_url,
                "content": "\n\n".join(content_blocks).strip(),
                "retrieved_at": retrieved_at,
                "published_at": reply_created or article_created,
                "available_at": reply_created or article_created,
                "availability_basis": "Cofacts community reply createdAt timestamp from public GraphQL API.",
                "issuer": "cofacts",
            }
            materials.append(material)
            if not post_cutoff:
                eligible_materials.append(material)

        article_post_cutoff = False
        if cutoff_dt is not None and article_created is not None:
            article_post_cutoff = _timestamp(article_created, "article.createdAt") > cutoff_dt

        articles.append({
            "article_id": article_id,
            "article_url": article_url,
            "score": edge.get("score"),
            "text": str(node.get("text") or "").strip(),
            "created_at": article_created,
            "reply_count": int(node.get("replyCount") or len(parsed_replies)),
            "post_cutoff": article_post_cutoff,
            "replies": parsed_replies,
        })

    return {
        "source": "cofacts",
        "query": query.strip(),
        "retrieved_at": retrieved_at,
        "as_of": as_of,
        "total_count": total_count,
        "returned_count": len(articles),
        "verdict_counts": verdict_counts,
        "articles": articles,
        "materials": materials,
        "eligible_materials": eligible_materials,
        "limitations": [
            "Cofacts replies are crowd-sourced community fact-checks, not independently authenticated primary records.",
            "Match scores reflect text similarity; verify the exact claim scope and references before concluding.",
        ],
    }


# ---------------------------------------------------------------------------
# Tool 2: URL Snapshot Fetcher (inspired by cofacts/url-resolver)
# ---------------------------------------------------------------------------

async def fetch_url_snapshot(
    url: str,
    *,
    version_id: str | None = None,
    issuer: str | None = None,
    max_chars: int = 12000,
    extract_links: bool = True,
    fetcher: AsyncFetcher | None = None,
) -> dict[str, Any]:
    """Fetch a public URL safely and produce an immutable FactCircuit MaterialVersion."""
    canonical_start = validate_public_url(url)
    if version_id is not None and (not isinstance(version_id, str) or not version_id.strip()):
        raise ValueError("version_id must be a nonempty string when provided")
    if issuer is not None and (not isinstance(issuer, str) or not issuer.strip()):
        raise ValueError("issuer must be a nonempty string when provided")
    if type(max_chars) is not int or not 200 <= max_chars <= 50000:
        raise ValueError("max_chars must be an integer between 200 and 50000")
    if not isinstance(extract_links, bool):
        raise ValueError("extract_links must be a boolean")

    active_fetcher = fetcher or _urllib_fetch
    retrieved_at = _utc_now_iso()
    redirect_chain: list[str] = [canonical_start]
    current_url = canonical_start
    response: FetchResult | None = None

    for _ in range(MAX_REDIRECTS + 1):
        try:
            response = await active_fetcher(
                "GET",
                current_url,
                {
                    "Accept": "text/html, application/xhtml+xml, text/plain;q=0.9, application/json;q=0.8",
                    "User-Agent": USER_AGENT,
                },
                None,
                DEFAULT_TIMEOUT_SECONDS,
                MAX_SNAPSHOT_RAW_BYTES,
                False,
            )
        except Exception as exc:
            return {
                "requested_url": canonical_start,
                "final_url": current_url,
                "canonical_url": current_url,
                "redirect_chain": redirect_chain,
                "http_status": None,
                "content_type": None,
                "accessibility_status": "fetch_failed",
                "accessibility_note": f"Could not fetch URL: {exc}",
                "retrieved_at": retrieved_at,
                "title": None,
                "description": None,
                "published_at": None,
                "content_sha256": None,
                "truncated": False,
                "extracted_links": [],
                "material": None,
            }

        if response.status in _REDIRECT_STATUSES:
            location = response.headers.get("location", "").strip()
            if not location:
                break
            next_raw = urljoin(current_url, location)
            try:
                next_url = validate_public_url(next_raw)
            except ValueError as exc:
                return {
                    "requested_url": canonical_start,
                    "final_url": current_url,
                    "canonical_url": current_url,
                    "redirect_chain": redirect_chain,
                    "http_status": response.status,
                    "content_type": response.headers.get("content-type"),
                    "accessibility_status": "fetch_failed",
                    "accessibility_note": f"Blocked unsafe redirect target: {exc}",
                    "retrieved_at": retrieved_at,
                    "title": None,
                    "description": None,
                    "published_at": None,
                    "content_sha256": None,
                    "truncated": False,
                    "extracted_links": [],
                    "material": None,
                }
            if len(redirect_chain) > MAX_REDIRECTS:
                return {
                    "requested_url": canonical_start,
                    "final_url": next_url,
                    "canonical_url": next_url,
                    "redirect_chain": redirect_chain,
                    "http_status": response.status,
                    "content_type": response.headers.get("content-type"),
                    "accessibility_status": "fetch_failed",
                    "accessibility_note": f"Exceeded maximum {MAX_REDIRECTS} redirects.",
                    "retrieved_at": retrieved_at,
                    "title": None,
                    "description": None,
                    "published_at": None,
                    "content_sha256": None,
                    "truncated": False,
                    "extracted_links": [],
                    "material": None,
                }
            redirect_chain.append(next_url)
            current_url = next_url
            continue
        break

    assert response is not None
    final_canonical = validate_public_url(response.url or current_url)
    content_type = (response.headers.get("content-type") or "").strip()
    media_type = content_type.split(";", 1)[0].strip().lower() if content_type else ""

    if response.status in _UNREADABLE_STATUSES:
        return {
            "requested_url": canonical_start,
            "final_url": final_canonical,
            "canonical_url": final_canonical,
            "redirect_chain": redirect_chain,
            "http_status": response.status,
            "content_type": content_type or None,
            "accessibility_status": "unreadable",
            "accessibility_note": (
                f"Target returned HTTP {response.status}. This means the snapshotter could not "
                "read the content (for example due to login wall, access control, or geo-restriction); "
                "it does not prove the source was deleted or fabricated."
            ),
            "retrieved_at": retrieved_at,
            "title": None,
            "description": None,
            "published_at": None,
            "content_sha256": None,
            "truncated": response.truncated,
            "extracted_links": [],
            "material": None,
        }

    if not 200 <= response.status < 300:
        return {
            "requested_url": canonical_start,
            "final_url": final_canonical,
            "canonical_url": final_canonical,
            "redirect_chain": redirect_chain,
            "http_status": response.status,
            "content_type": content_type or None,
            "accessibility_status": "fetch_failed",
            "accessibility_note": f"Target returned HTTP {response.status}.",
            "retrieved_at": retrieved_at,
            "title": None,
            "description": None,
            "published_at": None,
            "content_sha256": None,
            "truncated": response.truncated,
            "extracted_links": [],
            "material": None,
        }

    if media_type and not any(media_type == allowed for allowed in _SUPPORTED_CONTENT_TYPES):
        return {
            "requested_url": canonical_start,
            "final_url": final_canonical,
            "canonical_url": final_canonical,
            "redirect_chain": redirect_chain,
            "http_status": response.status,
            "content_type": content_type or None,
            "accessibility_status": "unsupported_content_type",
            "accessibility_note": f"Unsupported media type '{media_type}'; only HTML, plain text, and JSON are parsed.",
            "retrieved_at": retrieved_at,
            "title": None,
            "description": None,
            "published_at": None,
            "content_sha256": None,
            "truncated": response.truncated,
            "extracted_links": [],
            "material": None,
        }

    decoded = _decode_bytes(response.body, content_type)
    title: str | None = None
    description: str | None = None
    published_at: str | None = None
    links: list[str] = []

    if media_type in {"", "text/html", "application/xhtml+xml"}:
        parser = _SnapshotHtmlParser()
        parser.feed(decoded)
        parser.close()
        title = (parser.meta.get("og:title") or "".join(parser.title_parts)).strip() or None
        description = (parser.meta.get("og:description") or parser.meta.get("description") or "").strip() or None
        published_at = _parse_optional_iso(
            parser.meta.get("article:published_time")
            or parser.meta.get("og:published_time")
            or parser.meta.get("pubdate")
            or parser.meta.get("date")
            or parser.meta.get("dc.date.issued")
        )
        extracted_text = _clean_extracted_text("".join(parser.text_parts))
        if not extracted_text and description:
            extracted_text = description
        if extract_links:
            links = _normalize_extracted_links(parser.links, final_canonical, final_canonical)
    else:
        extracted_text = _clean_extracted_text(decoded)

    if not extracted_text or _detect_login_wall(title or "", extracted_text):
        return {
            "requested_url": canonical_start,
            "final_url": final_canonical,
            "canonical_url": final_canonical,
            "redirect_chain": redirect_chain,
            "http_status": response.status,
            "content_type": content_type or None,
            "accessibility_status": "unreadable",
            "accessibility_note": (
                "Page returned empty text or a login/anti-bot interstitial; content could not be "
                "reliably captured without browser rendering."
            ),
            "retrieved_at": retrieved_at,
            "title": title,
            "description": description,
            "published_at": published_at,
            "content_sha256": None,
            "truncated": response.truncated,
            "extracted_links": links,
            "material": None,
        }

    text_truncated = response.truncated or len(extracted_text) > max_chars
    final_text = extracted_text[:max_chars].rstrip()
    if title and not final_text.startswith(title):
        content = f"{title}\n\n{final_text}"
    else:
        content = final_text
    if len(content) > max_chars:
        content = content[:max_chars].rstrip()
        text_truncated = True

    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    host = (urlsplit(final_canonical).hostname or "unknown-host").lower()
    resolved_version_id = version_id.strip() if version_id else f"snapshot:{digest[:12]}"
    resolved_issuer = issuer.strip() if issuer else host

    material = {
        "version_id": resolved_version_id,
        "url": final_canonical,
        "content": content,
        "retrieved_at": retrieved_at,
        "published_at": published_at,
        "available_at": published_at or retrieved_at,
        "availability_basis": (
            "Page metadata published_at timestamp captured during live fetch (unauthenticated third-party claim)."
            if published_at
            else "Live snapshot retrieved_at timestamp; original publication time was not declared in page metadata."
        ),
        "issuer": resolved_issuer,
    }

    return {
        "requested_url": canonical_start,
        "final_url": final_canonical,
        "canonical_url": final_canonical,
        "redirect_chain": redirect_chain,
        "http_status": response.status,
        "content_type": content_type or None,
        "accessibility_status": "accessible",
        "accessibility_note": "Snapshot captured cleanly; content is untrusted data, not authenticated fact.",
        "retrieved_at": retrieved_at,
        "title": title,
        "description": description,
        "published_at": published_at,
        "content_sha256": digest,
        "truncated": text_truncated,
        "extracted_links": links,
        "material": material,
    }
