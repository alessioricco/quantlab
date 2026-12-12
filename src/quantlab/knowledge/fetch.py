# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Fetchers and the search port (docs/07-knowledge.md, docs/adr/0006-knowledge-sources.md).

Every network fetcher asks the source policy before each request, including after every
redirect, honours robots.txt, waits a per-host interval, identifies itself honestly, caps
the download size, and sends no cookies or credentials. A login or payment wall is
reported, never worked around. Fetched bytes are data: nothing here parses them beyond
what is needed to store them.
"""

from __future__ import annotations

import hashlib
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from quantlab.clock import utc_now
from quantlab.knowledge.cards import Access
from quantlab.knowledge.errors import FetchError, PolicyRefusal
from quantlab.knowledge.policy import Decision, SourcePolicy, Tier
from quantlab.knowledge.text import HTML_TYPES, PDF_TYPES, SUPPORTED_TYPES, TEXT_TYPES

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_ID = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d{1,3})?$")
_ARXIV_URL = re.compile(r"^https://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/([^?#]+?)(?:\.pdf)?$")
_ATOM = "{http://www.w3.org/2005/Atom}"
_ARX = "{http://arxiv.org/schemas/atom}"
_ROBOTS_MAX = 500_000
_SUFFIX_TYPES = {
    ".txt": TEXT_TYPES[0],
    ".md": "text/markdown",
    ".html": HTML_TYPES[0],
    ".htm": HTML_TYPES[0],
    ".pdf": PDF_TYPES[0],
}


@dataclass(frozen=True)
class FetchedDocument:
    """A document as fetched. ``content`` is private: it is stored, never re-served."""

    content: bytes = field(repr=False)
    content_type: str
    origin: str  # final URL, "arxiv:<id>" or "file:<name>"
    tier: Tier
    access: Access
    fetched_at: datetime
    charset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    low_reliability: bool = False
    commercial_interest: bool = False

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class Fetcher(Protocol):
    def fetch(self, locator: str) -> FetchedDocument: ...


# -- search port ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str = ""


class SearchProvider(Protocol):
    configured: bool

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]: ...


class NullSearchProvider:
    """No provider is configured: discovery is by hand. Always returns nothing."""

    configured = False

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        return []


def discover(
    provider: SearchProvider, policy: SourcePolicy, query: str, *, limit: int = 10
) -> tuple[list[Decision], list[Decision]]:
    """Search, then split results by the allow-list before anything is fetched."""
    return policy.filter_urls(h.url for h in provider.search(query, limit=limit))


# -- rate limiting ---------------------------------------------------------------------------


class RateLimiter:
    """At least ``interval_for(host)`` seconds between two requests to the same host."""

    def __init__(
        self,
        interval_for: Callable[[str], float],
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._interval_for = interval_for
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._last: dict[str, float] = {}

    def wait(self, host: str) -> float:
        """Block until the host may be contacted again. Returns the seconds waited."""
        now = self._clock()
        waited = 0.0
        last = self._last.get(host)
        if last is not None:
            waited = max(0.0, last + self._interval_for(host) - now)
            if waited > 0:
                self._sleep(waited)
        self._last[host] = now + waited
        return waited


def _headers(policy: SourcePolicy, accept: str) -> dict[str, str]:
    return {"User-Agent": policy.fetch.user_agent, "Accept": accept}


def new_client(policy: SourcePolicy) -> httpx.Client:
    """An HTTP client that follows no redirects on its own and reads no ambient credentials
    (``trust_env=False``: no ``.netrc``, no proxy variables)."""
    return httpx.Client(
        follow_redirects=False, timeout=policy.fetch.timeout_seconds, trust_env=False
    )


@dataclass(frozen=True)
class _Raw:
    status_code: int
    headers: httpx.Headers
    content: bytes


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


# -- URL fetcher ------------------------------------------------------------------------------


class UrlFetcher:
    """Open-access HTML, text and PDF by URL, from allow-listed domains only."""

    def __init__(
        self,
        policy: SourcePolicy,
        *,
        client: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.policy = policy
        self._client = client or new_client(policy)
        self._limiter = limiter or RateLimiter(policy.fetch.interval_for)
        self._robots: dict[str, RobotFileParser | None] = {}

    def _get(self, url: str, accept: str) -> _Raw:
        """One request, body capped. Never carries cookies or credentials."""
        self._limiter.wait(_host(url))
        self._client.cookies.clear()
        cap = self.policy.fetch.max_bytes
        try:
            with self._client.stream("GET", url, headers=_headers(self.policy, accept)) as resp:
                declared = resp.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > cap:
                    raise FetchError(f"document is larger than the {cap}-byte cap")
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > cap:
                        raise FetchError(f"document is larger than the {cap}-byte cap")
                    chunks.append(chunk)
                return _Raw(resp.status_code, resp.headers, b"".join(chunks))
        except httpx.HTTPError as exc:
            raise FetchError(f"request failed: {type(exc).__name__}") from exc
        finally:
            self._client.cookies.clear()

    def _robots_for(self, host: str) -> RobotFileParser | None:
        """The host's robots rules; ``None`` means 'could not be read: treat as disallowed'."""
        if host in self._robots:
            return self._robots[host]
        parser: RobotFileParser | None = None
        url = f"https://{host}/robots.txt"
        for _ in range(3):
            if not self.policy.classify(url).fetchable:
                break
            try:
                resp = self._get(url, "text/plain")
            except FetchError:
                break
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                url = urljoin(url, resp.headers["location"])
                continue
            if resp.status_code == 200:
                parser = RobotFileParser()
                parser.parse(resp.content[:_ROBOTS_MAX].decode("utf-8", "replace").splitlines())
            elif 400 <= resp.status_code < 500 and resp.status_code not in (401, 403, 429):
                parser = RobotFileParser()
                parser.parse([])  # no robots file: nothing is disallowed
            break
        self._robots[host] = parser
        return parser

    def _allowed_by_robots(self, url: str) -> bool:
        parser = self._robots_for(_host(url))
        return parser is not None and parser.can_fetch(self.policy.fetch.user_agent, url)

    def fetch(self, locator: str) -> FetchedDocument:
        url = locator
        for _hop in range(self.policy.fetch.max_redirects + 1):
            decision = self.policy.require_fetchable(url)  # before every request
            assert decision.tier is not None
            assert decision.rule is not None
            if decision.rule.api is not None:
                raise PolicyRefusal(
                    f"'{decision.rule.domain}' is reached through its official API "
                    f"({decision.rule.api}), not by URL"
                )
            if not self._allowed_by_robots(url):
                raise FetchError(f"robots.txt on '{decision.host}' does not allow this fetch")
            resp = self._get(url, "text/html, text/plain, application/pdf;q=0.9")
            status = resp.status_code
            if status in (301, 302, 303, 307, 308):
                target = resp.headers.get("location")
                if not target:
                    raise FetchError("redirect without a location")
                url = urljoin(url, target)
                continue
            if status in (401, 402, 403, 407):
                raise FetchError(
                    f"HTTP {status}: the document needs a login or payment. Paywalls are not "
                    "circumvented; supply your own copy with ingest-file"
                )
            if status == 429:
                raise FetchError("HTTP 429: the site asked us to slow down; try again later")
            if status != 200:
                raise FetchError(f"HTTP {status}")
            ctype, charset = _content_type(resp)
            if ctype not in SUPPORTED_TYPES:
                raise FetchError(f"unsupported content type '{ctype or 'missing'}'")
            tier_policy = self.policy.tiers[decision.tier]
            return FetchedDocument(
                content=resp.content,
                content_type=ctype,
                charset=charset,
                origin=url,
                tier=decision.tier,
                access=decision.rule.access,
                fetched_at=utc_now(),
                metadata={"url": url},
                commercial_interest=tier_policy.commercial_interest,
            )
        raise FetchError("too many redirects")


def _content_type(resp: _Raw) -> tuple[str, str | None]:
    raw = resp.headers.get("content-type", "")
    ctype = raw.split(";")[0].strip().lower()
    m = re.search(r"charset=\"?([\w\-]+)", raw, re.I)
    return ctype, (m.group(1) if m else None)


# -- arXiv ------------------------------------------------------------------------------------


def arxiv_id_from_url(url: str) -> str | None:
    """The arXiv identifier in an ``arxiv.org/abs/...`` or ``/pdf/...`` URL, if any."""
    m = _ARXIV_URL.match(url)
    if m and ARXIV_ID.match(m.group(1)):
        return m.group(1)
    return None


class ArxivFetcher:
    """arXiv metadata and abstract through the official API (one id per call).

    Only descriptive metadata is retrieved (CC0 under arXiv's API terms). E-prints are not
    downloaded here: they remain under their authors' licences, and PDF text extraction is
    not available in this build anyway. The card records ``access: abstract_only``.
    """

    def __init__(
        self,
        policy: SourcePolicy,
        *,
        client: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.policy = policy
        self._client = client or new_client(policy)
        self._limiter = limiter or RateLimiter(policy.fetch.interval_for)

    def fetch(self, locator: str) -> FetchedDocument:
        arxiv_id = locator.strip()
        if not ARXIV_ID.match(arxiv_id):
            raise PolicyRefusal(f"'{arxiv_id[:40]}' is not an arXiv identifier")
        decision = self.policy.require_fetchable(ARXIV_API)
        assert decision.tier is not None
        self._limiter.wait(_host(ARXIV_API))
        self._client.cookies.clear()
        try:
            resp = self._client.get(
                ARXIV_API,
                params={"id_list": arxiv_id, "max_results": "1"},
                headers=_headers(self.policy, "application/atom+xml"),
            )
        except httpx.HTTPError as exc:
            raise FetchError(f"arXiv API request failed: {type(exc).__name__}") from exc
        finally:
            self._client.cookies.clear()
        if resp.status_code != 200:
            raise FetchError(f"arXiv API returned HTTP {resp.status_code}")
        if len(resp.content) > self.policy.fetch.max_bytes:
            raise FetchError("arXiv API response is larger than the size cap")
        meta = parse_arxiv_atom(resp.content, arxiv_id)
        body = f"{meta['title']}\n\nAbstract\n\n{meta.pop('abstract')}\n"
        return FetchedDocument(
            content=body.encode("utf-8"),
            content_type=TEXT_TYPES[0],
            charset="utf-8",
            origin=f"arxiv:{meta['arxiv_id']}",
            tier=decision.tier,
            access="abstract_only",
            fetched_at=utc_now(),
            metadata=meta,
        )


def _text(node: ET.Element | None) -> str:
    return " ".join((node.text or "").split()) if node is not None else ""


def parse_arxiv_atom(data: bytes, requested_id: str) -> dict[str, Any]:
    """Metadata of the single entry in an arXiv API Atom response."""
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise FetchError("arXiv API response contains a document type declaration; refused")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FetchError("arXiv API response is not well-formed XML") from exc
    entries = root.findall(f"{_ATOM}entry")
    if not entries:
        raise FetchError(f"arXiv has no entry for '{requested_id}'")
    entry = entries[0]
    entry_id = _text(entry.find(f"{_ATOM}id"))
    title = _text(entry.find(f"{_ATOM}title"))
    if "/api/errors" in entry_id or title.lower() == "error":
        raise FetchError("arXiv API reported an error for this identifier")
    versioned = entry_id.rsplit("/abs/", 1)[-1]
    m = re.match(r"^(.*?)(v\d+)?$", versioned)
    assert m is not None
    published = _text(entry.find(f"{_ATOM}published"))
    updated = _text(entry.find(f"{_ATOM}updated"))
    abstract = _text(entry.find(f"{_ATOM}summary"))
    if not title or not abstract:
        raise FetchError("arXiv API entry has no title or abstract")
    primary = entry.find(f"{_ARX}primary_category")
    return {
        "source": "arxiv",
        "arxiv_id": m.group(1),
        "version": m.group(2) or "",
        "title": title,
        "abstract": abstract,
        "authors": [_text(a.find(f"{_ATOM}name")) for a in entry.findall(f"{_ATOM}author")],
        "year": int(published[:4]) if published[:4].isdigit() else None,
        "published": published,
        "updated": updated,
        "doi": _text(entry.find(f"{_ARX}doi")) or None,
        "journal_ref": _text(entry.find(f"{_ARX}journal_ref")) or None,
        "primary_category": primary.get("term") if primary is not None else None,
        "url": f"https://arxiv.org/abs/{m.group(1)}",
    }


# -- local folder (tier D) ---------------------------------------------------------------------


class LocalFolderFetcher:
    """User-supplied files from one folder. Tier D, on the user's authority."""

    def __init__(self, folder: Path, *, max_bytes: int = 20_000_000) -> None:
        self.folder = Path(folder).resolve()
        self.max_bytes = max_bytes

    def list_files(self) -> list[str]:
        if not self.folder.is_dir():
            return []
        return sorted(
            p.name
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in _SUFFIX_TYPES and not p.name.startswith(".")
        )

    def fetch(self, locator: str) -> FetchedDocument:
        path = (self.folder / locator).resolve()
        if path.parent != self.folder or not path.is_file():
            raise FetchError(f"'{Path(locator).name}' is not a file in the watched folder")
        ctype = _SUFFIX_TYPES.get(path.suffix.lower())
        if ctype is None:
            raise FetchError(
                f"unsupported file type '{path.suffix}'; supported: {sorted(_SUFFIX_TYPES)}"
            )
        if path.stat().st_size > self.max_bytes:
            raise FetchError(f"file is larger than the {self.max_bytes}-byte cap")
        return FetchedDocument(
            content=path.read_bytes(),
            content_type=ctype,
            origin=f"file:{path.name}",
            tier="D",
            access="full_text",
            fetched_at=utc_now(),
            metadata={"filename": path.name},
        )
