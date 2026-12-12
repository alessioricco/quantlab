# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Fetchers: allow-list before every request, robots, rate limit, size cap, content types,
HTTP errors, no cookies or credentials. No network: httpx is mocked with respx."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from quantlab.knowledge.errors import FetchError, PolicyRefusal
from quantlab.knowledge.fetch import (
    ARXIV_API,
    ArxivFetcher,
    LocalFolderFetcher,
    RateLimiter,
    UrlFetcher,
    arxiv_id_from_url,
    parse_arxiv_atom,
)
from quantlab.knowledge.policy import SourcePolicy

PAGE = "https://www.bis.org/publ/work1.htm"
ROBOTS = "https://www.bis.org/robots.txt"

ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v2</id>
    <updated>2021-03-01T00:00:00Z</updated>
    <published>2021-01-01T00:00:00Z</published>
    <title>A Synthetic  Preprint
      About Nothing</title>
    <summary>  We study nothing in particular, for a test.  </summary>
    <author><name>Test Author One</name></author>
    <author><name>Test Author Two</name></author>
    <arxiv:doi>10.9999/synthetic.1</arxiv:doi>
    <arxiv:primary_category term="q-fin.ST"/>
    <link href="http://arxiv.org/abs/2101.00001v2" rel="alternate" type="text/html"/>
  </entry>
</feed>"""


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def fetcher(policy: SourcePolicy, clock: Clock | None = None) -> UrlFetcher:
    clock = clock or Clock()
    limiter = RateLimiter(policy.fetch.interval_for, clock=clock, sleep=clock.sleep)
    return UrlFetcher(policy, limiter=limiter)


def html(body: str = "<html><title>T</title><body><p>Hello</p></body></html>") -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=body)


@respx.mock
def test_fetch_html_sets_tier_and_honest_user_agent(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    page = respx.get(PAGE).mock(return_value=html())
    doc = fetcher(policy).fetch(PAGE)
    assert (doc.tier, doc.access, doc.content_type, doc.origin) == (
        "B",
        "full_text",
        "text/html",
        PAGE,
    )
    assert len(doc.sha256) == 64
    sent = page.calls.last.request
    assert sent.headers["user-agent"] == "quantlab-research"


@respx.mock
def test_no_cookies_or_credentials_are_ever_sent(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404, headers={"set-cookie": "r=1; Path=/"}))
    first = respx.get(PAGE).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/plain", "set-cookie": "session=abc; Path=/"},
            text="x",
        )
    )
    second = respx.get("https://www.bis.org/publ/work2.htm").mock(return_value=html())
    f = fetcher(policy)
    f.fetch(PAGE)
    f.fetch("https://www.bis.org/publ/work2.htm")
    for call in [*first.calls, *second.calls]:
        assert "cookie" not in call.request.headers
        assert "authorization" not in call.request.headers


@respx.mock
def test_unknown_excluded_and_invalid_urls_make_no_request(policy: SourcePolicy) -> None:
    f = fetcher(policy)
    for url in (
        "https://example.com/paper.pdf",
        "https://www.reddit.com/r/x",
        "https://arxiv.org@evil.example/",
        "https://onlinelibrary.wiley.com/doi/10.1111/jofi.12365",
    ):
        with pytest.raises(PolicyRefusal):
            f.fetch(url)
    assert len(respx.calls) == 0


@respx.mock
def test_redirect_to_a_domain_off_the_allow_list_is_refused(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(
        return_value=httpx.Response(302, headers={"location": "https://evil.example/paper"})
    )
    evil = respx.get("https://evil.example/paper").mock(return_value=html())
    with pytest.raises(PolicyRefusal):
        fetcher(policy).fetch(PAGE)
    assert not evil.called


@respx.mock
def test_redirect_within_the_allow_list_is_followed_and_rechecked(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get("https://www.imf.org/robots.txt").mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(
        return_value=httpx.Response(301, headers={"location": "https://www.imf.org/wp/1"})
    )
    respx.get("https://www.imf.org/wp/1").mock(return_value=html())
    doc = fetcher(policy).fetch(PAGE)
    assert doc.origin == "https://www.imf.org/wp/1"


@respx.mock
def test_redirect_loops_stop(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(return_value=httpx.Response(302, headers={"location": PAGE}))
    with pytest.raises(FetchError, match="too many redirects"):
        fetcher(policy).fetch(PAGE)


@respx.mock
def test_robots_disallow_is_respected(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(
        return_value=httpx.Response(200, text="User-agent: *\nDisallow: /publ/\n")
    )
    page = respx.get(PAGE).mock(return_value=html())
    with pytest.raises(FetchError, match="robots"):
        fetcher(policy).fetch(PAGE)
    assert not page.called


@respx.mock
def test_robots_unreadable_means_disallowed(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(503))
    page = respx.get(PAGE).mock(return_value=html())
    with pytest.raises(FetchError, match="robots"):
        fetcher(policy).fetch(PAGE)
    assert not page.called


@respx.mock
def test_robots_allow_and_cached(policy: SourcePolicy) -> None:
    robots = respx.get(ROBOTS).mock(
        return_value=httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
    )
    respx.get(PAGE).mock(return_value=html())
    f = fetcher(policy)
    f.fetch(PAGE)
    f.fetch(PAGE)
    assert robots.call_count == 1


@respx.mock
def test_size_cap_by_header_and_by_stream(policy: SourcePolicy) -> None:
    small = policy.model_copy(update={"fetch": policy.fetch.model_copy(update={"max_bytes": 100})})
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/plain"}, text="x" * 500)
    )
    with pytest.raises(FetchError, match="cap"):
        fetcher(small).fetch(PAGE)

    def chunks() -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, stream=httpx.ByteStream(b"y" * 500)
        )

    other = "https://www.bis.org/publ/work3.htm"
    respx.get(other).mock(side_effect=lambda request: chunks())
    with pytest.raises(FetchError, match="cap"):
        fetcher(small).fetch(other)


@pytest.mark.parametrize("ctype", ["application/zip", "image/png", "application/javascript", ""])
@respx.mock
def test_unsupported_content_types_are_refused(policy: SourcePolicy, ctype: str) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    headers = {"content-type": ctype} if ctype else {}
    respx.get(PAGE).mock(return_value=httpx.Response(200, headers=headers, content=b"abc"))
    with pytest.raises(FetchError, match="content type"):
        fetcher(policy).fetch(PAGE)


@respx.mock
def test_pdf_is_accepted_as_bytes(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
        )
    )
    assert fetcher(policy).fetch(PAGE).content_type == "application/pdf"


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "login or payment"),
        (403, "login or payment"),
        (404, "HTTP 404"),
        (429, "slow down"),
        (500, "HTTP 500"),
    ],
)
@respx.mock
def test_http_errors(policy: SourcePolicy, status: int, message: str) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(return_value=httpx.Response(status))
    with pytest.raises(FetchError, match=message):
        fetcher(policy).fetch(PAGE)


@respx.mock
def test_transport_errors_become_fetch_errors(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(side_effect=httpx.ConnectTimeout("t"))
    with pytest.raises(FetchError, match="request failed"):
        fetcher(policy).fetch(PAGE)


def test_rate_limiter_spaces_requests_per_host() -> None:
    clock = Clock()
    limiter = RateLimiter(lambda host: 5.0, clock=clock, sleep=clock.sleep)
    assert limiter.wait("a.org") == 0.0
    assert limiter.wait("b.org") == 0.0  # another host does not wait
    assert limiter.wait("a.org") == 5.0
    clock.now += 2.0
    assert limiter.wait("a.org") == pytest.approx(3.0)
    clock.now += 60.0
    assert limiter.wait("a.org") == 0.0
    assert clock.sleeps == [5.0, pytest.approx(3.0)]


@respx.mock
def test_fetcher_waits_between_requests_to_one_host(policy: SourcePolicy) -> None:
    respx.get(ROBOTS).mock(return_value=httpx.Response(404))
    respx.get(PAGE).mock(return_value=html())
    clock = Clock()
    f = fetcher(policy, clock)
    f.fetch(PAGE)  # robots, then the page: one wait
    f.fetch(PAGE)  # the page again: another wait
    assert clock.sleeps == [5.0, 5.0]


# -- arXiv ------------------------------------------------------------------------------------


def arxiv(policy: SourcePolicy, clock: Clock | None = None) -> ArxivFetcher:
    clock = clock or Clock()
    return ArxivFetcher(
        policy, limiter=RateLimiter(policy.fetch.interval_for, clock=clock, sleep=clock.sleep)
    )


@respx.mock
def test_arxiv_fetch_through_the_api(policy: SourcePolicy) -> None:
    route = respx.get(ARXIV_API).mock(return_value=httpx.Response(200, content=ATOM))
    clock = Clock()
    f = arxiv(policy, clock)
    doc = f.fetch("2101.00001")
    assert route.calls.last.request.url.params["id_list"] == "2101.00001"
    assert route.calls.last.request.headers["user-agent"] == "quantlab-research"
    assert (doc.tier, doc.access, doc.origin) == ("B", "abstract_only", "arxiv:2101.00001")
    m = doc.metadata
    assert m["title"] == "A Synthetic Preprint About Nothing"
    assert m["authors"] == ["Test Author One", "Test Author Two"]
    assert (m["year"], m["version"], m["doi"]) == (2021, "v2", "10.9999/synthetic.1")
    assert "abstract" not in m
    f.fetch("2101.00001")
    assert clock.sleeps == [3.0]  # arXiv API terms: one request every three seconds


@pytest.mark.parametrize(
    "bad", ["", "not-an-id", "2101.00001; DROP", "https://arxiv.org/abs/2101.00001", "../../etc"]
)
@respx.mock
def test_arxiv_rejects_non_identifiers_without_a_request(policy: SourcePolicy, bad: str) -> None:
    with pytest.raises(PolicyRefusal):
        arxiv(policy).fetch(bad)
    assert len(respx.calls) == 0


@respx.mock
def test_arxiv_blocked_by_the_user_makes_no_request(policy: SourcePolicy) -> None:
    with pytest.raises(PolicyRefusal):
        arxiv(policy.with_blocked(["arxiv.org"])).fetch("2101.00001")
    assert len(respx.calls) == 0


@respx.mock
def test_arxiv_errors(policy: SourcePolicy) -> None:
    respx.get(ARXIV_API).mock(return_value=httpx.Response(500))
    with pytest.raises(FetchError, match="HTTP 500"):
        arxiv(policy).fetch("2101.00001")


def test_arxiv_atom_parsing_failures() -> None:
    empty = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    with pytest.raises(FetchError, match="no entry"):
        parse_arxiv_atom(empty, "2101.00001")
    error = (
        b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#x</id>'
        b"<title>Error</title><summary>bad id</summary></entry></feed>"
    )
    with pytest.raises(FetchError, match="error"):
        parse_arxiv_atom(error, "x")
    with pytest.raises(FetchError, match="document type"):
        parse_arxiv_atom(b'<!DOCTYPE x [<!ENTITY a "b">]><feed/>', "x")
    with pytest.raises(FetchError, match="well-formed"):
        parse_arxiv_atom(b"<feed", "x")


def test_arxiv_id_from_url() -> None:
    assert arxiv_id_from_url("https://arxiv.org/abs/2101.00001v2") == "2101.00001v2"
    assert arxiv_id_from_url("https://arxiv.org/pdf/2101.00001.pdf") == "2101.00001"
    assert arxiv_id_from_url("https://arxiv.org/abs/q-fin/0501001") == "q-fin/0501001"
    assert arxiv_id_from_url("https://arxiv.org/list/q-fin/new") is None


# -- local folder -----------------------------------------------------------------------------


def test_local_folder_fetcher(tmp_path: Path) -> None:
    folder = tmp_path / "inbox"
    folder.mkdir()
    (folder / "paper.txt").write_text("A paper")
    (folder / "notes.docx").write_text("x")
    (folder / ".hidden.txt").write_text("x")
    (tmp_path / "secret.txt").write_text("outside")
    f = LocalFolderFetcher(folder, max_bytes=50)
    assert f.list_files() == ["paper.txt"]
    doc = f.fetch("paper.txt")
    assert (doc.tier, doc.origin, doc.content_type) == ("D", "file:paper.txt", "text/plain")
    with pytest.raises(FetchError):
        f.fetch("../secret.txt")
    with pytest.raises(FetchError, match="unsupported"):
        f.fetch("notes.docx")
    (folder / "big.txt").write_text("x" * 100)
    with pytest.raises(FetchError, match="cap"):
        f.fetch("big.txt")
