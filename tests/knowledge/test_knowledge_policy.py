# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Source-policy matching, tier assignment and URL strictness."""

from __future__ import annotations

import pytest

from quantlab.knowledge.errors import PolicyRefusal
from quantlab.knowledge.fetch import NullSearchProvider, SearchHit, discover
from quantlab.knowledge.policy import SourcePolicy, load_policy


@pytest.mark.parametrize(
    ("url", "tier"),
    [
        ("https://www.bis.org/publ/work1.htm", "B"),
        ("https://BIS.ORG/publ/work1.htm", "B"),
        ("https://www.federalreserve.gov/econres/feds/x.htm", "B"),
        ("https://www.ecb.europa.eu/pub/pdf/scpwps/ecb.wp1.en.pdf", "B"),
        ("https://www.bankofengland.co.uk/working-paper/2020/x", "B"),
        ("https://www.imf.org:443/en/Publications/WP/x", "B"),
        ("https://www.aqr.com/Insights/Research/x", "C"),
        ("https://export.arxiv.org/api/query", "B"),
    ],
)
def test_allowed_domains_get_their_tier(policy: SourcePolicy, url: str, tier: str) -> None:
    d = policy.classify(url)
    assert (d.verdict, d.tier) == ("allowed", tier)


def test_tier_a_publishers_are_metadata_only(policy: SourcePolicy) -> None:
    d = policy.classify("https://onlinelibrary.wiley.com/doi/10.1111/jofi.12365")
    assert (d.verdict, d.tier, d.fetchable) == ("metadata_only", "A", False)
    with pytest.raises(PolicyRefusal):
        policy.require_fetchable(d.url)


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org@evil.example/abs/1",  # userinfo trick
        "https://user:pw@www.bis.org/x",
        "https://www.bis.org:8443/x",  # non-default port
        "http://www.bis.org/x",  # not https
        "ftp://www.bis.org/x",
        "https://xn--arxv-7ra.org/abs/1",  # punycode look-alike
        "https://arxіv.org/abs/1",  # Cyrillic i
        "https://93.184.216.34/x",
        "https://[::1]/x",
        "https://www.bis.org\\@evil.example/x",
        "https://www.bis.org /x",
        "https:///x",
        "",
        "javascript:alert(1)",
    ],
)
def test_malformed_or_tricky_urls_are_invalid(policy: SourcePolicy, url: str) -> None:
    d = policy.classify(url)
    assert d.verdict == "invalid"
    assert not d.fetchable


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org.evil.example/abs/1",
        "https://evilarxiv.org/abs/1",
        "https://notbis.org/x",
        "https://example.com/paper.pdf",
    ],
)
def test_lookalike_and_unknown_domains_are_unknown(policy: SourcePolicy, url: str) -> None:
    assert policy.classify(url).verdict == "unknown"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.reddit.com/r/algotrading/x",
        "https://youtu.be/abc",
        "https://m.youtube.com/watch",
        "https://x.com/someone/status/1",
        "https://someone.substack.com/p/x",
    ],
)
def test_excluded_venues(policy: SourcePolicy, url: str) -> None:
    assert policy.classify(url).verdict == "excluded"


def test_excluded_and_blocked_win_over_allow_list(policy: SourcePolicy) -> None:
    p = policy.with_tier("blog.medium.com", "C")
    assert p.classify("https://blog.medium.com/x").verdict == "excluded"
    p = policy.with_blocked(["bis.org"])
    assert p.classify("https://www.bis.org/x").verdict == "blocked"
    assert policy.classify("https://www.bis.org/x").verdict == "allowed"  # original untouched


def test_with_tier_moves_a_domain(policy: SourcePolicy) -> None:
    p = policy.with_tier("aqr.com", "B").with_tier("example.org", "C")
    assert p.classify("https://www.aqr.com/x").tier == "B"
    assert p.classify("https://example.org/x").tier == "C"
    with pytest.raises(ValueError):
        policy.with_tier("example.org", "D")


def test_most_specific_rule_wins() -> None:
    p = SourcePolicy.model_validate(
        {
            "tiers": {
                "A": {"description": "a", "domains": [{"domain": "open.example.org"}]},
                "B": {
                    "description": "b",
                    "domains": [{"domain": "example.org", "auto_fetch": False}],
                },
            }
        }
    )
    assert p.classify("https://open.example.org/x").tier == "A"
    assert p.classify("https://www.example.org/x").verdict == "metadata_only"


def test_default_policy_file_is_marked_for_review_and_has_all_tiers() -> None:
    p = load_policy()
    assert "to be reviewed by the user" in p.status
    assert set(p.tiers) == {"A", "B", "C", "D"}
    assert p.tiers["D"].domains == ()
    assert p.fetch.user_agent == "quantlab-research"
    assert p.fetch.interval_for("export.arxiv.org") == 3.0
    assert p.fetch.interval_for("www.bis.org") == 5.0
    assert p.excluded.venue_types


def test_policy_rejects_bad_domains() -> None:
    with pytest.raises(ValueError):
        SourcePolicy.model_validate({"tiers": {}, "blocked": ["not a domain"]})


class _Provider:
    configured = True

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        return [
            SearchHit("https://www.bis.org/publ/work1.htm"),
            SearchHit("https://www.reddit.com/r/x"),
            SearchHit("https://unknown.example/paper"),
        ]


def test_search_results_are_filtered_by_the_allow_list(policy: SourcePolicy) -> None:
    allowed, rest = discover(_Provider(), policy, "momentum")
    assert [d.host for d in allowed] == ["www.bis.org"]
    assert {d.verdict for d in rest} == {"excluded", "unknown"}


def test_null_search_provider_returns_nothing(policy: SourcePolicy) -> None:
    provider = NullSearchProvider()
    assert provider.configured is False
    assert discover(provider, policy, "anything") == ([], [])
