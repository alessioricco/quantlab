# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Source policy: which venues may be ingested, at which tier (docs/07-knowledge.md).

The policy is a YAML file the user can edit. ``SourcePolicy.classify`` is the single
place a URL is judged; fetchers call it before every request, including after each
redirect. The parser is deliberately strict: anything unusual about a URL (credentials in
the authority, a non-default port, a non-ASCII or punycode host, an IP literal, a scheme
other than https) is refused instead of being interpreted.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from quantlab.knowledge.errors import PolicyRefusal

Tier = Literal["A", "B", "C", "D"]
Verdict = Literal["allowed", "metadata_only", "excluded", "blocked", "unknown", "invalid"]
TIER_ORDER: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3}

_HOST_RE = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")
_BAD_CHARS = re.compile(r"[\s\\\x00-\x1f\x7f]")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _clean_domain(value: str) -> str:
    d = value.strip().lower().rstrip(".")
    if not _HOST_RE.match(d):
        raise ValueError(f"'{value}' is not a plain host name")
    return d


class DomainRule(_Model):
    domain: str
    auto_fetch: bool = True
    access: Literal["full_text", "abstract_only"] = "abstract_only"
    api: Literal["arxiv"] | None = None
    note: str = ""

    @field_validator("domain")
    @classmethod
    def _domain(cls, v: str) -> str:
        return _clean_domain(v)


class TierPolicy(_Model):
    description: str
    treated_as: str = ""
    commercial_interest: bool = False
    domains: tuple[DomainRule, ...] = ()


class ExcludedPolicy(_Model):
    treated_as: str = ""
    venue_types: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()

    @field_validator("domains")
    @classmethod
    def _domains(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_clean_domain(d) for d in v)


class FetchPolicy(_Model):
    user_agent: str = "quantlab-research"
    max_bytes: int = Field(default=20_000_000, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_redirects: int = Field(default=5, ge=0, le=10)
    min_interval_seconds: float = Field(default=5.0, ge=0)
    per_domain_min_interval_seconds: dict[str, float] = Field(default_factory=dict)

    def interval_for(self, host: str) -> float:
        matches = [
            (len(domain), seconds)
            for domain, seconds in self.per_domain_min_interval_seconds.items()
            if _matches(host, domain)
        ]
        return max(matches)[1] if matches else self.min_interval_seconds


@dataclass(frozen=True)
class Decision:
    """The policy's judgement of one URL. ``host`` is None when the URL is malformed."""

    verdict: Verdict
    url: str
    host: str | None
    reason: str
    tier: Tier | None = None
    rule: DomainRule | None = None

    @property
    def fetchable(self) -> bool:
        return self.verdict == "allowed"


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def parse_host(url: str) -> tuple[str | None, str]:
    """Return ``(host, "")`` for an acceptable URL or ``(None, reason)``."""
    if not isinstance(url, str) or not url or len(url) > 2000:
        return None, "empty or over-long URL"
    if _BAD_CHARS.search(url):
        return None, "URL contains whitespace, a backslash or control characters"
    if not url.isascii():
        return None, "URL contains non-ASCII characters (possible look-alike host)"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None, "URL does not parse"
    if parts.scheme.lower() != "https":
        return None, "only https URLs are accepted"
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        return None, "URL carries credentials in its authority (user@host)"
    if port not in (None, 443):
        return None, "non-default port"
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return None, "URL has no host"
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        return None, "IP-literal hosts are not accepted"
    if any(label.startswith("xn--") for label in host.split(".")):
        return None, "punycode (internationalised) host names are not accepted"
    if not _HOST_RE.match(host):
        return None, "host is not a plain DNS name"
    return host, ""


class SourcePolicy(_Model):
    version: int = 1
    status: str = ""
    fetch: FetchPolicy = Field(default_factory=FetchPolicy)
    tiers: dict[Tier, TierPolicy]
    excluded: ExcludedPolicy = Field(default_factory=ExcludedPolicy)
    blocked: tuple[str, ...] = ()

    @field_validator("blocked")
    @classmethod
    def _blocked(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_clean_domain(d) for d in v)

    # -- classification ---------------------------------------------------------------

    def classify_host(self, host: str) -> tuple[Verdict, Tier | None, DomainRule | None, str]:
        for d in self.blocked:
            if _matches(host, d):
                return "blocked", None, None, f"venue '{d}' was blocked by the user"
        for d in self.excluded.domains:
            if _matches(host, d):
                return "excluded", None, None, f"'{d}' is an excluded venue type"
        best: tuple[int, Tier, DomainRule] | None = None
        for tier in ("A", "B", "C"):
            tp = self.tiers.get(tier)
            if tp is None:
                continue
            for rule in tp.domains:
                # the most specific (longest) matching rule wins
                if _matches(host, rule.domain) and (best is None or len(rule.domain) > best[0]):
                    best = (len(rule.domain), tier, rule)
        if best is None:
            return "unknown", None, None, f"'{host}' is not on the allow-list"
        _, tier, rule = best
        if not rule.auto_fetch:
            why = f"'{rule.domain}' is tier {tier} but is not fetched automatically"
            return "metadata_only", tier, rule, why + (f" ({rule.note})" if rule.note else "")
        return "allowed", tier, rule, f"'{rule.domain}' is tier {tier}"

    def classify(self, url: str) -> Decision:
        host, problem = parse_host(url)
        if host is None:
            return Decision("invalid", url, None, problem)
        verdict, tier, rule, reason = self.classify_host(host)
        return Decision(verdict, url, host, reason, tier, rule)

    def require_fetchable(self, url: str) -> Decision:
        """Classify and raise ``PolicyRefusal`` unless the URL may be fetched automatically."""
        decision = self.classify(url)
        if not decision.fetchable:
            raise PolicyRefusal(f"refused before any request: {decision.reason}")
        return decision

    def filter_urls(self, urls: Iterable[str]) -> tuple[list[Decision], list[Decision]]:
        """Split candidate URLs (for example search results) into fetchable and the rest."""
        allowed: list[Decision] = []
        rest: list[Decision] = []
        for u in urls:
            d = self.classify(u)
            (allowed if d.fetchable else rest).append(d)
        return allowed, rest

    # -- user changes (returned as a new policy; the store logs them) --------------------

    def with_blocked(self, domains: Iterable[str]) -> SourcePolicy:
        merged = tuple(dict.fromkeys([*self.blocked, *(_clean_domain(d) for d in domains)]))
        return self.model_copy(update={"blocked": merged})

    def with_tier(self, domain: str, tier: Tier) -> SourcePolicy:
        """Move (or add) a domain to tier A, B or C, keeping its other settings."""
        if tier == "D":
            raise ValueError("tier D is for user-supplied files, not for domains")
        domain = _clean_domain(domain)
        existing: DomainRule | None = None
        tiers: dict[Tier, TierPolicy] = {}
        for t, tp in self.tiers.items():
            kept = tuple(r for r in tp.domains if r.domain != domain)
            if len(kept) != len(tp.domains):
                existing = next(r for r in tp.domains if r.domain == domain)
            tiers[t] = tp.model_copy(update={"domains": kept})
        rule = existing or DomainRule(domain=domain)
        target = tiers.get(tier) or TierPolicy(description=f"tier {tier}")
        tiers[tier] = target.model_copy(update={"domains": (*target.domains, rule)})
        return self.model_copy(update={"tiers": tiers})

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tiers": {
                t: {
                    "description": tp.description,
                    "treated_as": tp.treated_as,
                    "domains": [
                        {"domain": r.domain, "auto_fetch": r.auto_fetch, "access": r.access}
                        for r in tp.domains
                    ],
                }
                for t, tp in sorted(self.tiers.items())
            },
            "excluded_venue_types": list(self.excluded.venue_types),
            "excluded_domains": list(self.excluded.domains),
            "blocked": list(self.blocked),
            "user_agent": self.fetch.user_agent,
        }


def load_policy(path: Path | None = None) -> SourcePolicy:
    """Load a policy file; with no path, the packaged default (to be reviewed by the user)."""
    if path is None:
        text = resources.files("quantlab.knowledge").joinpath("source_policy.yaml").read_text()
    else:
        text = Path(path).read_text()
    return SourcePolicy.model_validate(yaml.safe_load(text))
