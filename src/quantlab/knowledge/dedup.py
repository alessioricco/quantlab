# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""De-duplication keys: DOI, normalised title similarity, content hash (docs/07)."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

TITLE_THRESHOLD = 0.92
_DOI = re.compile(r"(10\.\d{4,9}/\S+)", re.I)
_ARXIV = re.compile(r"arxiv(?:\.org/abs/|:)\s*([a-z\-\.]*/?\d[\d\.]+\d)", re.I)


def normalise_doi(value: str | None) -> str | None:
    """Lower-case bare DOI from a DOI, a ``doi:`` string or a resolver URL; else ``None``."""
    if not value:
        return None
    m = _DOI.search(value.strip())
    return m.group(1).rstrip(".,;)").lower() if m else None


def arxiv_key(value: str | None) -> str | None:
    """Version-less arXiv identifier found in a URL or ``arxiv:<id>`` string."""
    if not value:
        return None
    m = _ARXIV.search(value)
    return re.sub(r"v\d+$", "", m.group(1)).lower() if m else None


def normalise_title(title: str) -> str:
    """Accent-free, lower-case, alphanumeric words separated by single spaces."""
    t = unicodedata.normalize("NFKD", title)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join(re.findall(r"[a-z0-9]+", t))


def title_similarity(a: str, b: str) -> float:
    na, nb = normalise_title(a), normalise_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb, autojunk=False).ratio()


def name_tokens(authors: tuple[str, ...] | list[str]) -> set[str]:
    """Name words (three letters or more) across an author list, accent-free."""
    return {w for a in authors for w in normalise_title(a).split() if len(w) >= 3}


def authors_compatible(a: tuple[str, ...] | list[str], b: tuple[str, ...] | list[str]) -> bool:
    """False only when both author lists are known and share no name word."""
    sa, sb = name_tokens(a), name_tokens(b)
    return not sa or not sb or bool(sa & sb)
