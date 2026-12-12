# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Text extraction from stored documents, and section segmentation.

Plain text and HTML are handled with the standard library. PDF text extraction is behind
the ``PdfTextExtractor`` port: ``quantlab.knowledge.pdf`` implements it with pypdf when
the optional ``pdf`` extra is installed; without it a stub raises a clear error.
Nothing here executes document content: HTML is tokenised, never rendered or scripted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Protocol

from quantlab.knowledge.errors import TextExtractionError

TEXT_TYPES = ("text/plain", "text/markdown")
HTML_TYPES = ("text/html", "application/xhtml+xml")
PDF_TYPES = ("application/pdf",)
SUPPORTED_TYPES = (*TEXT_TYPES, *HTML_TYPES, *PDF_TYPES)

_SKIP = {"script", "style", "noscript", "template", "svg", "iframe", "object", "embed"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}
_META = {
    "citation_title": "title",
    "dc.title": "title",
    "citation_author": "authors",
    "dc.creator": "authors",
    "citation_doi": "doi",
    "dc.identifier": "doi",
    "citation_publication_date": "date",
    "citation_date": "date",
    "dc.date": "date",
    "citation_journal_title": "venue",
}


@dataclass
class ExtractedText:
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


class PdfTextExtractor(Protocol):
    def extract(self, data: bytes) -> ExtractedText: ...


class MissingPdfTextExtractor:
    """Default PDF port: says plainly that the optional dependency is absent."""

    def extract(self, data: bytes) -> ExtractedText:
        raise TextExtractionError(
            "PDF text extraction needs an optional dependency (pypdf); not installed"
        )


class _Html(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.meta: dict[str, object] = {}
        self._skip = 0
        self._in_title = False
        self._title: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta":
            a = {k.lower(): (v or "") for k, v in attrs}
            key = _META.get(a.get("name", "").lower())
            content = a.get("content", "").strip()
            if key and content:
                if key == "authors":
                    authors = self.meta.setdefault("authors", [])
                    assert isinstance(authors, list)
                    authors.append(content)
                else:
                    self.meta.setdefault(key, content)
        if tag in _BLOCK:
            self.parts.append("\n")
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title.append(data)
        elif not self._skip:
            self.parts.append(data)

    def result(self) -> ExtractedText:
        text = "".join(self.parts)
        text = re.sub(r"[ \t\r]+", " ", text)
        text = re.sub(r" ?\n ?", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        title = " ".join("".join(self._title).split())
        if title:
            self.meta.setdefault("html_title", title)
        return ExtractedText(text, self.meta)


def decode(data: bytes, charset: str | None = None) -> str:
    for enc in (charset, "utf-8"):
        if not enc:
            continue
        try:
            return data.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("latin-1")


def extract_text(
    data: bytes,
    content_type: str,
    *,
    charset: str | None = None,
    pdf: PdfTextExtractor | None = None,
) -> ExtractedText:
    """Text and embedded bibliographic metadata of a stored document."""
    ctype = content_type.split(";")[0].strip().lower()
    if ctype in TEXT_TYPES:
        return ExtractedText(decode(data, charset))
    if ctype in HTML_TYPES:
        parser = _Html()
        parser.feed(decode(data, charset))
        parser.close()
        return parser.result()
    if ctype in PDF_TYPES:
        return (pdf or MissingPdfTextExtractor()).extract(data)
    raise TextExtractionError(f"unsupported content type '{ctype}'")


@dataclass(frozen=True)
class Section:
    heading: str
    body: str
    page: int


_HEADING = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,4}\.)\s+[A-Z][^\n]{0,80}"
    r"|(?:abstract|introduction|data|methodology|methods?|results|discussion|conclusions?"
    r"|references|appendix[^\n]{0,40}|related work|robustness[^\n]{0,40}))\s*$",
    re.I,
)


def segment_sections(text: str) -> list[Section]:
    """Split text into sections by heading lines; form feeds mark page breaks."""
    sections: list[Section] = []
    heading, buf, start_page = "front matter", [], 1
    for page_no, page in enumerate(text.split("\f"), start=1):
        for line in page.splitlines():
            stripped = line.strip()
            is_heading = bool(_HEADING.match(stripped)) and len(stripped.split()) <= 12
            if is_heading:
                if any(s.strip() for s in buf):
                    sections.append(Section(heading, "\n".join(buf).strip(), start_page))
                heading, buf, start_page = stripped, [], page_no
            else:
                buf.append(line)
    if any(s.strip() for s in buf):
        sections.append(Section(heading, "\n".join(buf).strip(), start_page))
    return sections
