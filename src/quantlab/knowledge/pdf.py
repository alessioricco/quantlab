# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""PDF text extraction for the knowledge library, behind the ``PdfTextExtractor`` port.

``pypdf`` is an optional dependency (extra ``pdf``; docs/adr/0006-knowledge-sources.md).
It is imported only when a PDF is actually read, so this package imports without it;
:func:`default_pdf_extractor` returns the stub that says so when it is absent.

What is and is not done with a PDF:

* **Only the text layer is read.** Each page's content stream is parsed for text-showing
  operators. Nothing embedded is executed, opened or followed: JavaScript and other
  actions (``/OpenAction``, ``/AA``, ``/JS``) are never looked at, attachments and
  embedded files are never opened, link annotations and URIs are never read or
  requested, forms are not evaluated, images are not decoded, and no network request is
  made. ``pypdf`` is a parser, not a viewer; this module calls nothing but page text
  extraction and the document-information dictionary.
* **Encrypted PDFs are refused**, including those with an empty user password: no
  password is tried and no restriction is worked around.
* **A PDF with no text layer** (scanned pages) is reported as such. OCR is not
  available; the caller gets a :class:`TextExtractionError`, not an empty text that
  would become an empty card.
* **Limits.** At most ``max_pages`` pages and ``max_chars`` characters are read, within
  a wall-clock budget of ``max_seconds`` per document, and files over ``max_bytes`` are
  refused. The budget is checked between pages and at every content-stream operator, so
  a single pathological page cannot run on; opening the file (parsing its
  cross-reference table) is the one step that cannot be interrupted, and is bounded by
  ``max_bytes`` and by pypdf's own limits. When a limit cuts the text short the result
  says so in its metadata (``pdf_truncated``).
* **Pages survive.** Page texts are joined with form feeds, which is what
  ``segment_sections`` reads as page breaks, so section page numbers are those of the
  PDF. A page without text keeps its (empty) slot.

The text returned is untrusted like any other document text: it and the metadata go
through the injection screen in the ingest pipeline before any model sees them. Title
and author from the PDF's information dictionary are returned as ``pdf_title`` and
``pdf_author`` (they are often wrong, e.g. a word processor's file name, so they are not
offered as the bibliographic title), and are screened with the rest.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from typing import Any

from quantlab.knowledge.errors import TextExtractionError
from quantlab.knowledge.text import ExtractedText, MissingPdfTextExtractor, PdfTextExtractor

log = logging.getLogger("quantlab.knowledge.pdf")

PAGE_BREAK = "\f"
NO_TEXT_LAYER = "the PDF has no text layer (scanned pages or images only); OCR is not available"
_HEADER_WINDOW = 1024
_INFO_CHARS = 300


class _OutOfTime(Exception):
    """Raised from inside page parsing when the wall-clock budget is spent."""


def pypdf_available() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class PypdfTextExtractor:
    """Text layer of a PDF, page by page, with hard limits. See the module docstring
    for what is never done with the file."""

    max_pages: int = 200
    max_chars: int = 2_000_000
    max_seconds: float = 30.0
    max_bytes: int = 64 * 1024 * 1024
    min_text_chars: int = 40  # fewer non-space characters than this is "no text layer"

    def __post_init__(self) -> None:
        if self.max_pages < 1 or self.max_chars < 1 or self.max_bytes < 1:
            raise ValueError("max_pages, max_chars and max_bytes must be positive")
        if self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if self.min_text_chars < 1:
            raise ValueError("min_text_chars must be at least 1")

    def extract(self, data: bytes) -> ExtractedText:
        """Text of the first ``max_pages`` pages joined by form feeds, and metadata:
        ``pages`` (in the file), ``pages_read``, ``pdf_truncated`` (why the text stops
        early, if it does), ``pdf_title`` / ``pdf_author`` when present.

        Raises :class:`TextExtractionError` when pypdf is missing, the bytes are not a
        readable PDF, the PDF is encrypted, a limit is hit before any text was read, or
        there is no text layer.
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            raise TextExtractionError(
                "PDF text extraction needs an optional dependency (pypdf); not installed"
            ) from None
        if len(data) > self.max_bytes:
            raise TextExtractionError(
                f"the PDF is {len(data)} bytes, over the {self.max_bytes}-byte limit; not read"
            )
        if b"%PDF-" not in data[:_HEADER_WINDOW]:
            raise TextExtractionError("the document is not a PDF (no %PDF header)")

        deadline = time.monotonic() + self.max_seconds

        def check_time(*_: Any) -> None:
            if time.monotonic() > deadline:
                raise _OutOfTime

        pages: list[str] = []
        truncated: str | None = None
        n_pages = 0
        info: dict[str, object] = {}
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                raise TextExtractionError(
                    "the PDF is encrypted; encrypted PDFs are not read (no password is tried)"
                )
            n_pages = len(reader.pages)
            if n_pages > self.max_pages:
                truncated = f"only the first {self.max_pages} of {n_pages} pages were read"
            used = 0
            for index in range(min(n_pages, self.max_pages)):
                check_time()
                raw = reader.pages[index].extract_text(visitor_operand_before=check_time)
                text = _clean_page(raw)
                if used + len(text) > self.max_chars:
                    pages.append(text[: self.max_chars - used])
                    truncated = (
                        f"text was cut at {self.max_chars} characters, on page {index + 1} "
                        f"of {n_pages}"
                    )
                    break
                used += len(text)
                pages.append(text)
            info = _document_info(reader)
        except TextExtractionError:
            raise
        except _OutOfTime:
            if not any(p.strip() for p in pages):
                raise TextExtractionError(
                    f"reading the PDF took longer than the {self.max_seconds:g} s budget; "
                    "no text was extracted"
                ) from None
            truncated = (
                f"the {self.max_seconds:g} s time budget ran out after {len(pages)} of "
                f"{n_pages} pages"
            )
        except Exception as exc:
            # pypdf raises many exception types on malformed files; none is worth more
            # to the caller than "could not be read".
            log.info("pypdf failed: %s", type(exc).__name__)
            raise TextExtractionError(f"the PDF could not be read ({type(exc).__name__})") from None

        n_text = sum(len("".join(p.split())) for p in pages)
        if n_text < self.min_text_chars:
            raise TextExtractionError(
                f"{NO_TEXT_LAYER} ({n_text} characters found on {len(pages)} pages)"
            )
        metadata: dict[str, object] = {"pages": n_pages, "pages_read": len(pages), **info}
        if truncated:
            metadata["pdf_truncated"] = truncated
        return ExtractedText(PAGE_BREAK.join(pages), metadata)


def _clean_page(text: str) -> str:
    """Page text without the characters that would forge a page break or end a string."""
    return text.replace(PAGE_BREAK, "\n").replace("\x00", "").strip()


def _document_info(reader: Any) -> dict[str, object]:
    """Title and author from the information dictionary, as untrusted strings."""
    out: dict[str, object] = {}
    try:
        meta = reader.metadata
        if meta is None:
            return out
        for key, attr in (("pdf_title", "title"), ("pdf_author", "author")):
            value = getattr(meta, attr, None)
            if isinstance(value, str) and value.strip():
                out[key] = " ".join(value.replace("\x00", "").split())[:_INFO_CHARS]
    except Exception:
        return {}
    return out


def default_pdf_extractor() -> PdfTextExtractor:
    """The pypdf extractor when pypdf can be imported, else the stub that says the
    optional dependency is missing."""
    return PypdfTextExtractor() if pypdf_available() else MissingPdfTextExtractor()
