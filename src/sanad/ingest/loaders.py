"""Format detection and text extraction for PDF, DOCX, TXT and Markdown.

Every loader returns 1-based pages so citations can point at a page. Formats
without real pages (Markdown) are a single page; plain text honours form feeds,
which is how pdftotext and many legacy exports mark page breaks.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

import docx
import pypdf
import pypdf.errors
from docx.table import Table

from sanad.errors import DocumentTooLarge, EmptyDocument, UnsupportedDocument
from sanad.ingest import bidi

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


@dataclass(frozen=True, slots=True)
class Page:
    number: int
    text: str


def detect_media_type(filename: str, data: bytes) -> str:
    """Media type for an upload, verified against the file's magic bytes.

    Client-declared content types are unreliable (browsers send
    application/octet-stream for .md), so the extension decides the claim and
    the bytes must back it up.
    """
    suffix = PurePath(filename).suffix.lower()
    media_type = MEDIA_TYPES.get(suffix)
    if media_type is None:
        allowed = ", ".join(sorted(MEDIA_TYPES))
        raise UnsupportedDocument(f"unsupported file type {suffix or '(none)'}; use {allowed}")
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise UnsupportedDocument("file has a .pdf extension but is not a PDF")
    if suffix == ".docx" and not _is_docx(data):
        raise UnsupportedDocument("file has a .docx extension but is not a Word document")
    if suffix in (".txt", ".md"):
        _decode_text(data)
    return media_type


def _is_docx(data: bytes) -> bool:
    if not data.startswith(b"PK\x03\x04"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "word/document.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def _decode_text(data: bytes) -> str:
    if b"\x00" in data:
        raise UnsupportedDocument("text file contains binary data")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnsupportedDocument("text files must be UTF-8 encoded") from exc


def extract_pages(data: bytes, media_type: str, *, max_pages: int) -> list[Page]:
    """Extract non-empty pages, NFKC-normalised so Arabic presentation forms
    emitted by PDF producers become ordinary letters."""
    if media_type == MEDIA_TYPES[".pdf"]:
        pages = _pdf_pages(data, max_pages)
    elif media_type == MEDIA_TYPES[".docx"]:
        pages = _docx_pages(data)
    elif media_type == MEDIA_TYPES[".md"]:
        pages = [Page(1, _clean_markdown(_decode_text(data)))]
    else:
        pages = [Page(i, t) for i, t in enumerate(_decode_text(data).split("\f"), start=1)]
    if len(pages) > max_pages:
        raise DocumentTooLarge(f"document has {len(pages)} pages; the limit is {max_pages}")
    cleaned = [Page(p.number, unicodedata.normalize("NFKC", p.text).strip()) for p in pages]
    cleaned = [p for p in cleaned if p.text]
    if not cleaned:
        raise EmptyDocument("no extractable text; scanned documents need OCR first")
    return cleaned


def _pdf_pages(data: bytes, max_pages: int) -> list[Page]:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocument("PDF is password protected")
        if len(reader.pages) > max_pages:
            raise DocumentTooLarge(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}")
        return [
            Page(i, bidi.repair(page.extract_text() or ""))
            for i, page in enumerate(reader.pages, 1)
        ]
    except pypdf.errors.PdfReadError as exc:
        raise UnsupportedDocument(f"could not read PDF: {exc}") from exc


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_pages(data: bytes) -> list[Page]:
    """Paragraphs and tables in body order, with headings rendered as Markdown
    headings so the chunker treats every format alike.

    Word files carry no fixed pagination. When Word saved the file it left
    `lastRenderedPageBreak` markers, and we follow those so page numbers match
    what the author last saw. Otherwise only explicit page breaks count, and
    files produced by other tools usually come out as a single page.
    """
    document = docx.Document(io.BytesIO(data))
    body = document.element.body
    rendered = next(body.iter(f"{_W}lastRenderedPageBreak"), None) is not None
    is_break = _is_rendered_break if rendered else _is_explicit_break

    pages: dict[int, list[str]] = {}
    page = 1
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:  # merged cells repeat, hence the de-duplication
                    pages.setdefault(page, []).append(" | ".join(dict.fromkeys(cells)))
            continue
        text, before, after = _paragraph_text(item._p, is_break)
        page += before
        if text.strip():
            level = _heading_level(item.style.name if item.style is not None else "")
            line = f"{'#' * level} {text.strip()}" if level else text.strip()
            pages.setdefault(page, []).append(line)
        page += after
    return [Page(n, "\n\n".join(lines)) for n, lines in sorted(pages.items())]


def _is_rendered_break(el: Any) -> bool:
    return bool(el.tag == f"{_W}lastRenderedPageBreak")


def _is_explicit_break(el: Any) -> bool:
    return bool(el.tag == f"{_W}br" and el.get(f"{_W}type") == "page")


def _paragraph_text(p: Any, is_break: Callable[[Any], bool]) -> tuple[str, int, int]:
    """Text of a paragraph plus the page breaks before and after its text."""
    parts: list[str] = []
    before = after = 0
    for el in p.iter(f"{_W}t", f"{_W}tab", f"{_W}br", f"{_W}lastRenderedPageBreak"):
        if is_break(el):
            if "".join(parts).strip():
                after += 1
            else:
                before += 1
        elif el.tag == f"{_W}t":
            parts.append(el.text or "")
        elif el.tag == f"{_W}tab":
            parts.append(" ")
        elif el.tag == f"{_W}br" and el.get(f"{_W}type") in (None, "textWrapping"):
            parts.append("\n")
    return "".join(parts), before, after


def _heading_level(style_name: str) -> int:
    if style_name == "Title":
        return 1
    match = re.fullmatch(r"Heading (\d)", style_name)
    return int(match.group(1)) if match else 0


_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_EMPHASIS = re.compile(r"(\*\*|__|`)")
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def _clean_markdown(text: str) -> str:
    text = _FRONT_MATTER.sub("", text)
    text = _MD_IMAGE.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    return _MD_EMPHASIS.sub("", text)
