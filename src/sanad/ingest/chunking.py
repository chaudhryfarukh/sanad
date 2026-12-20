"""Sentence-aware chunking with overlap and content-derived ids."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from sanad.ingest.loaders import Page
from sanad.text.analysis import (
    Language,
    detect_language,
    heading,
    split_blocks,
    split_long,
    split_sentences,
)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    ordinal: int
    text: str
    page_start: int
    page_end: int
    section: str | None
    lang: Language

    @property
    def index_text(self) -> str:
        """What retrieval sees: the section path gives a chunk context its
        sentences often leave implicit ("Per diem" above "SAR 450 a day")."""
        return f"{self.section}\n{self.text}" if self.section else self.text


@dataclass(frozen=True, slots=True)
class _Sentence:
    text: str
    page: int
    words: int
    starts_block: bool


def chunk_id(document_id: str, ordinal: int, text: str) -> str:
    """Stable id: the same document chunked the same way always produces the
    same ids, which is what makes re-ingestion a no-op."""
    digest = hashlib.sha256(f"{document_id}\x1f{ordinal}\x1f{text}".encode()).hexdigest()
    return digest[:24]


def chunk_pages(
    document_id: str,
    pages: Sequence[Page],
    *,
    max_words: int = 120,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Pack whole sentences into chunks of at most `max_words` words.

    Consecutive chunks in the same section share up to `overlap_words` words of
    trailing sentences so an answer that straddles a boundary is still
    retrievable from one chunk. Headings always start a new chunk and never
    overlap into the next section. Words are counted on whitespace, which is a
    fair proxy for both Arabic and English.
    """
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    chunks: list[Chunk] = []
    current: list[_Sentence] = []
    count = 0
    headings: list[tuple[int, str]] = []

    def section() -> str | None:
        return " › ".join(text for _, text in headings) or None

    def flush(keep_overlap: bool) -> None:
        nonlocal current, count
        if not current:
            return
        # Blocks (paragraphs, list items) stay on their own lines so a list
        # does not read back as one run-on sentence.
        text = "".join(
            ("\n" if s.starts_block else " ") + s.text if i else s.text
            for i, s in enumerate(current)
        )
        ordinal = len(chunks)
        chunks.append(
            Chunk(
                id=chunk_id(document_id, ordinal, text),
                ordinal=ordinal,
                text=text,
                page_start=current[0].page,
                page_end=current[-1].page,
                section=section(),
                lang=_chunk_language(text),
            )
        )
        tail: list[_Sentence] = []
        if keep_overlap:
            budget = overlap_words
            for sentence in reversed(current[1:]):
                if sentence.words > budget:
                    break
                tail.insert(0, sentence)
                budget -= sentence.words
        current, count = tail, sum(s.words for s in tail)

    for page in pages:
        for block in split_blocks(page.text):
            found = heading(block)
            if found:
                flush(keep_overlap=False)
                level, title = found
                headings = [h for h in headings if h[0] < level] + [(level, title)]
                continue
            starts_block = True
            for raw in split_sentences(block):
                for piece in split_long(raw, max_words):
                    words = len(piece.split())
                    if current and count + words > max_words:
                        flush(keep_overlap=True)
                    current.append(_Sentence(piece, page.number, words, starts_block))
                    count += words
                    starts_block = False
    flush(keep_overlap=False)
    return chunks


def _chunk_language(text: str) -> Language:
    lang = detect_language(text)
    return "en" if lang == "und" else lang
