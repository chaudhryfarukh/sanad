"""The document collection: ingestion, deletion and hybrid search."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from sanad.embeddings import Embedder, Matrix, Vector
from sanad.errors import DocumentNotFound, OriginalMissing
from sanad.index import BM25, VectorIndex, reciprocal_rank_fusion
from sanad.ingest.chunking import Chunk, chunk_pages
from sanad.ingest.loaders import detect_media_type, extract_pages
from sanad.rerank import Query, Reranker
from sanad.store import Document, Store, StoredChunk
from sanad.text.analysis import analyze, answer_language
from sanad.text.glossary import Glossary
from sanad.translate import QueryTranslator

log = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "bm25", "dense"]


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: StoredChunk
    score: float
    """The ranking score: the fusion score, or the re-ranker's if one is set."""
    bm25_rank: int | None
    dense_rank: int | None
    coverage: float
    """Share of the query's content words found in the chunk."""
    similarity: float
    """Cosine similarity between query and chunk embeddings."""

    @property
    def evidence(self) -> float:
        """How strongly this chunk supports answering at all. Either signal
        alone can vouch for a chunk: exact terms, or close embeddings."""
        return max(self.coverage, self.similarity)


@dataclass(frozen=True, slots=True)
class _Parsed:
    chunks: list[Chunk]
    stored: list[StoredChunk]
    terms: list[list[tuple[str, ...]]]
    vectors: Matrix
    page_count: int
    lang: str


@dataclass(frozen=True, slots=True)
class _Variant:
    """One wording of the query, analysed and embedded."""

    groups: list[tuple[str, ...]]
    vector: Vector
    translated: Vector | None
    language: str


@dataclass(frozen=True, slots=True)
class _Ranking:
    fused: list[tuple[str, float]]
    lexical_rank: dict[str, int]
    dense_rank: dict[str, int]
    similarity: Vector
    """Cosine similarity of every chunk, by vector row."""


def _write_atomically(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".upload-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _best_rank(ranks: Iterable[int | None]) -> int | None:
    return min((r for r in ranks if r is not None), default=None)


class Corpus:
    """Owns the SQLite store and the in-memory indexes derived from it.

    All index state is guarded by one lock. Parsing, chunking and embedding
    happen outside it, so a large upload does not block searches; only the
    final commit-and-publish step is serialised. The design assumes a single
    process: run one worker per data directory.
    """

    def __init__(
        self,
        data_dir: Path,
        embedder: Embedder,
        *,
        chunk_words: int = 120,
        overlap_words: int = 30,
        max_pages: int = 500,
        glossary: Glossary | None = None,
        dense_weight: float = 0.5,
        reranker: Reranker | None = None,
        rerank_depth: int = 20,
        translator: QueryTranslator | None = None,
    ) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._glossary = glossary
        self._dense_weight = dense_weight
        self._reranker = reranker
        self._rerank_depth = rerank_depth
        self._translator = translator
        self._chunk_words = chunk_words
        self._overlap_words = overlap_words
        self._max_pages = max_pages
        self._store = Store(data_dir / "sanad.sqlite3")
        self._vectors_path = data_dir / "vectors.npz"
        # Uploaded files, kept so that documents can be extracted again when
        # the parsers or the chunker change; see `reindex`.
        self._originals = data_dir / "originals"
        self._originals.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._chunks: dict[str, StoredChunk] = {}
        self._bm25 = BM25()
        self._vectors = self._load()
        # Chunk languages aligned with the vector rows; rebuilt after changes.
        self._languages: npt.NDArray[np.str_] | None = None

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    def _load(self) -> VectorIndex:
        for chunk in self._store.chunks():
            self._chunks[chunk.id] = chunk
            self._bm25.add(chunk.id, analyze(chunk.index_text))

        # A crash between deleting a document and its file leaves the file.
        documents = {d.id for d in self._store.list_documents()}
        for path in self._originals.iterdir():
            if path.name not in documents:
                path.unlink()

        loaded = VectorIndex.load(self._vectors_path)
        if loaded and loaded[1] == self._embedder.name and loaded[0].dim == self._embedder.dim:
            vectors, dirty = loaded[0], False
        else:
            if loaded:
                log.info("embedder changed to %s; re-embedding all chunks", self._embedder.name)
            vectors, dirty = VectorIndex(self._embedder.dim), True

        # The vector file is written after the SQLite commit, so a crash in
        # between leaves it behind the database; reconcile instead of trusting it.
        known = set(vectors.keys)
        stale = known - self._chunks.keys()
        missing = [c for key, c in self._chunks.items() if key not in known]
        if stale:
            vectors.remove(stale)
        if missing:
            embedded = self._embedder.embed_documents([c.index_text for c in missing])
            vectors.add([c.id for c in missing], embedded)
        if dirty or stale or missing:
            vectors.save(self._vectors_path, self._embedder.name)
            log.info("vector index repaired: %d stale, %d embedded", len(stale), len(missing))
        return vectors

    def close(self) -> None:
        self._store.close()

    def add(self, filename: str, data: bytes) -> tuple[Document, bool]:
        """Ingest a file. Returns the document and whether it was new.

        Documents are content-addressed, so uploading the same bytes again
        (under any filename) returns the existing document untouched.
        """
        document_id = hashlib.sha256(data).hexdigest()[:24]
        existing = self._store.get_document(document_id)
        if existing:
            return existing, False

        started = time.perf_counter()
        media_type = detect_media_type(filename, data)
        parsed = self._parse(document_id, filename, media_type, data)
        _write_atomically(self._originals / document_id, data)
        with self._lock:
            document = self._store.insert_document(
                document_id=document_id,
                filename=filename,
                media_type=media_type,
                size_bytes=len(data),
                page_count=parsed.page_count,
                lang=parsed.lang,
                chunks=parsed.chunks,
            )
            if document is None:
                # A concurrent request ingested the same bytes while we parsed.
                return self._require(document_id), False
            self._publish(parsed)
        log.info(
            "ingested document",
            extra={
                "document_id": document_id,
                "chunks": len(parsed.chunks),
                "pages": document.page_count,
                "ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return document, True

    def reindex(self, document_id: str) -> Document:
        """Extract, chunk and embed a document again from its kept upload,
        with the current parsers, chunk sizes and embedder.

        The new chunks replace the old ones in one database transaction and
        one index update, so a concurrent search sees one version or the
        other, never a mix or neither.
        """
        document = self._require(document_id)
        original = self._originals / document_id
        if not original.exists():
            raise OriginalMissing(
                f"{document.filename} was uploaded before uploads were kept; upload it again"
            )
        started = time.perf_counter()
        data = original.read_bytes()
        parsed = self._parse(document_id, document.filename, document.media_type, data)
        with self._lock:
            old = self._store.replace_chunks(
                document_id, page_count=parsed.page_count, lang=parsed.lang, chunks=parsed.chunks
            )
            self._unpublish(old)
            self._publish(parsed)
        log.info(
            "reindexed document",
            extra={
                "document_id": document_id,
                "chunks_before": len(old),
                "chunks": len(parsed.chunks),
                "ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return self._require(document_id)

    def _parse(self, document_id: str, filename: str, media_type: str, data: bytes) -> _Parsed:
        """Everything ingestion computes before touching shared state."""
        pages = extract_pages(data, media_type, max_pages=self._max_pages)
        chunks = chunk_pages(
            document_id, pages, max_words=self._chunk_words, overlap_words=self._overlap_words
        )
        stored = [
            StoredChunk(
                id=c.id,
                document_id=document_id,
                filename=filename,
                ordinal=c.ordinal,
                text=c.text,
                section=c.section,
                page_start=c.page_start,
                page_end=c.page_end,
                lang=c.lang,
            )
            for c in chunks
        ]
        # A document is mixed if any part is, not only if the whole text is
        # balanced: an Arabic policy with an English annex is mixed.
        languages = {c.lang for c in chunks}
        return _Parsed(
            chunks=chunks,
            stored=stored,
            terms=[analyze(c.index_text) for c in stored],
            vectors=self._embedder.embed_documents([c.index_text for c in stored]),
            page_count=max(p.number for p in pages),
            lang=languages.pop() if len(languages) == 1 else "mixed",
        )

    def _publish(self, parsed: _Parsed) -> None:
        """Add parsed chunks to the in-memory indexes; caller holds the lock."""
        for chunk, groups in zip(parsed.stored, parsed.terms, strict=True):
            self._chunks[chunk.id] = chunk
            self._bm25.add(chunk.id, groups)
        self._vectors.add([c.id for c in parsed.stored], parsed.vectors)
        self._languages = None
        self._vectors.save(self._vectors_path, self._embedder.name)

    def _unpublish(self, chunk_ids: list[str]) -> None:
        """Drop chunks from the in-memory indexes; caller holds the lock."""
        for key in chunk_ids:
            self._chunks.pop(key, None)
            self._bm25.remove(key)
        self._vectors.remove(chunk_ids)
        self._languages = None

    def _require(self, document_id: str) -> Document:
        document = self._store.get_document(document_id)
        if document is None:
            raise DocumentNotFound(f"no document with id {document_id}")
        return document

    def delete(self, document_id: str) -> None:
        with self._lock:
            chunk_ids = self._store.delete_document(document_id)
            (self._originals / document_id).unlink(missing_ok=True)
            self._unpublish(chunk_ids)
            self._vectors.save(self._vectors_path, self._embedder.name)
        log.info("deleted document", extra={"document_id": document_id})

    def documents(self) -> list[Document]:
        return self._store.list_documents()

    def chunks(self) -> list[StoredChunk]:
        """Every indexed chunk, in document and reading order."""
        with self._lock:
            return sorted(self._chunks.values(), key=lambda c: (c.document_id, c.ordinal))

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"documents": self._store.count_documents(), "chunks": len(self._chunks)}

    def search(
        self, query: str, *, k: int = 5, mode: SearchMode = "hybrid", candidates: int = 30
    ) -> list[Hit]:
        variants = [self._prepare(query)]
        if self._translator is not None:
            # Outside the lock: a model call takes far longer than the search.
            translation = self._translator.translate(query)
            if translation and translation != query:
                variants.append(self._prepare(translation))
        with self._lock:
            ranked = [self._rank(v, mode, candidates) for v in variants]
            fused = (
                ranked[0].fused
                if len(ranked) == 1
                else reciprocal_rank_fusion(*([key for key, _ in r.fused] for r in ranked))
            )

            def similarity_of(key: str) -> float:
                row = self._vectors.row(key)
                return 0.0 if row is None else max(float(r.similarity[row]) for r in ranked)

            # With a translated query, a chunk's evidence is the stronger of
            # the two wordings: each is a fair statement of the question.
            depth = max(k, self._rerank_depth) if self._reranker else k
            hits = [
                Hit(
                    chunk=self._chunks[key],
                    score=score,
                    bm25_rank=_best_rank(r.lexical_rank.get(key) for r in ranked),
                    dense_rank=_best_rank(r.dense_rank.get(key) for r in ranked),
                    coverage=max(self._bm25.coverage(key, v.groups) for v in variants),
                    similarity=similarity_of(key),
                )
                for key, score in fused[:depth]
            ]
            if self._reranker is None:
                return hits
            distinct = list(dict.fromkeys(variants[0].groups))
            weights = tuple(self._bm25.weight(group) for group in distinct)
        # Outside the lock: a cross-encoder takes far longer than the search.
        return self._reranker.rerank(Query(query, distinct, weights), hits)[:k]

    def _prepare(self, text: str) -> _Variant:
        """Analyse and embed one wording of the query; needs no lock."""
        if self._glossary is None:
            groups, translations = analyze(text), []
        else:
            expansion = self._glossary.expand(text)
            groups, translations = expansion.groups, expansion.translations
        vector = self._embedder.embed_query(text)
        translated = self._embedder.embed_query(" ".join(translations)) if translations else None
        return _Variant(groups, vector, translated, answer_language(text))

    def _rank(self, variant: _Variant, mode: SearchMode, candidates: int) -> _Ranking:
        similarity = self._similarity(variant.vector, variant.translated, variant.language)
        lexical: list[str] = []
        dense: list[str] = []
        if mode in ("hybrid", "bm25"):
            lexical = [key for key, _ in self._bm25.search(variant.groups, candidates)]
        if mode in ("hybrid", "dense"):
            # A non-positive cosine means no shared features at all.
            top = self._vectors.top(similarity, candidates)
            dense = [key for key, s in top if s > 0]
        return _Ranking(
            fused=reciprocal_rank_fusion(lexical, dense, weights=(1.0, self._dense_weight)),
            lexical_rank={key: rank for rank, key in enumerate(lexical, start=1)},
            dense_rank={key: rank for rank, key in enumerate(dense, start=1)},
            similarity=similarity,
        )

    def _similarity(self, query: Vector, translated: Vector | None, language: str) -> Vector:
        """Cosine similarity per chunk, comparing each chunk with the question
        in the chunk's language: the question itself, or its glossary
        translation. Mixed-language chunks take the better of the two.

        Mixing both languages into one query vector instead lets the
        translation's n-grams pull same-language questions towards chunks in
        the other language.
        """
        scores = self._vectors.scores(query)
        if translated is None:
            return scores
        other = self._vectors.scores(translated)
        if self._languages is None:
            self._languages = np.array([self._chunks[k].lang for k in self._vectors.keys])
        same = self._languages == language
        mixed = self._languages == "mixed"
        chosen: Vector = np.where(same, scores, np.where(mixed, np.maximum(scores, other), other))
        return chosen
