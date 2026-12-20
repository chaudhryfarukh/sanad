"""SQLite persistence for documents and chunks.

SQLite is the source of truth. The in-memory indexes and the vector file are
derived from it and rebuilt or repaired from it at startup.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sanad.errors import DocumentNotFound
from sanad.ingest.chunking import Chunk

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    media_type  TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    page_count  INTEGER NOT NULL,
    lang        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE chunks (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    section     TEXT,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    lang        TEXT NOT NULL,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX chunks_by_document ON chunks(document_id);
"""


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    filename: str
    media_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    lang: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class StoredChunk:
    id: str
    document_id: str
    filename: str
    ordinal: int
    text: str
    section: str | None
    page_start: int
    page_end: int
    lang: str

    @property
    def index_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text


class Store:
    """Thread-safe access to one SQLite connection.

    The sqlite3 module leaves serialisation to the caller when a connection is
    shared across threads, so every call holds a lock. Statements here take
    microseconds to milliseconds; contention is not a concern at this scale.
    """

    def __init__(self, path: Path) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._migrate()

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"database schema v{version} is newer than this build supports")
        # executescript() would commit on its own, so the statements run one by
        # one to keep schema creation and the version bump in one transaction.
        with self._transaction():
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    self._db.execute(statement)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _query(self, sql: str, params: Sequence[object] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    _DOCUMENT_QUERY = """
        SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
        FROM documents d
    """

    def get_document(self, document_id: str) -> Document | None:
        rows = self._query(f"{self._DOCUMENT_QUERY} WHERE d.id = ?", (document_id,))
        return _document(rows[0]) if rows else None

    def list_documents(self) -> list[Document]:
        rows = self._query(f"{self._DOCUMENT_QUERY} ORDER BY d.created_at DESC, d.id")
        return [_document(row) for row in rows]

    def count_documents(self) -> int:
        return int(self._query("SELECT COUNT(*) FROM documents")[0][0])

    def insert_document(
        self,
        *,
        document_id: str,
        filename: str,
        media_type: str,
        size_bytes: int,
        page_count: int,
        lang: str,
        chunks: Sequence[Chunk],
    ) -> Document | None:
        """Insert a document and its chunks atomically. Returns None, writing
        nothing, if a document with this id already exists."""
        now = datetime.now(UTC)
        created_at = now.replace(microsecond=now.microsecond // 1000 * 1000)
        with self._transaction() as db:
            cursor = db.execute(
                "INSERT INTO documents (id, filename, media_type, size_bytes, page_count, lang,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
                (
                    document_id,
                    filename,
                    media_type,
                    size_bytes,
                    page_count,
                    lang,
                    created_at.isoformat(timespec="milliseconds"),
                ),
            )
            if cursor.rowcount == 0:
                return None
            self._insert_chunks(db, document_id, chunks)
        return Document(
            id=document_id,
            filename=filename,
            media_type=media_type,
            size_bytes=size_bytes,
            page_count=page_count,
            chunk_count=len(chunks),
            lang=lang,
            created_at=created_at,
        )

    def replace_chunks(
        self, document_id: str, *, page_count: int, lang: str, chunks: Sequence[Chunk]
    ) -> list[str]:
        """Swap a document's chunks for a new set in one transaction, so a
        reader sees either the old chunks or the new ones. Returns the ids of
        the old chunks."""
        with self._transaction() as db:
            old = [
                row[0]
                for row in db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
            ]
            updated = db.execute(
                "UPDATE documents SET page_count = ?, lang = ? WHERE id = ?",
                (page_count, lang, document_id),
            )
            if updated.rowcount == 0:
                raise DocumentNotFound(f"no document with id {document_id}")
            db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            self._insert_chunks(db, document_id, chunks)
        return old

    def delete_document(self, document_id: str) -> list[str]:
        """Delete a document and return the ids of the chunks that went with it."""
        with self._transaction() as db:
            chunk_ids = [
                row[0]
                for row in db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
            ]
            if db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount == 0:
                raise DocumentNotFound(f"no document with id {document_id}")
        return chunk_ids

    @staticmethod
    def _insert_chunks(db: sqlite3.Connection, document_id: str, chunks: Sequence[Chunk]) -> None:
        db.executemany(
            "INSERT INTO chunks (id, document_id, ordinal, text, section, page_start,"
            " page_end, lang) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.id,
                    document_id,
                    c.ordinal,
                    c.text,
                    c.section,
                    c.page_start,
                    c.page_end,
                    c.lang,
                )
                for c in chunks
            ],
        )

    def chunks(self) -> Iterator[StoredChunk]:
        rows = self._query(
            "SELECT c.*, d.filename FROM chunks c JOIN documents d ON d.id = c.document_id"
            " ORDER BY c.document_id, c.ordinal"
        )
        for row in rows:
            yield StoredChunk(
                id=row["id"],
                document_id=row["document_id"],
                filename=row["filename"],
                ordinal=row["ordinal"],
                text=row["text"],
                section=row["section"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                lang=row["lang"],
            )


def _document(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"],
        filename=row["filename"],
        media_type=row["media_type"],
        size_bytes=row["size_bytes"],
        page_count=row["page_count"],
        chunk_count=row["chunk_count"],
        lang=row["lang"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )
