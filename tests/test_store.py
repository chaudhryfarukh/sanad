import sqlite3
from pathlib import Path

import pytest

from sanad.errors import DocumentNotFound
from sanad.ingest.chunking import Chunk
from sanad.store import Store


def chunk(document_id: str, ordinal: int, text: str, chunk_id: str | None = None) -> Chunk:
    return Chunk(
        id=chunk_id or f"{document_id}-{ordinal}",
        ordinal=ordinal,
        text=text,
        section=None,
        page_start=1,
        page_end=1,
        lang="en",
    )


@pytest.fixture
def store(tmp_path: Path) -> Store:
    store = Store(tmp_path / "sanad.sqlite3")
    store.insert_document(
        document_id="d1",
        filename="policy.md",
        media_type="text/markdown",
        size_bytes=10,
        page_count=1,
        lang="en",
        chunks=[chunk("d1", 0, "old one"), chunk("d1", 1, "old two")],
    )
    return store


class TestReplaceChunks:
    def test_swaps_chunks_and_returns_the_old_ids(self, store: Store) -> None:
        old = store.replace_chunks(
            "d1", page_count=2, lang="ar", chunks=[chunk("d1", 0, "new", "n0")]
        )
        assert old == ["d1-0", "d1-1"]
        assert [c.text for c in store.chunks()] == ["new"]
        document = store.get_document("d1")
        assert document is not None
        assert (document.page_count, document.lang, document.chunk_count) == (2, "ar", 1)

    def test_a_failed_replacement_keeps_the_old_chunks(self, store: Store) -> None:
        duplicate = [chunk("d1", 0, "a", "same"), chunk("d1", 1, "b", "same")]
        with pytest.raises(sqlite3.IntegrityError):
            store.replace_chunks("d1", page_count=1, lang="en", chunks=duplicate)
        assert [c.text for c in store.chunks()] == ["old one", "old two"]

    def test_unknown_document(self, store: Store) -> None:
        with pytest.raises(DocumentNotFound):
            store.replace_chunks("nope", page_count=1, lang="en", chunks=[])
