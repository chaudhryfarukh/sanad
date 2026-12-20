import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from sanad.corpus import Corpus
from sanad.embeddings import HashingEmbedder
from sanad.errors import DocumentNotFound, OriginalMissing, UnsupportedDocument
from sanad.index import VectorIndex
from tests.factories import make_pdf

TRAVEL = b"""# Travel policy

## Flights

Economy class is the default for all flights. Business class is allowed on flights
longer than six hours for grade 10 and above.

## Per diem

The daily allowance is SAR 450 in Riyadh and AED 500 in Dubai.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Iterator[Corpus]:
    c = Corpus(tmp_path / "data", HashingEmbedder(dim=256))
    yield c
    c.close()


class TestIngest:
    def test_add_and_search_in_both_languages(self, corpus: Corpus, leave_policy_md: bytes) -> None:
        corpus.add("leave.md", leave_policy_md)
        corpus.add("travel.md", TRAVEL)
        ar = corpus.search("كم مدة الإجازة السنوية؟", k=1)[0]
        en = corpus.search("daily allowance in Dubai", k=1)[0]
        assert ar.chunk.filename == "leave.md"
        assert "٢١ يوماً" in ar.chunk.text
        assert en.chunk.section == "Travel policy › Per diem"
        # The English section of the mixed-language leave policy is findable too.
        mixed = corpus.search("work remotely two days", k=1)[0]
        assert mixed.chunk.filename == "leave.md"
        assert mixed.chunk.lang == "en"

    def test_reupload_is_idempotent(self, corpus: Corpus) -> None:
        first, created = corpus.add("travel.md", TRAVEL)
        again, created_again = corpus.add("renamed-copy.md", TRAVEL)
        assert created
        assert not created_again
        assert again == first
        assert corpus.stats() == {"documents": 1, "chunks": first.chunk_count}

    def test_concurrent_uploads_of_the_same_file_create_one_document(self, corpus: Corpus) -> None:
        results: list[bool] = []
        barrier = threading.Barrier(8)

        def upload() -> None:
            barrier.wait()
            results.append(corpus.add("travel.md", TRAVEL)[1])

        threads = [threading.Thread(target=upload) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results.count(True) == 1
        assert corpus.stats()["documents"] == 1
        hits = corpus.search("business class flights", k=10)
        assert len({h.chunk.id for h in hits}) == len(hits)

    def test_pdf_hits_carry_page_numbers(self, tmp_path: Path) -> None:
        corpus = Corpus(tmp_path, HashingEmbedder(dim=256), chunk_words=8, overlap_words=2)
        corpus.add(
            "handbook.pdf",
            make_pdf(["Welcome to the company.", "Laptops are replaced every three years."]),
        )
        hit = corpus.search("when are laptops replaced", k=1)[0]
        assert (hit.chunk.page_start, hit.chunk.page_end) == (2, 2)

    def test_chunks_are_listed_in_reading_order(self, corpus: Corpus) -> None:
        document, _ = corpus.add("travel.md", TRAVEL)
        chunks = corpus.chunks()
        assert [c.ordinal for c in chunks] == list(range(document.chunk_count))
        assert chunks[0].section == "Travel policy › Flights"

    def test_rejected_upload_leaves_no_trace(self, corpus: Corpus, tmp_path: Path) -> None:
        with pytest.raises(UnsupportedDocument):
            corpus.add("fake.pdf", b"not a pdf")
        assert corpus.stats() == {"documents": 0, "chunks": 0}
        assert list((tmp_path / "data" / "originals").iterdir()) == []

    def test_the_uploaded_file_is_kept(self, corpus: Corpus, tmp_path: Path) -> None:
        document, _ = corpus.add("travel.md", TRAVEL)
        assert (tmp_path / "data" / "originals" / document.id).read_bytes() == TRAVEL


class TestDelete:
    def test_delete_removes_from_every_index(self, corpus: Corpus, tmp_path: Path) -> None:
        document, _ = corpus.add("travel.md", TRAVEL)
        corpus.delete(document.id)
        assert corpus.documents() == []
        for mode in ("hybrid", "bm25", "dense"):
            assert corpus.search("business class", mode=mode) == []
        assert not (tmp_path / "data" / "originals" / document.id).exists()

    def test_delete_unknown(self, corpus: Corpus) -> None:
        with pytest.raises(DocumentNotFound):
            corpus.delete("nope")

    def test_can_reupload_after_delete(self, corpus: Corpus) -> None:
        document, _ = corpus.add("travel.md", TRAVEL)
        corpus.delete(document.id)
        assert corpus.add("travel.md", TRAVEL)[1] is True

    def test_delete_leaves_the_index_a_fresh_build_would_have(
        self, tmp_path: Path, leave_policy_md: bytes
    ) -> None:
        # BM25 keeps document counts and lengths for IDF and length
        # normalisation; a delete that missed one would shift every score.
        edited = Corpus(tmp_path / "edited", HashingEmbedder(dim=256))
        fresh = Corpus(tmp_path / "fresh", HashingEmbedder(dim=256))
        try:
            removed, _ = edited.add("travel.md", TRAVEL)
            edited.add("leave.md", leave_policy_md)
            edited.delete(removed.id)
            fresh.add("leave.md", leave_policy_md)
            for query in ("الإجازة السنوية", "work remotely", "business class"):
                for mode in ("hybrid", "bm25", "dense"):
                    assert edited.search(query, mode=mode) == fresh.search(query, mode=mode)
        finally:
            edited.close()
            fresh.close()


class TestReindex:
    def test_reindex_applies_the_current_chunker(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        small = Corpus(data, HashingEmbedder(dim=256), chunk_words=8, overlap_words=2)
        document, _ = small.add("travel.md", TRAVEL)
        old_ids = {c.id for c in small.chunks()}
        small.close()

        corpus = Corpus(data, HashingEmbedder(dim=256))
        try:
            rebuilt = corpus.reindex(document.id)
            assert rebuilt.chunk_count < document.chunk_count
            assert rebuilt.created_at == document.created_at
            chunks = corpus.chunks()
            assert len(chunks) == rebuilt.chunk_count
            assert old_ids.isdisjoint(c.id for c in chunks)
            for mode in ("hybrid", "bm25", "dense"):
                assert corpus.search("per diem Dubai", mode=mode)[0].chunk in chunks
            loaded = VectorIndex.load(data / "vectors.npz")
            assert loaded is not None
            assert sorted(loaded[0].keys) == sorted(c.id for c in chunks)
        finally:
            corpus.close()

    def test_reindex_matches_a_fresh_upload(self, tmp_path: Path, leave_policy_md: bytes) -> None:
        reindexed = Corpus(tmp_path / "a", HashingEmbedder(dim=256))
        fresh = Corpus(tmp_path / "b", HashingEmbedder(dim=256))
        try:
            document, _ = reindexed.add("leave.md", leave_policy_md)
            reindexed.add("travel.md", TRAVEL)
            reindexed.reindex(document.id)
            fresh.add("leave.md", leave_policy_md)
            fresh.add("travel.md", TRAVEL)
            for query in ("الإجازة السنوية", "work remotely", "business class"):
                got, want = reindexed.search(query), fresh.search(query)
                # Rows sit in a different order in the matrix, which can move
                # float32 dot products in the last digit.
                assert [(h.chunk, h.score, h.coverage) for h in got] == [
                    (h.chunk, h.score, h.coverage) for h in want
                ]
                assert [h.similarity for h in got] == pytest.approx([h.similarity for h in want])
        finally:
            reindexed.close()
            fresh.close()

    def test_documents_without_a_kept_upload_cannot_be_reindexed(
        self, corpus: Corpus, tmp_path: Path
    ) -> None:
        document, _ = corpus.add("travel.md", TRAVEL)
        (tmp_path / "data" / "originals" / document.id).unlink()
        with pytest.raises(OriginalMissing, match="upload it again"):
            corpus.reindex(document.id)
        assert corpus.search("business class")[0].chunk.document_id == document.id

    def test_reindex_unknown(self, corpus: Corpus) -> None:
        with pytest.raises(DocumentNotFound):
            corpus.reindex("nope")


class TestPersistence:
    def test_reopen_restores_indexes_without_re_embedding(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        first = Corpus(data, HashingEmbedder(dim=256))
        first.add("travel.md", TRAVEL)
        first.close()
        mtime = (data / "vectors.npz").stat().st_mtime_ns

        second = Corpus(data, HashingEmbedder(dim=256))
        assert second.search("per diem Riyadh", k=1)[0].chunk.section == "Travel policy › Per diem"
        assert (data / "vectors.npz").stat().st_mtime_ns == mtime
        second.close()

    def test_missing_vector_file_is_rebuilt_from_sqlite(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        Corpus(data, HashingEmbedder(dim=256)).add("travel.md", TRAVEL)
        (data / "vectors.npz").unlink()
        reopened = Corpus(data, HashingEmbedder(dim=256))
        assert reopened.search("Dubai allowance", k=1, mode="dense")
        assert (data / "vectors.npz").exists()

    def test_stale_vectors_from_an_interrupted_delete_are_dropped(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        corpus = Corpus(data, HashingEmbedder(dim=256))
        corpus.add("travel.md", TRAVEL)
        # Simulate a crash after the SQLite commit but before the vector save:
        # the file still lists a chunk the database no longer has.
        loaded = VectorIndex.load(data / "vectors.npz")
        assert loaded is not None
        index, name = loaded
        index.add(["ghost"], np.full((1, 256), 1 / 16, dtype=np.float32))
        index.save(data / "vectors.npz", name)
        corpus.close()

        reopened = Corpus(data, HashingEmbedder(dim=256))
        reloaded = VectorIndex.load(data / "vectors.npz")
        assert reloaded is not None
        assert "ghost" not in reloaded[0].keys
        assert reopened.stats()["chunks"] == len(reloaded[0])

    def test_files_left_by_an_interrupted_delete_are_removed(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        corpus = Corpus(data, HashingEmbedder(dim=256))
        kept, _ = corpus.add("travel.md", TRAVEL)
        corpus.close()
        (data / "originals" / "deleted-document").write_bytes(b"old upload")
        (data / "originals" / ".upload-partial").write_bytes(b"half")

        Corpus(data, HashingEmbedder(dim=256)).close()
        assert [p.name for p in (data / "originals").iterdir()] == [kept.id]

    def test_changing_the_embedder_re_embeds(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        Corpus(data, HashingEmbedder(dim=256)).add("travel.md", TRAVEL)
        reopened = Corpus(data, HashingEmbedder(dim=128))
        loaded = VectorIndex.load(data / "vectors.npz")
        assert loaded is not None
        assert loaded[0].dim == 128
        assert loaded[1] == reopened.embedder_name


class TestSearch:
    def test_hits_report_component_ranks_and_evidence(self, corpus: Corpus) -> None:
        corpus.add("travel.md", TRAVEL)
        hit = corpus.search("business class flights longer than six hours", k=1)[0]
        assert hit.bm25_rank == 1
        assert hit.dense_rank == 1
        assert hit.coverage == 1.0
        assert 0 < hit.similarity <= 1
        assert hit.evidence == 1.0

    def test_modes_use_one_signal(self, corpus: Corpus) -> None:
        corpus.add("travel.md", TRAVEL)
        assert all(h.dense_rank is None for h in corpus.search("economy", mode="bm25"))
        assert all(h.bm25_rank is None for h in corpus.search("economy", mode="dense"))

    def test_empty_corpus_and_empty_query(self, corpus: Corpus) -> None:
        assert corpus.search("anything") == []
        corpus.add("travel.md", TRAVEL)
        assert corpus.search("؟") == []
