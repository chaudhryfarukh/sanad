import itertools

import pytest

from sanad.ingest.chunking import chunk_id, chunk_pages
from sanad.ingest.loaders import Page, extract_pages


class TestChunking:
    def test_chunks_respect_sentence_boundaries(self) -> None:
        sentences = [f"Sentence {i} has exactly six words." for i in range(20)]
        chunks = chunk_pages("d", [Page(1, " ".join(sentences))], max_words=30, overlap_words=6)
        for chunk in chunks:
            assert chunk.text.endswith("words.")
            assert len(chunk.text.split()) <= 30

    def test_consecutive_chunks_overlap(self) -> None:
        sentences = [f"Sentence {i} has exactly six words." for i in range(20)]
        chunks = chunk_pages("d", [Page(1, " ".join(sentences))], max_words=30, overlap_words=6)
        for a, b in itertools.pairwise(chunks):
            last_sentence = a.text.rsplit("Sentence", 1)[1]
            assert b.text.startswith("Sentence" + last_sentence)

    def test_headings_start_chunks_and_set_section(self, leave_policy_md: bytes) -> None:
        pages = extract_pages(leave_policy_md, "text/markdown", max_pages=1)
        chunks = chunk_pages("d", pages)
        assert [c.section for c in chunks] == [
            "سياسة الإجازات › الإجازة السنوية",
            "سياسة الإجازات › الإجازة المرضية",
            "سياسة الإجازات › Remote work",
        ]
        assert [c.lang for c in chunks] == ["ar", "ar", "en"]
        assert chunks[0].index_text.startswith("سياسة الإجازات › الإجازة السنوية\n")

    def test_chunk_spanning_pages_records_both(self) -> None:
        chunks = chunk_pages("d", [Page(4, "Starts here."), Page(5, "Ends here.")])
        assert len(chunks) == 1
        assert (chunks[0].page_start, chunks[0].page_end) == (4, 5)

    def test_overlong_arabic_sentence_splits_on_arabic_punctuation(self) -> None:
        clause = " ".join(["كلمة"] * 8)
        sentence = f"{clause}؛ {clause}، {clause}."
        chunks = chunk_pages("d", [Page(1, sentence)], max_words=10, overlap_words=2)
        assert [c.text for c in chunks] == [f"{clause}؛", f"{clause}،", f"{clause}."]

    def test_ids_are_stable_and_scoped_to_the_document(self, leave_policy_md: bytes) -> None:
        pages = extract_pages(leave_policy_md, "text/markdown", max_pages=1)
        first = [c.id for c in chunk_pages("doc-a", pages)]
        assert first == [c.id for c in chunk_pages("doc-a", pages)]
        assert set(first).isdisjoint(c.id for c in chunk_pages("doc-b", pages))
        assert len(set(first)) == len(first)

    def test_repeated_text_in_one_document_gets_distinct_ids(self) -> None:
        assert chunk_id("d", 0, "Same.") != chunk_id("d", 1, "Same.")

    def test_overlap_must_be_smaller_than_chunk(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            chunk_pages("d", [Page(1, "x")], max_words=10, overlap_words=10)
