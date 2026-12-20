from pathlib import Path

import pytest

from sanad.corpus import Corpus
from sanad.embeddings import HashingEmbedder
from sanad.text.analysis import analyze
from sanad.text.glossary import Glossary

GLOSSARY = Glossary.parse(
    """
    # leave
    leave, vacation = إجازة
    annual = سنوية
    laptop = حاسوب, محمول
    overtime = عمل إضافي
    """
)


class TestParse:
    def test_rejects_lines_without_both_sides(self) -> None:
        with pytest.raises(ValueError, match="line 2"):
            Glossary.parse("leave = إجازة\nleave =\n")

    def test_builtin_glossary_loads_and_extra_files_extend_it(self, tmp_path: Path) -> None:
        extra = tmp_path / "terms.txt"
        extra.write_text("gym = نادي رياضي, نادي\n", encoding="utf-8")
        builtin = Glossary.load()
        extended = Glossary.load(extra)
        assert len(builtin) > 300
        assert "نادي" in extended.expand("gym").translations


class TestExpand:
    def test_translations_join_the_word_they_translate(self) -> None:
        expansion = GLOSSARY.expand("annual leave")
        assert expansion.groups == [("annual", "سنوي"), ("leave", "اجاز")]
        assert expansion.translations == ["سنوية", "إجازة"]

    def test_arabic_words_get_english_readings(self) -> None:
        assert GLOSSARY.expand("الإجازة").groups == [("اجاز", "leave", "vacation")]

    def test_unknown_words_are_unchanged(self) -> None:
        assert GLOSSARY.expand("dress code").groups == analyze("dress code")

    def test_a_translation_is_credited_to_one_word(self) -> None:
        # Two Arabic words, one English one: "laptop" must not count twice.
        groups = GLOSSARY.expand("حاسوب محمول").groups
        assert sum("laptop" in group for group in groups) == 1

    def test_phrase_translations_reach_the_embedder_only(self) -> None:
        expansion = GLOSSARY.expand("overtime")
        assert expansion.groups == [("overtime",)]
        assert expansion.translations == ["عمل إضافي"]


class TestCrossLingualSearch:
    @pytest.fixture
    def corpus(self, tmp_path: Path, leave_policy_md: bytes) -> Corpus:
        corpus = Corpus(tmp_path, HashingEmbedder(dim=512), glossary=Glossary.load())
        corpus.add("leave.md", leave_policy_md)
        return corpus

    def test_english_question_finds_the_arabic_passage(self, corpus: Corpus) -> None:
        [hit] = corpus.search("How many days of annual leave?", k=1)
        assert "٢١ يوماً" in hit.chunk.text
        assert hit.coverage == 1.0
        # Compared with the Arabic translation, not the English question.
        assert hit.similarity > 0.2

    def test_without_a_glossary_it_does_not(self, tmp_path: Path, leave_policy_md: bytes) -> None:
        corpus = Corpus(tmp_path, HashingEmbedder(dim=512))
        corpus.add("leave.md", leave_policy_md)
        hits = corpus.search("How many days of annual leave?", k=1, mode="bm25")
        assert hits == [] or "٢١ يوماً" not in hits[0].chunk.text

    def test_one_shared_word_is_still_weak_evidence(self, corpus: Corpus) -> None:
        hits = corpus.search("What is the parental leave for adoptive parents?", k=3)
        assert max(h.coverage for h in hits) < 0.4
