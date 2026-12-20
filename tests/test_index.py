from pathlib import Path

import numpy as np
import pytest

from sanad.embeddings import HashingEmbedder
from sanad.index import BM25, VectorIndex, reciprocal_rank_fusion
from sanad.text.analysis import analyze

DOCS = {
    "annual": "يستحق الموظف إجازة سنوية مدتها ٢١ يوماً.",
    "sick": "تمنح الإجازة المرضية بتقرير طبي معتمد.",
    "travel": "Business class is allowed on flights longer than six hours.",
    "hotel": "Hotel stays are capped at SAR 900 per night in Riyadh.",
}


@pytest.fixture
def bm25() -> BM25:
    index = BM25()
    for key, text in DOCS.items():
        index.add(key, analyze(text))
    return index


class TestBM25:
    def test_ranks_the_matching_document_first_in_each_language(self, bm25: BM25) -> None:
        assert bm25.search(analyze("كم مدة الإجازة السنوية؟"), k=1)[0][0] == "annual"
        assert bm25.search(analyze("hotel cap in Riyadh"), k=1)[0][0] == "hotel"

    def test_morphological_variants_match(self, bm25: BM25) -> None:
        # Query uses plural + article; document has the singular indefinite form.
        assert bm25.search(analyze("الإجازات السنوية للموظفين"), k=1)[0][0] == "annual"

    def test_unrelated_query_returns_nothing(self, bm25: BM25) -> None:
        assert bm25.search(analyze("parental leave in Germany"), k=5) == []

    def test_remove_forgets_terms_and_lengths(self, bm25: BM25) -> None:
        bm25.remove("hotel")
        assert "hotel" not in bm25
        assert bm25.search(analyze("hotel Riyadh"), k=5) == []
        bm25.remove("hotel")  # idempotent
        assert len(bm25) == 3

    def test_adding_twice_is_a_no_op(self, bm25: BM25) -> None:
        before = bm25.search(analyze("hotel"), k=1)
        bm25.add("hotel", analyze(DOCS["hotel"]))
        assert bm25.search(analyze("hotel"), k=1) == before

    def test_alternative_readings_are_not_double_counted(self) -> None:
        index = BM25()
        index.add("indefinite", analyze("وظيفة شاغرة"))  # carries both readings
        index.add("definite", analyze("الوظيفة شاغرة"))  # one reading
        scores = dict(index.search(analyze("الوظيفة"), k=2))
        assert scores["indefinite"] == pytest.approx(scores["definite"], rel=0.05)

    def test_coverage(self, bm25: BM25) -> None:
        assert bm25.coverage("hotel", analyze("hotel stays in Riyadh")) == 1.0
        assert 0 < bm25.coverage("hotel", analyze("hotel Riyadh Jeddah")) < 1
        assert bm25.coverage("hotel", analyze("")) == 0.0
        assert bm25.coverage("missing", analyze("hotel")) == 0.0

    def test_coverage_weights_rare_terms_more(self) -> None:
        index = BM25()
        for i in range(5):
            index.add(f"d{i}", analyze(f"company policy section {i}"))
        index.add("target", analyze("company policy on housing"))
        # Both queries miss one term; missing the rare one should cost more.
        misses_common = index.coverage("target", analyze("housing employees"))
        misses_rare = index.coverage("target", analyze("company pension"))
        assert misses_rare < misses_common

    def test_readings_missing_from_the_corpus_do_not_change_coverage(self, bm25: BM25) -> None:
        query = analyze("hotel Riyadh Jeddah")
        with_alternatives = [(*group, "unseen-reading") for group in query]
        assert bm25.coverage("hotel", with_alternatives) == bm25.coverage("hotel", query)

    def test_a_word_is_weighted_by_its_own_reading_when_the_corpus_has_it(self) -> None:
        index = BM25()
        for i in range(4):
            index.add(f"ar{i}", analyze(f"إجازة سنوية رقم {i}"))
        index.add("en", analyze("rare English mention of leave"))
        # "leave" is rare only because little of the corpus is English; it
        # must not make the Arabic word it translates look rare too.
        translated = [("اجاز", "leave"), ("سنوي",)]
        assert index.coverage("ar0", translated) == index.coverage("ar0", [("اجاز",), ("سنوي",)])


class TestVectorIndex:
    def _unit(self, *values: float) -> np.ndarray:
        v = np.array(values, dtype=np.float32)
        return v / np.linalg.norm(v)

    def test_search_orders_by_cosine(self) -> None:
        index = VectorIndex(dim=2)
        index.add(
            ["x", "y", "xy"], np.stack([self._unit(1, 0), self._unit(0, 1), self._unit(1, 1)])
        )
        assert [k for k, _ in index.search(self._unit(1, 0.1), k=3)] == ["x", "xy", "y"]
        scores = index.scores(self._unit(0, 1))
        assert scores[index.row("y")] == pytest.approx(1.0)
        assert index.row("missing") is None

    def test_remove_and_re_add(self) -> None:
        index = VectorIndex(dim=2)
        index.add(["a", "b", "c"], np.stack([self._unit(1, 0), self._unit(0, 1), self._unit(1, 1)]))
        index.remove(["b", "nope"])
        assert index.keys == ["a", "c"]
        assert [k for k, _ in index.search(self._unit(0, 1), k=5)] == ["c", "a"]
        index.add(["a"], self._unit(0, 1)[None, :])  # duplicate key is ignored
        assert len(index) == 2

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match="expected"):
            VectorIndex(dim=3).add(["a"], np.zeros((1, 2), dtype=np.float32))

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        index = VectorIndex(dim=2)
        index.add(["a", "ب"], np.stack([self._unit(1, 0), self._unit(0, 1)]))
        path = tmp_path / "vectors.npz"
        index.save(path, "test-embedder")
        loaded = VectorIndex.load(path)
        assert loaded is not None
        restored, embedder = loaded
        assert embedder == "test-embedder"
        assert restored.keys == ["a", "ب"]
        assert list(tmp_path.iterdir()) == [path]  # no temp files left behind

    def test_load_missing_file(self, tmp_path: Path) -> None:
        assert VectorIndex.load(tmp_path / "absent.npz") is None


class TestFusion:
    def test_documents_ranked_well_by_both_lists_win(self) -> None:
        fused = reciprocal_rank_fusion(["a", "b", "c"], ["b", "c", "a"])
        assert [k for k, _ in fused] == ["b", "a", "c"]

    def test_document_in_one_list_still_appears(self) -> None:
        fused = dict(reciprocal_rank_fusion(["a"], ["b"]))
        assert fused == {"a": pytest.approx(1 / 61), "b": pytest.approx(1 / 61)}

    def test_empty(self) -> None:
        assert reciprocal_rank_fusion([], []) == []

    def test_a_lighter_ranking_moves_results_less(self) -> None:
        lexical, dense = ["a", "b", "c"], ["b", "c", "a"]
        assert [k for k, _ in reciprocal_rank_fusion(lexical, dense)] == ["b", "a", "c"]
        fused = reciprocal_rank_fusion(lexical, dense, weights=(1.0, 0.5))
        assert [k for k, _ in fused] == ["a", "b", "c"]
        assert fused[0][1] == pytest.approx(1 / 61 + 0.5 / 63)

    def test_weights_must_match_the_rankings(self) -> None:
        with pytest.raises(ValueError, match="one weight per ranking"):
            reciprocal_rank_fusion(["a"], ["b"], weights=(1.0,))


class TestHashingEmbedder:
    def test_vectors_are_unit_length_and_deterministic(self) -> None:
        embedder = HashingEmbedder(dim=256)
        a = embedder.embed_documents(["إجازة سنوية", "annual leave"])
        assert a.shape == (2, 256)
        assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
        assert np.array_equal(a[0], HashingEmbedder(dim=256).embed_query("إجازة سنوية"))

    def test_related_arabic_forms_are_closer_than_unrelated_text(self) -> None:
        embedder = HashingEmbedder()
        query = embedder.embed_query("إجازات الموظفين السنوية")
        related, unrelated = embedder.embed_documents(
            ["يحصل الموظف على إجازة سنوية", "تذاكر الطيران بالدرجة السياحية"]
        )
        assert float(query @ related) > float(query @ unrelated) + 0.2

    def test_empty_text_is_a_zero_vector(self) -> None:
        assert not HashingEmbedder(dim=64).embed_query("؟").any()

    def test_name_changes_with_parameters(self) -> None:
        assert HashingEmbedder(dim=512).name != HashingEmbedder(dim=1024).name
