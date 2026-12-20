import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

from sanad.corpus import Corpus, Hit
from sanad.embeddings import HashingEmbedder
from sanad.rerank import CrossEncoderReranker, ProximityReranker, Query, best_window
from sanad.store import StoredChunk
from sanad.text.analysis import analyze


def hit(key: str, text: str, score: float = 0.0) -> Hit:
    chunk = StoredChunk(key, "doc", "policy.md", 0, text, None, 1, 1, "en")
    return Hit(chunk, score, None, None, 0.0, 0.0)


def query(text: str, weights: Sequence[float] | None = None) -> Query:
    groups = list(dict.fromkeys(analyze(text)))
    return Query(text, groups, tuple(weights or [1.0] * len(groups)))


FILLER = " ".join(f"filler{i}" for i in range(40))


class TestBestWindow:
    def test_words_together_score_the_full_query(self) -> None:
        q = query("company car managers")
        assert best_window(q, analyze("Managers receive a company car."), 30) == 1.0

    def test_words_further_apart_than_the_window_do_not_add_up(self) -> None:
        q = query("company car managers")
        text = f"Managers approve leave. {FILLER} A car is rented for company trips."
        assert best_window(q, analyze(text), 30) == pytest.approx(2 / 3)

    def test_rare_words_count_for_more(self) -> None:
        q = query("company car", weights=[1.0, 3.0])
        assert best_window(q, analyze("The company pays for training."), 30) == 0.25
        assert best_window(q, analyze("A car is provided."), 30) == 0.75

    def test_alternative_readings_and_translations_match(self) -> None:
        q = Query("سيارة", [("سيار", "car")], (1.0,))
        assert best_window(q, analyze("Cars are rented."), 30) == 1.0

    def test_no_query_words(self) -> None:
        assert best_window(query("the of"), analyze("anything at all"), 30) == 0.0


class TestProximityReranker:
    def test_close_words_move_a_chunk_up_without_overruling_fusion(self) -> None:
        q = query("company car managers")
        hits = [
            hit("far", f"Managers approve leave. {FILLER} Cars are rented for company trips."),
            hit("none", "Annual leave is 21 days."),
            hit("near", "Managers receive a company car."),
        ]
        reranked = ProximityReranker().rerank(q, hits)
        assert [h.chunk.id for h in reranked] == ["far", "near", "none"]
        assert reranked[1].score == pytest.approx(1 / 63 + 1 / 61)

    def test_order_is_kept_when_no_chunk_is_closer(self) -> None:
        q = query("hotel cap")
        hits = [hit(key, "The hotel cap is SAR 900.") for key in ("a", "b", "c")]
        assert [h.chunk.id for h in ProximityReranker().rerank(q, hits)] == ["a", "b", "c"]


class TestCrossEncoderReranker:
    def test_orders_by_model_score(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeCrossEncoder:
            def __init__(self, model_name: str) -> None:
                self.model_name = model_name

            def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [float(len(passage)) for _, passage in pairs]

        module = types.ModuleType("sentence_transformers")
        module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)

        reranker = CrossEncoderReranker("some/model")
        reranked = reranker.rerank(query("q"), [hit("short", "ab"), hit("long", "abcd")])
        assert reranker.name == "cross-encoder:some/model"
        assert [(h.chunk.id, h.score) for h in reranked] == [("long", 4.0), ("short", 2.0)]
        assert reranker.rerank(query("q"), []) == []

    def test_missing_extra_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(RuntimeError, match=r"sanad\[st\]"):
            CrossEncoderReranker()


class TestCorpusWithReranker:
    def test_reranker_sees_more_candidates_than_it_returns(self, tmp_path: Path) -> None:
        seen: list[int] = []

        class Reverse:
            name = "reverse"

            def rerank(self, q: Query, hits: Sequence[Hit]) -> list[Hit]:
                seen.append(len(hits))
                assert q.text == "leave days"
                assert len(q.weights) == len(q.groups) == 2
                return list(reversed(hits))

        corpus = Corpus(
            tmp_path,
            HashingEmbedder(dim=256),
            chunk_words=8,
            overlap_words=2,
            reranker=Reverse(),
            rerank_depth=4,
        )
        try:
            text = " ".join(f"Rule {i} sets leave days for group {i}." for i in range(6))
            corpus.add("leave.md", text.encode())
            plain = Corpus(tmp_path, HashingEmbedder(dim=256))
            assert len(plain.chunks()) >= 4
            expected = [h.chunk.id for h in plain.search("leave days", k=4)][::-1][:2]
            plain.close()
            assert [h.chunk.id for h in corpus.search("leave days", k=2)] == expected
            assert seen == [4]
        finally:
            corpus.close()
