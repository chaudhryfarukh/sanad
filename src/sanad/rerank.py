"""Optional second stage that reorders the fused candidates before the top k
are cut off.

Fusion ranks by where a chunk stands in each list, not by what it says about
the question as a whole. A re-ranker looks at the question and each
candidate together. The offline one checks whether the matched words sit
close to each other; the cross-encoder reads both texts with a neural model.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol

from sanad.index import TermGroups, reciprocal_rank_fusion
from sanad.text.analysis import analyze

if TYPE_CHECKING:
    from sanad.corpus import Hit


@dataclass(frozen=True, slots=True)
class Query:
    text: str
    groups: TermGroups
    """One entry per distinct query word, with its alternative readings and
    glossary translations."""
    weights: tuple[float, ...]
    """How much each group counts, as the corpus's IDF for it."""


class Reranker(Protocol):
    name: str

    def rerank(self, query: Query, hits: Sequence[Hit]) -> list[Hit]:
        """Return `hits` in their new order, with `score` set to the
        re-ranker's own score."""
        ...


def best_window(query: Query, tokens: TermGroups, window: int) -> float:
    """The largest IDF-weighted share of the query found within `window`
    consecutive content words of `tokens`."""
    total = sum(query.weights)
    if total <= 0:
        return 0.0
    owners: dict[str, set[int]] = {}
    for g, group in enumerate(query.groups):
        for reading in group:
            owners.setdefault(reading, set()).add(g)
    events = [
        (position, g)
        for position, token in enumerate(tokens)
        for g in sorted({g for reading in token for g in owners.get(reading, ())})
    ]
    counts: Counter[int] = Counter()
    covered = best = 0.0
    left = 0
    for position, g in events:
        if counts[g] == 0:
            covered += query.weights[g]
        counts[g] += 1
        while events[left][0] <= position - window:
            dropped = events[left][1]
            counts[dropped] -= 1
            if counts[dropped] == 0:
                covered -= query.weights[dropped]
            left += 1
        best = max(best, covered)
    return min(best / total, 1.0)


@lru_cache(maxsize=4096)
def _tokens(text: str) -> tuple[tuple[str, ...], ...]:
    # The same chunks come back query after query, and analysing twenty of
    # them on every search cost more than the search itself.
    return tuple(analyze(text))


class ProximityReranker:
    """Promotes chunks where the question's words occur near each other.

    A chunk that mentions "car" in one clause and "manager" in another covers
    the same words as one that answers "which managers get a company car" in
    a sentence, and BM25 cannot tell them apart. The proximity ranking is
    fused with the incoming order rather than replacing it, because on its
    own it ignores term frequency and the embedding signal.
    """

    name = "proximity"

    def __init__(self, window: int = 30, weight: float = 1.0) -> None:
        self.window = window
        self.weight = weight

    def rerank(self, query: Query, hits: Sequence[Hit]) -> list[Hit]:
        by_id = {hit.chunk.id: hit for hit in hits}
        incoming = list(by_id)
        cover = {
            key: best_window(query, _tokens(hit.chunk.index_text), self.window)
            for key, hit in by_id.items()
        }
        proximity = sorted(incoming, key=lambda key: -cover[key])
        fused = reciprocal_rank_fusion(incoming, proximity, weights=(1.0, self.weight))
        return [replace(by_id[key], score=score) for key, score in fused]


class CrossEncoderReranker:
    """Scores each question-passage pair with a sentence-transformers
    cross-encoder (`pip install 'sanad[st]'`).

    The default model was trained on mMARCO, machine-translated MS MARCO in
    14 languages including Arabic. It is not part of the eval: it needs a
    model download, and its effect on cross-lingual pairs is unmeasured.
    """

    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1") -> None:
        try:
            from sentence_transformers import CrossEncoder  # noqa: PLC0415  optional extra
        except ImportError as exc:
            raise RuntimeError(
                "the cross-encoder re-ranker needs: pip install 'sanad[st]'"
            ) from exc
        self._model: Any = CrossEncoder(model_name)
        self.name = f"cross-encoder:{model_name}"

    def rerank(self, query: Query, hits: Sequence[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self._model.predict([(query.text, hit.chunk.text) for hit in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [replace(hit, score=float(score)) for hit, score in ranked]
