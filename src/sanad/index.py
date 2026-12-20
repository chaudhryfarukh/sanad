"""In-memory retrieval indexes: BM25 over analysed terms, a dense matrix, and
reciprocal rank fusion to combine their rankings."""

from __future__ import annotations

import io
import math
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from sanad.embeddings import Matrix, Vector

TermGroups = Sequence[tuple[str, ...]]


class BM25:
    """Okapi BM25 with incremental add/remove.

    Query tokens are scored as groups of alternative readings (see
    `analysis.analyze`): a group contributes its best-matching reading, so a
    word with two plausible stems is not counted twice.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._postings: dict[str, set[str]] = {}
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._tf)

    def __contains__(self, key: object) -> bool:
        return key in self._tf

    def add(self, key: str, groups: TermGroups) -> None:
        if key in self._tf:
            return
        tf = Counter(term for group in groups for term in group)
        self._tf[key] = tf
        self._lengths[key] = len(groups)
        self._total_length += len(groups)
        for term in tf:
            self._postings.setdefault(term, set()).add(key)

    def remove(self, key: str) -> None:
        tf = self._tf.pop(key, None)
        if tf is None:
            return
        self._total_length -= self._lengths.pop(key)
        for term in tf:
            keys = self._postings[term]
            keys.discard(key)
            if not keys:
                del self._postings[term]

    def _idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        n = len(self._tf)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def weight(self, group: tuple[str, ...]) -> float:
        """How much a query token counts towards coverage; see `coverage`."""
        seen = next((term for term in group if term in self._postings), None)
        return self._idf(seen) if seen else max(self._idf(term) for term in group)

    def search(self, query: TermGroups, k: int) -> list[tuple[str, float]]:
        if not self._tf:
            return []
        avg_length = self._total_length / len(self._tf) or 1.0
        scores: dict[str, float] = {}
        for group in dict.fromkeys(query):
            best: dict[str, float] = {}
            for term in group:
                idf = self._idf(term)
                for key in self._postings.get(term, ()):
                    tf = self._tf[key][term]
                    norm = self.k1 * (1 - self.b + self.b * self._lengths[key] / avg_length)
                    score = idf * tf * (self.k1 + 1) / (tf + norm)
                    if score > best.get(key, 0.0):
                        best[key] = score
            for key, score in best.items():
                scores[key] = scores.get(key, 0.0) + score
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    def coverage(self, key: str, query: TermGroups) -> float:
        """IDF-weighted share of the query's tokens that occur in the document.

        Weighting matters: in a policy corpus "company", "employee" and
        "policy" match almost every chunk, and an unweighted share would rate
        "housing allowance policy for employees" as well covered by the
        internet-allowance paragraph. A query term the corpus has never seen
        gets the highest weight, so its absence counts the most.

        A token's weight comes from its first reading the corpus contains.
        Readings are ordered most literal first, so this is the word as the
        user wrote it when the corpus has it, and an alternative stem or a
        translation only when it does not. A reading that never occurs says
        nothing about how rare the word is, and a translation's IDF comes
        from the other language's share of the corpus, which is not
        comparable.
        """
        groups = list(dict.fromkeys(query))
        tf = self._tf.get(key)
        if not groups or tf is None:
            return 0.0
        weights = [self.weight(group) for group in groups]
        matched = sum(
            w for w, group in zip(weights, groups, strict=True) if any(t in tf for t in group)
        )
        return matched / sum(weights)


class VectorIndex:
    """Row-major matrix of L2-normalised vectors with exact cosine search.

    Exact search is a single matrix-vector product; at the corpus sizes this
    service targets (tens of thousands of chunks) it beats any ANN structure
    on both latency and simplicity.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.keys: list[str] = []
        self._rows: dict[str, int] = {}
        self._matrix: Matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.keys)

    def add(self, keys: Sequence[str], vectors: Matrix) -> None:
        if vectors.shape != (len(keys), self.dim):
            raise ValueError(f"expected {(len(keys), self.dim)} vectors, got {vectors.shape}")
        fresh = [i for i, key in enumerate(keys) if key not in self._rows]
        for i in fresh:
            self._rows[keys[i]] = len(self.keys)
            self.keys.append(keys[i])
        self._matrix = np.vstack([self._matrix, vectors[fresh].astype(np.float32)])

    def remove(self, keys: Iterable[str]) -> None:
        drop = {self._rows[k] for k in keys if k in self._rows}
        if not drop:
            return
        keep = [i for i in range(len(self.keys)) if i not in drop]
        self._matrix = self._matrix[keep]
        self.keys = [self.keys[i] for i in keep]
        self._rows = {key: row for row, key in enumerate(self.keys)}

    def scores(self, vector: Vector) -> Vector:
        """Cosine similarity with every row, in `keys` order."""
        scores: Vector = self._matrix @ vector
        return scores

    def search(self, vector: Vector, k: int) -> list[tuple[str, float]]:
        return self.top(self.scores(vector), k)

    def top(self, scores: Vector, k: int) -> list[tuple[str, float]]:
        """The `k` best rows of a score array from `scores()`."""
        if not self.keys:
            return []
        k = min(k, len(self.keys))
        top = np.argpartition(-scores, k - 1)[:k]
        order = sorted(top, key=lambda i: (-float(scores[i]), self.keys[i]))
        return [(self.keys[i], float(scores[i])) for i in order]

    def row(self, key: str) -> int | None:
        """Position of `key` in `keys`, and so in arrays from `scores()`."""
        return self._rows.get(key)

    def save(self, path: Path, embedder_name: str) -> None:
        """Write atomically: a crash mid-write must never leave a truncated
        file that the next start would load."""
        buffer = io.BytesIO()
        np.savez(
            buffer,
            matrix=self._matrix,
            keys=np.array(self.keys, dtype=np.str_),
            embedder=np.array(embedder_name),
        )
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(buffer.getvalue())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> tuple[VectorIndex, str] | None:
        """The persisted index and the embedder that produced it, if any."""
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            matrix = data["matrix"].astype(np.float32)
            keys = [str(k) for k in data["keys"]]
            embedder = str(data["embedder"])
        index = cls(matrix.shape[1])
        index.add(keys, matrix)
        return index, embedder


def reciprocal_rank_fusion(
    *rankings: Sequence[str], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """Fuse ranked lists by summing weight / (k + rank).

    RRF needs no score calibration between BM25 and cosine similarity, which
    live on unrelated scales; k=60 is the constant from Cormack et al. (2009).
    Weights let a weaker ranker break ties without overruling a stronger one.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
