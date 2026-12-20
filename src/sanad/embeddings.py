"""Dense embedders.

Two implementations sit behind one small protocol. The default hashes
character n-grams of analysed terms into a fixed-size vector: it needs no
model download, is deterministic, and is good at the fuzzy lexical matching
BM25 misses (inflections the stemmer leaves alone, typos, compounds). It
cannot match across languages; that is what the optional multilingual
sentence-transformers model is for.
"""

from __future__ import annotations

import zlib
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np
import numpy.typing as npt

from sanad.text.analysis import terms

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]


class Embedder(Protocol):
    name: str
    """Identifies the model and its parameters; stored next to persisted
    vectors so a configuration change triggers re-embedding."""
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024, ngram_min: int = 3, ngram_max: int = 5) -> None:
        self.dim = dim
        self._ngrams = (ngram_min, ngram_max)
        # Bump the version whenever `terms()` changes what it emits: the name
        # is stored with the vectors, and a new one re-embeds on startup.
        self.name = f"hashing-v2:d{dim}:n{ngram_min}-{ngram_max}"

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row] = self._embed(text)
        return out

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)

    def _embed(self, text: str) -> Vector:
        counts: Counter[int] = Counter()
        signs: dict[int, float] = {}
        for term in terms(text):
            for bucket, sign in _term_features(term, self.dim, *self._ngrams):
                counts[bucket] += 1
                signs[bucket] = sign
        vector = np.zeros(self.dim, dtype=np.float32)
        for bucket, count in counts.items():
            # Sublinear term frequency keeps one repeated word from dominating.
            vector[bucket] = signs[bucket] * (1.0 + np.log(count))
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector


@lru_cache(maxsize=65_536)
def _term_features(term: str, dim: int, lo: int, hi: int) -> tuple[tuple[int, float], ...]:
    padded = f"<{term}>"
    grams = [f"w:{term}"]
    for n in range(lo, hi + 1):
        grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    features = []
    for gram in grams:
        # crc32 rather than hash(): Python salts str hashes per process and the
        # vectors are persisted.
        h = zlib.crc32(gram.encode())
        features.append((h % dim, 1.0 if h & 0x80000000 else -1.0))
    return tuple(features)


class SentenceTransformerEmbedder:
    """Multilingual embeddings via sentence-transformers (`pip install sanad[st]`).

    The default model is E5, which expects "query: " / "passage: " prefixes.
    Never used in tests: it downloads weights on first use.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415  optional extra
        except ImportError as exc:
            raise RuntimeError("the 'st' embedder needs: pip install 'sanad[st]'") from exc
        self._model = SentenceTransformer(model_name)
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self.name = f"st:{model_name}"
        self.dim = int(self._encode(["dimension probe"]).shape[1])

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode([self._passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self._encode([self._query_prefix + text])[0]
        return vector

    def _encode(self, texts: list[str]) -> Matrix:
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        )
        matrix: Matrix = np.asarray(vectors, dtype=np.float32)
        return matrix
