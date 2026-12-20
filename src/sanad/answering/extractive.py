"""An offline answerer that quotes the best-matching sentences.

It never paraphrases, so it cannot hallucinate, and it cannot translate: when
the evidence is in the other language it says so and quotes it as written.
It is the default when no LLM is configured and the answerer used in tests.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from sanad.answering.base import DECLINE_MESSAGES, AnswerLanguage, Passage
from sanad.text.analysis import analyze, answer_language, split_sentences, terms

_CROSS_LANGUAGE_LEAD: dict[AnswerLanguage, str] = {
    "en": "The relevant passage is in Arabic:",
    "ar": "المقطع ذو الصلة باللغة الإنجليزية:",
}


@dataclass(frozen=True, slots=True)
class _Candidate:
    passage: int
    position: int
    text: str
    score: float


class ExtractiveAnswerer:
    name = "extractive"

    def __init__(self, max_sentences: int = 2) -> None:
        self._max_sentences = max_sentences

    def stream(
        self, question: str, passages: Sequence[Passage], language: AnswerLanguage
    ) -> Iterator[str]:
        chosen = self._select(question, passages)
        if not chosen:
            yield DECLINE_MESSAGES[language]
            return
        parts = [f"{c.text} [{c.passage}]" for c in chosen]
        if all(answer_language(c.text) != language for c in chosen):
            parts.insert(0, _CROSS_LANGUAGE_LEAD[language])
        # Word-sized pieces so the UI renders this the same way as a model stream.
        yield from re.findall(r"\S+\s*", " ".join(parts))

    def _select(self, question: str, passages: Sequence[Passage]) -> list[_Candidate]:
        query = list(dict.fromkeys(analyze(question)))
        sentences = [
            (passage.number, position, sentence, set(terms(sentence)))
            for passage in passages
            for position, sentence in enumerate(_sentences(passage.text))
        ]
        # Weight query terms by how rare they are among the retrieved sentences:
        # in "hotel limit in Dubai" the sentence naming Dubai beats the one
        # that only repeats "hotel".
        weights = [
            math.log(1 + len(sentences) / (1 + sum(_has(group, v) for *_, v in sentences)))
            for group in query
        ]
        total = sum(weights) or 1.0
        candidates: list[_Candidate] = []
        for number, position, sentence, vocabulary in sentences:
            matched = sum(
                w for group, w in zip(query, weights, strict=True) if _has(group, vocabulary)
            )
            if matched:
                # Coverage dominates; retrieval rank only breaks ties.
                score = matched / total + 0.01 / number
                candidates.append(_Candidate(number, position, sentence, score))
        if not candidates and passages:
            # Nothing overlaps lexically, yet retrieval judged the top passage
            # relevant (typically a cross-language match from a multilingual
            # embedder). Quote its opening rather than declining.
            top = passages[0]
            return [
                _Candidate(top.number, i, s, 0.0)
                for i, s in enumerate(_sentences(top.text)[: self._max_sentences])
            ]
        ranked = sorted(candidates, key=lambda c: -c.score)
        best: list[_Candidate] = []
        for candidate in ranked:
            if len(best) >= self._max_sentences:
                break
            if candidate in best:
                continue
            best.append(candidate)
            if candidate.text.endswith(":"):
                # A lead-in ("The limits are:") answers nothing on its own, so
                # it always brings the best-matching line after it, even if
                # that goes one over the sentence budget.
                follower = next(
                    (
                        c
                        for c in ranked
                        if c.passage == candidate.passage and c.position > candidate.position
                    ),
                    None,
                )
                if follower is not None and follower not in best:
                    best.append(follower)
        return sorted(best, key=lambda c: (c.passage, c.position))


def _sentences(text: str) -> list[str]:
    return [s for line in text.split("\n") for s in split_sentences(line)]


def _has(group: tuple[str, ...], vocabulary: set[str]) -> bool:
    return any(t in vocabulary for t in group)
