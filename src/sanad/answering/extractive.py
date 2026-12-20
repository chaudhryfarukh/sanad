"""An offline answerer that quotes the best-matching sentences.

It never paraphrases, so it cannot hallucinate, and it cannot translate: when
the evidence is in the other language it says so and quotes it as written.
It is the default when no LLM is configured and the answerer used in tests.
"""

from __future__ import annotations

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
        candidates: list[_Candidate] = []
        for passage in passages:
            for position, sentence in enumerate(split_sentences(passage.text)):
                vocabulary = set(terms(sentence))
                matched = sum(any(t in vocabulary for t in group) for group in query)
                if matched:
                    # Coverage dominates; retrieval rank only breaks ties.
                    score = matched / len(query) + 0.01 / passage.number
                    candidates.append(_Candidate(passage.number, position, sentence, score))
        if not candidates and passages:
            # Nothing overlaps lexically, yet retrieval judged the top passage
            # relevant (typically a cross-language match from a multilingual
            # embedder). Quote its opening rather than declining.
            top = passages[0]
            return [
                _Candidate(top.number, i, s, 0.0)
                for i, s in enumerate(split_sentences(top.text)[: self._max_sentences])
            ]
        best = sorted(candidates, key=lambda c: -c.score)[: self._max_sentences]
        return sorted(best, key=lambda c: (c.passage, c.position))
