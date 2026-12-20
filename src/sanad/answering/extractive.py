"""An offline answerer that quotes the best-matching sentences.

It never paraphrases, so it cannot hallucinate, and it cannot translate: when
the evidence is in the other language it says so and quotes it as written.
With a glossary it matches the question's words to sentences in the other
language through their translations, as retrieval does.
It is the default when no LLM is configured and the answerer used in tests.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from sanad.answering.base import DECLINE_MESSAGES, AnswerLanguage, Passage
from sanad.text.analysis import analyze, answer_language, split_sentences, terms
from sanad.text.glossary import Glossary

_CROSS_LANGUAGE_LEAD: dict[AnswerLanguage, str] = {
    "en": "The relevant passage is in Arabic:",
    "ar": "المقطع ذو الصلة باللغة الإنجليزية:",
}


@dataclass(frozen=True, slots=True)
class _Unit:
    """A sentence, or a list item read together with the line introducing it."""

    passage: int
    position: int
    text: str
    vocabulary: frozenset[str]
    lead: int | None  # position of the lead-in ("The limits are:") for list items


class ExtractiveAnswerer:
    name = "extractive"

    def __init__(self, max_sentences: int = 2, glossary: Glossary | None = None) -> None:
        self._max_sentences = max_sentences
        self._glossary = glossary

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

    def _select(self, question: str, passages: Sequence[Passage]) -> list[_Unit]:
        groups = self._glossary.expand(question).groups if self._glossary else analyze(question)
        query = list(dict.fromkeys(groups))
        units = [u for passage in passages for u in _units(passage.number, passage.text)]
        # Weight query terms by how rare they are among the retrieved sentences:
        # in "hotel limit in Dubai" the sentence naming Dubai beats the one
        # that only repeats "hotel".
        weights = [
            math.log(1 + len(units) / (1 + sum(_has(group, u.vocabulary) for u in units)))
            for group in query
        ]
        total = sum(weights) or 1.0
        scores: dict[tuple[int, int], float] = {}
        for u in units:
            matched = sum(
                w for group, w in zip(query, weights, strict=True) if _has(group, u.vocabulary)
            )
            if matched:
                # Coverage dominates; retrieval rank only breaks ties.
                scores[(u.passage, u.position)] = matched / total + 0.01 / u.passage
        by_key = {(u.passage, u.position): u for u in units}
        if not scores and passages:
            # Nothing overlaps lexically, yet retrieval judged the top passage
            # relevant (typically a cross-language match from a multilingual
            # embedder). Quote its opening rather than declining.
            return [u for u in units if u.passage == passages[0].number][: self._max_sentences]

        ranked = [by_key[k] for k in sorted(scores, key=lambda k: -scores[k])]
        chosen: dict[tuple[int, int], _Unit] = {}
        for unit in ranked:
            if len(chosen) >= self._max_sentences:
                break
            # A list item and its lead-in only make sense together, so either
            # brings the other, even one over the sentence budget.
            if unit.lead is not None:
                chosen.setdefault((unit.passage, unit.lead), by_key[(unit.passage, unit.lead)])
            chosen.setdefault((unit.passage, unit.position), unit)
            if unit.text.endswith(":"):
                item = next(
                    (u for u in ranked if u.passage == unit.passage and u.lead == unit.position),
                    None,
                )
                if item is not None:
                    chosen.setdefault((item.passage, item.position), item)
        return [chosen[k] for k in sorted(chosen)]


_SENTENCE_FINAL = (".", "!", "?", "؟", "…")


def _units(passage: int, text: str) -> list[_Unit]:
    """Sentences of a passage in order. Lines after one ending in a colon
    are list items until a line ends like a sentence; an item is matched on
    its own words plus those of the line that introduces it."""
    units: list[_Unit] = []
    lead: _Unit | None = None
    lead_terms: frozenset[str] = frozenset()
    for line in text.split("\n"):
        stripped = line.strip()
        if lead is not None and stripped.endswith(_SENTENCE_FINAL):
            lead = None
        for sentence in split_sentences(line):
            vocabulary = frozenset(terms(sentence))
            if lead is not None:
                vocabulary |= lead_terms
            units.append(
                _Unit(passage, len(units), sentence, vocabulary, lead.position if lead else None)
            )
        if stripped.endswith(":") and units:
            lead, lead_terms = units[-1], frozenset(terms(line))
    return units


def _has(group: tuple[str, ...], vocabulary: frozenset[str]) -> bool:
    return any(t in vocabulary for t in group)
