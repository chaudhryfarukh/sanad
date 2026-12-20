"""Question answering: retrieve, decide whether to answer, generate, verify."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Literal

from sanad.answering.base import (
    DECLINE_MESSAGES,
    Answerer,
    AnswerLanguage,
    AnswerRefused,
    Passage,
    check_citations,
    is_decline,
)
from sanad.corpus import Corpus, Hit
from sanad.text.analysis import answer_language

log = logging.getLogger(__name__)

DeclineReason = Literal["weak_evidence", "not_in_sources", "refused"]


@dataclass(frozen=True, slots=True)
class Source:
    number: int
    hit: Hit
    cited: bool = False


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    language: AnswerLanguage
    text: str
    sources: list[Source]
    answerer: str
    declined: bool = False
    decline_reason: DeclineReason | None = None
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, int] = field(default_factory=dict)

    @property
    def citations(self) -> list[Source]:
        return [s for s in self.sources if s.cited]


@dataclass(frozen=True, slots=True)
class SourcesEvent:
    sources: list[Source]


@dataclass(frozen=True, slots=True)
class TokenEvent:
    text: str


@dataclass(frozen=True, slots=True)
class DoneEvent:
    answer: Answer


Event = SourcesEvent | TokenEvent | DoneEvent


def ask_stream(
    corpus: Corpus,
    answerer: Answerer,
    question: str,
    *,
    top_k: int = 5,
    min_evidence: float = 0.4,
) -> Iterator[Event]:
    """Answer `question`, yielding retrieved sources, then answer tokens, then
    the verified answer.

    The final `DoneEvent` is authoritative: its text has citations normalised
    and invalid ones removed, and if the answer was declined it replaces
    anything streamed before (a refusal can arrive after partial output).
    """
    started = time.perf_counter()
    language = answer_language(question)
    hits = corpus.search(question, k=top_k)
    sources = [Source(number, hit) for number, hit in enumerate(hits, start=1)]
    retrieved = time.perf_counter()
    yield SourcesEvent(sources)

    def finish(answer: Answer) -> DoneEvent:
        answer = replace(
            answer,
            timings_ms={
                "retrieval": round((retrieved - started) * 1000),
                "total": round((time.perf_counter() - started) * 1000),
            },
        )
        log.info(
            "answered question",
            extra={
                # The question itself is not logged: HR questions are personal.
                "question_chars": len(question),
                "language": language,
                "sources": len(sources),
                "cited": len(answer.citations),
                "declined": answer.decline_reason,
                "answerer": answerer.name,
                "ms": answer.timings_ms["total"],
            },
        )
        return DoneEvent(answer)

    def decline(reason: DeclineReason) -> Answer:
        return Answer(
            question=question,
            language=language,
            text=DECLINE_MESSAGES[language],
            sources=sources,
            answerer=answerer.name,
            declined=True,
            decline_reason=reason,
        )

    evidence = max((h.evidence for h in hits), default=0.0)
    if evidence < min_evidence:
        # Cheaper and more honest than asking a model to answer from noise.
        yield TokenEvent(DECLINE_MESSAGES[language])
        yield finish(decline("weak_evidence"))
        return

    passages = [
        Passage(
            number=s.number,
            text=s.hit.chunk.text,
            filename=s.hit.chunk.filename,
            section=s.hit.chunk.section,
            page_start=s.hit.chunk.page_start,
            page_end=s.hit.chunk.page_end,
            lang=s.hit.chunk.lang,
        )
        for s in sources
    ]
    pieces: list[str] = []
    try:
        for piece in answerer.stream(question, passages, language):
            pieces.append(piece)
            yield TokenEvent(piece)
    except AnswerRefused:
        yield finish(decline("refused"))
        return

    raw = "".join(pieces)
    if is_decline(raw, language):
        yield finish(decline("not_in_sources"))
        return

    check = check_citations(raw, len(passages))
    warnings = []
    if check.unknown:
        listed = ", ".join(str(n) for n in check.unknown)
        warnings.append(f"removed citations to sources that were not provided: {listed}")
    if not check.cited:
        warnings.append("the answer cites no sources; verify it against the documents")
    cited = set(check.cited)
    yield finish(
        Answer(
            question=question,
            language=language,
            text=check.text,
            sources=[Source(s.number, s.hit, s.number in cited) for s in sources],
            answerer=answerer.name,
            warnings=warnings,
        )
    )


def ask(
    corpus: Corpus,
    answerer: Answerer,
    question: str,
    *,
    top_k: int = 5,
    min_evidence: float = 0.4,
) -> Answer:
    """Non-streaming form of `ask_stream`."""
    for event in ask_stream(corpus, answerer, question, top_k=top_k, min_evidence=min_evidence):
        if isinstance(event, DoneEvent):
            return event.answer
    raise AssertionError("ask_stream ended without a DoneEvent")
