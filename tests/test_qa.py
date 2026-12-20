from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from sanad.answering.base import DECLINE_MESSAGES, AnswerLanguage, AnswerRefused, Passage
from sanad.answering.extractive import ExtractiveAnswerer
from sanad.corpus import Corpus
from sanad.embeddings import HashingEmbedder
from sanad.qa import DoneEvent, SourcesEvent, TokenEvent, ask, ask_stream


class Scripted:
    """An answerer that replays fixed output and records what it was given."""

    name = "scripted"

    def __init__(self, *pieces: str, refuse: bool = False) -> None:
        self.pieces = pieces
        self.refuse = refuse
        self.calls: list[tuple[str, list[Passage], AnswerLanguage]] = []

    def stream(
        self, question: str, passages: Sequence[Passage], language: AnswerLanguage
    ) -> Iterator[str]:
        self.calls.append((question, list(passages), language))
        yield from self.pieces
        if self.refuse:
            raise AnswerRefused


@pytest.fixture
def corpus(tmp_path: Path, leave_policy_md: bytes) -> Iterator[Corpus]:
    c = Corpus(tmp_path, HashingEmbedder(dim=512))
    c.add("leave.md", leave_policy_md)
    yield c
    c.close()


def test_weak_evidence_declines_without_calling_the_answerer(corpus: Corpus) -> None:
    answerer = Scripted("should not be used")
    answer = ask(corpus, answerer, "What is the dress code for the Berlin office?")
    assert answer.declined
    assert answer.decline_reason == "weak_evidence"
    assert answer.text == DECLINE_MESSAGES["en"]
    assert answerer.calls == []


def test_decline_is_in_the_language_of_the_question(corpus: Corpus) -> None:
    answer = ask(corpus, Scripted(), "ما هي سياسة اللباس في مكتب برلين؟", min_evidence=0.99)
    assert answer.text == DECLINE_MESSAGES["ar"]


def test_answerer_gets_numbered_passages_and_the_question_language(corpus: Corpus) -> None:
    answerer = Scripted("٢١ يوماً [1].")
    answer = ask(corpus, answerer, "كم مدة الإجازة السنوية؟", top_k=3)
    _, passages, language = answerer.calls[0]
    assert language == "ar"
    assert [p.number for p in passages] == [1, 2, 3][: len(passages)]
    assert "٢١" in passages[0].text
    assert answer.text == "٢١ يوماً [1]."
    assert [s.number for s in answer.citations] == [1]
    assert answer.warnings == []


def test_citations_to_unknown_sources_are_stripped_with_a_warning(corpus: Corpus) -> None:
    scripted = Scripted("Two days a week [1]. Fridays too [9].")
    answer = ask(corpus, scripted, "Can employees work remotely?", top_k=2)
    assert answer.text == "Two days a week [1]. Fridays too."
    assert answer.warnings == ["removed citations to sources that were not provided: 9"]
    assert [s.number for s in answer.citations] == [1]


def test_uncited_answer_is_flagged(corpus: Corpus) -> None:
    answer = ask(corpus, Scripted("Two days a week."), "Can employees work remotely?")
    assert not answer.declined
    assert answer.citations == []
    assert answer.warnings == ["the answer cites no sources; verify it against the documents"]


def test_model_decline_is_recognised(corpus: Corpus) -> None:
    answer = ask(corpus, Scripted(DECLINE_MESSAGES["en"]), "Can remote work days carry over?")
    assert answer.declined
    assert answer.decline_reason == "not_in_sources"
    assert answer.citations == []


def test_refusal_after_partial_output_declines(corpus: Corpus) -> None:
    scripted = Scripted("Partial ", refuse=True)
    events = list(ask_stream(corpus, scripted, "Can employees work remotely?"))
    assert [type(e) for e in events] == [SourcesEvent, TokenEvent, DoneEvent]
    done = events[-1]
    assert isinstance(done, DoneEvent)
    assert done.answer.decline_reason == "refused"
    assert done.answer.text == DECLINE_MESSAGES["en"]


def test_stream_order_and_timings(corpus: Corpus) -> None:
    events = list(
        ask_stream(corpus, ExtractiveAnswerer(), "How many days can employees work remotely?")
    )
    assert isinstance(events[0], SourcesEvent)
    assert all(isinstance(e, TokenEvent) for e in events[1:-1])
    done = events[-1]
    assert isinstance(done, DoneEvent)
    streamed = "".join(e.text for e in events if isinstance(e, TokenEvent))
    assert streamed == done.answer.text
    assert "two days a week" in done.answer.text
    assert set(done.answer.timings_ms) == {"retrieval", "total"}


def test_empty_corpus_declines(tmp_path: Path) -> None:
    empty = Corpus(tmp_path, HashingEmbedder(dim=64))
    answer = ask(empty, Scripted("x"), "anything at all")
    assert answer.decline_reason == "weak_evidence"
    assert answer.sources == []
