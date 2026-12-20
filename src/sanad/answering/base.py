"""The answerer protocol and the citation contract every answerer follows.

Passages are numbered from 1 in retrieval order and answers cite them inline
as [n]. Whatever produced the answer, `check_citations` is the single place
that decides which citations are real.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

AnswerLanguage = Literal["ar", "en"]

DECLINE_MESSAGES: dict[AnswerLanguage, str] = {
    "en": "I could not find an answer to this in the uploaded documents.",
    "ar": "لم أجد إجابة عن هذا السؤال في المستندات المرفوعة.",
}


@dataclass(frozen=True, slots=True)
class Passage:
    number: int
    text: str
    filename: str
    section: str | None
    page_start: int
    page_end: int
    lang: str

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"


class AnswerRefused(Exception):
    """The model declined to answer on policy grounds (stop_reason=refusal)."""


class Answerer(Protocol):
    name: str

    def stream(
        self, question: str, passages: Sequence[Passage], language: AnswerLanguage
    ) -> Iterator[str]:
        """Yield the answer text incrementally, citing passages as [n]."""
        ...


def is_decline(text: str, language: AnswerLanguage) -> bool:
    """True if the answer is the agreed "not in the documents" sentence,
    allowing for whitespace and a missing final full stop."""
    expected = DECLINE_MESSAGES[language].rstrip(".")
    return text.strip().rstrip(".").strip() == expected


_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUMBER = r"[0-9٠-٩۰-۹]+"
_CITATION = re.compile(rf"\[\s*({_NUMBER}(?:\s*[,،]\s*{_NUMBER})*)\s*\]")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([.,،؛؟!?:;])")
_DOUBLE_SPACE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True, slots=True)
class CitationCheck:
    text: str
    """The answer with citations normalised to [n] and unknown ones removed."""
    cited: list[int]
    """Valid passage numbers in order of first appearance."""
    unknown: list[int]
    """Numbers cited that do not correspond to any passage."""


def check_citations(text: str, passage_count: int) -> CitationCheck:
    """Validate inline citations against the passages that were provided.

    Accepts the forms models actually produce: [2], [1, 3], [1، 3] and Arabic-
    Indic digits ([٢]). Valid citations are rewritten as [n][m] with ASCII
    digits so clients can parse one format; citations to passages that were
    never provided are removed from the text and reported.
    """
    cited: list[int] = []
    unknown: list[int] = []

    def replace(match: re.Match[str]) -> str:
        numbers = [int(n.translate(_DIGITS)) for n in re.split(r"\s*[,،]\s*", match.group(1))]
        kept = []
        for n in numbers:
            if 1 <= n <= passage_count:
                kept.append(n)
                if n not in cited:
                    cited.append(n)
            elif n not in unknown:
                unknown.append(n)
        return "".join(f"[{n}]" for n in dict.fromkeys(kept))

    cleaned = _CITATION.sub(replace, text)
    if unknown:
        cleaned = _DOUBLE_SPACE.sub(" ", _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)).strip()
    return CitationCheck(text=cleaned, cited=cited, unknown=unknown)
