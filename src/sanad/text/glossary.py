"""Cross-lingual query expansion from a bilingual term list.

The offline embedder shares no features between Arabic and English, so a
question in one language cannot find a passage in the other. A glossary of
the vocabulary policies actually use closes most of that gap without a model:
each query token gets its translations as extra alternative readings.

Translations join the token's group of readings rather than being appended
as new tokens. BM25 scores a group by its best reading and the evidence
score counts a group once, so "leave" matching both "leave" and "إجازة"
counts as one matched word, and a question made of one translatable generic
word plus words the corpus lacks still looks weakly supported.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from sanad.text.analysis import analyze

Entry = tuple[Sequence[str], Sequence[str]]


@dataclass(frozen=True, slots=True)
class Expansion:
    groups: list[tuple[str, ...]]
    """The query's term groups with translations added as readings."""
    translations: list[str]
    """The translations as written in the glossary, in query order."""


class Glossary:
    def __init__(self, entries: Iterable[Entry]) -> None:
        self._translations: dict[str, dict[str, None]] = {}
        self._terms: dict[str, tuple[str, ...]] = {}
        for english, arabic in entries:
            self._link(english, arabic)
            self._link(arabic, english)

    def __len__(self) -> int:
        return len(self._translations)

    @classmethod
    def parse(cls, text: str) -> Glossary:
        """Read `english, synonyms = arabic, synonyms` lines; # starts a comment."""
        entries: list[Entry] = []
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            left, sep, right = line.partition("=")
            english = [w.strip() for w in left.split(",") if w.strip()]
            arabic = [w.strip() for w in right.split(",") if w.strip()]
            if not sep or not english or not arabic:
                raise ValueError(f"glossary line {number}: expected 'english = arabic'")
            entries.append((english, arabic))
        return cls(entries)

    @classmethod
    def load(cls, *extra: Path) -> Glossary:
        """The built-in glossary, followed by any extra files."""
        texts = [resources.files("sanad.text").joinpath("glossary.txt").read_text("utf-8")]
        texts += [path.read_text(encoding="utf-8") for path in extra]
        return cls.parse("\n".join(texts))

    def _link(self, sources: Sequence[str], targets: Sequence[str]) -> None:
        for target in targets:
            groups = analyze(target)
            # A phrase's words are not translations of the source word on
            # their own: "overtime = عمل إضافي" must not let "overtime" match
            # every passage about work. Phrases only reach the embedder.
            self._terms.setdefault(target, groups[0] if len(groups) == 1 else ())
        for source in sources:
            groups = analyze(source)
            # Only single words are looked up; matching a phrase would need
            # the query's word order.
            if len(groups) != 1:
                continue
            for term in groups[0]:
                bucket = self._translations.setdefault(term, {})
                bucket.update(dict.fromkeys(targets))

    def expand(self, query: str) -> Expansion:
        groups: list[tuple[str, ...]] = []
        translations: dict[str, None] = {}
        used: set[str] = set()
        for group in analyze(query):
            found = dict.fromkeys(w for term in group for w in self._translations.get(term, ()))
            translations.update(found)
            # A translation stands in for one query word. "حاسوب محمول" is
            # two words for one "laptop", which must not be credited twice.
            extra = [t for word in found for t in self._terms[word] if t not in used]
            used.update(extra)
            groups.append(tuple(dict.fromkeys((*group, *extra))))
        return Expansion(groups, list(translations))
