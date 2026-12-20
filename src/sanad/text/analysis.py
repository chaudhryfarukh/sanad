"""Normalisation, tokenisation, language detection and segmentation.

Arabic and Latin-script text are handled per token, not per document, so a
paragraph that mixes both (common in Gulf corporate writing) is indexed
correctly without any document-level language decision.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from sanad.text import arabic

Language = Literal["ar", "en", "mixed", "und"]

_ARABIC_LETTERS = "\u0620-\u064a\u0671-\u06d3\u06fa-\u06fc\u0750-\u077f\u08a0-\u08c9"
_ARABIC_LETTER = re.compile(f"[{_ARABIC_LETTERS}]")
_LATIN_LETTER = re.compile("[A-Za-z\u00c0-\u024f]")
# Arabic letters, other letters and digits form separate tokens. PDF extraction
# glues a number or a Latin word to the neighbouring Arabic word ("يوماً21",
# "ويُمنعVPN") when it reorders bidi runs, and no real word mixes the scripts.
_TOKEN = re.compile(rf"[{_ARABIC_LETTERS}]+|[^\W\d_{_ARABIC_LETTERS}]+|\d+")
_ARABIC_TOKEN = re.compile("^[\u0621-\u064a]+$")

_EN_STOPWORDS = frozenset(
    """
    a an the of to in on for is are was were be been being by with as at from that this
    these those it its or and if do does did can how what when where which who whom why
    i we you my our your me us there their they them he she his her not no will would
    should could may might have has had any all about into than then so such much many
    also just only own same some other each both more most very am get got must
    """.split()
)


def normalize(text: str) -> str:
    """Fold text for matching: NFKC, case-folding and Arabic orthography."""
    return arabic.fold(unicodedata.normalize("NFKC", text).casefold())


def _stem_latin(word: str) -> str:
    # Harman's S-stemmer: conservative, and the plural is most of what matters
    # for matching English policy text.
    if len(word) > 4 and word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def analyze(text: str) -> list[tuple[str, ...]]:
    """Index terms for each content token, as a tuple of alternative readings.

    Most tokens have one reading. Arabic words starting with و/ف may have two
    (see `arabic.stem_variants`); callers that score per token should count a
    token as matched when any of its readings matches.
    """
    groups: list[tuple[str, ...]] = []
    for token in _TOKEN.findall(normalize(text)):
        if _ARABIC_TOKEN.match(token):
            if arabic.is_stopword(token):
                continue
            groups.append(arabic.stem_variants(token))
        elif token.isascii() and token.isalpha():
            if token in _EN_STOPWORDS or len(token) < 2:
                continue
            groups.append((_stem_latin(token),))
        else:
            groups.append((token,))
    return groups


def terms(text: str) -> list[str]:
    """All index terms of `text`, alternative readings included."""
    return [term for group in analyze(text) for term in group]


def detect_language(text: str) -> Language:
    """Classify text by script: Arabic, Latin (assumed English), or mixed.

    This is a script detector, not a language identifier. It is all we need to
    pick an answer language and a text direction, and it never fails on short
    inputs the way statistical identifiers do.
    """
    ar = len(_ARABIC_LETTER.findall(text))
    latin = len(_LATIN_LETTER.findall(text))
    if ar + latin == 0:
        return "und"
    share = ar / (ar + latin)
    if share >= 0.7:
        return "ar"
    if share <= 0.3:
        return "en"
    return "mixed"


def answer_language(question: str) -> Literal["ar", "en"]:
    """Language to answer in. An Arabic question that borrows English terms
    ("ما هي سياسة الـ remote work؟") is still an Arabic question."""
    return "en" if detect_language(question) in ("en", "und") else "ar"


# Sentence segmentation ---------------------------------------------------

_LIST_MARKER = re.compile(r"^\s*(?:[-*+•▪◦]|\d{1,3}[.)]|[a-z][.)])\s+", re.IGNORECASE)
_HEADING = re.compile(r"^\s*(#{1,6})\s+(.*?)\s*#*\s*$")
_BLANK_LINE = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"[.!?؟…۔]+[\"'”’»)\]]*(?=\s|$)")
_ABBREVIATIONS = frozenset(
    "e.g i.e etc vs mr mrs ms dr prof no nos approx fig dept est st inc ltd co jr sr".split()
)


def split_blocks(text: str) -> list[str]:
    """Split page text into paragraphs, list items and headings.

    Blank lines separate paragraphs. A single newline is a soft wrap (PDF and
    plain-text exports break lines mid-sentence) unless the next line starts a
    list item or a heading.
    """
    blocks: list[str] = []
    for paragraph in _BLANK_LINE.split(text.replace("\r\n", "\n").replace("\r", "\n")):
        current: list[str] = []
        for line in paragraph.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            if _HEADING.match(stripped) or _LIST_MARKER.match(stripped):
                if current:
                    blocks.append(" ".join(current))
                current = [stripped]
                if _HEADING.match(stripped):
                    blocks.append(stripped)
                    current = []
            else:
                current.append(stripped)
        if current:
            blocks.append(" ".join(current))
    return [_LIST_MARKER.sub("", b, count=1) if not _HEADING.match(b) else b for b in blocks]


def heading(block: str) -> tuple[int, str] | None:
    """Level and text of a Markdown-style heading block, else None."""
    match = _HEADING.match(block)
    if not match or not match.group(2):
        return None
    return len(match.group(1)), match.group(2)


def split_sentences(block: str) -> list[str]:
    """Split a block into sentences on . ! ? ؟ … and the Urdu full stop.

    The Arabic comma (،) and semicolon (؛) do not end sentences; they are used
    as fallback split points for over-long sentences by the chunker.
    """
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(block):
        candidate = block[start : match.end()].strip()
        following = block[match.end() :].lstrip()[:1]
        # "e.g. the", "approx. 3" and "U.S. policy" are not sentence ends.
        if _is_abbreviation(candidate) or (following.isascii() and following.islower()):
            continue
        if candidate:
            sentences.append(candidate)
        start = match.end()
    tail = block[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _is_abbreviation(candidate: str) -> bool:
    if not candidate.endswith("."):
        return False
    last = candidate.rsplit(maxsplit=1)[-1].rstrip(".").casefold()
    return last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha() and last.isascii())


_CLAUSE_BREAK = re.compile(r"(?<=[;؛])\s+")
_PHRASE_BREAK = re.compile(r"(?<=[,،])\s+")


def split_long(sentence: str, max_words: int) -> list[str]:
    """Break a sentence longer than `max_words` at the gentlest boundary that
    works: semicolons first, then commas, then a hard cut on whitespace."""
    if len(sentence.split()) <= max_words:
        return [sentence]
    for pattern in (_CLAUSE_BREAK, _PHRASE_BREAK):
        parts = [p for p in pattern.split(sentence) if p.strip()]
        if len(parts) > 1:
            return _pack(parts, max_words)
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _pack(parts: list[str], max_words: int) -> list[str]:
    out: list[str] = []
    current: list[str] = []
    count = 0
    for part in parts:
        n = len(part.split())
        if current and count + n > max_words:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(part)
        count += n
    if current:
        out.append(" ".join(current))
    return [piece for chunk in out for piece in split_long(chunk, max_words)]
