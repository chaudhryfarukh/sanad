"""Put right-to-left text extracted from PDFs back into reading order.

A PDF records where glyphs are drawn, not the order they are read in. pypdf
reverses every right-to-left run on the assumption that the run was drawn
left to right, and leaves the order of runs alone. Arabic text comes out
wrong in one of two ways, depending on how the producer wrote the page:

- Drawn in visual order (Chromium, and most producers that lay out text
  themselves): each run reads correctly, but a line that mixes Arabic with
  numbers or Latin words has its runs in reverse order, so "قدره 1500 ريال"
  becomes "ريال1500 قدره".
- Stored in logical order: every Arabic run is reversed letter by letter,
  "ةسايس" for "سياسة", while the runs themselves are in order.

Each page is checked for the pattern that gives one of these away and, if
found, its right-to-left lines are repaired. The check runs on whole pages
because producers are consistent and single lines are too short to judge.
The text must not be NFKC-normalised yet: a lam-alef ligature is one code
point before normalisation and two after, and reversing the pair would
swap its letters.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic letters, including the presentation forms PDF text layers often use.
_ARABIC = "\u0620-\u064a\u0671-\u06d3\ufb50-\ufdff\ufe70-\ufefc"
_ARABIC_LETTER = re.compile(f"[{_ARABIC}]")
_LATIN_LETTER = re.compile("[A-Za-z\u00c0-\u024f]")
# A left-to-right run: Latin letters and digits, with the punctuation and
# spaces that sit between them ("HR-POL-007", "1.4", "Microsoft Teams").
_LTR_RUN = re.compile(
    r"[A-Za-z0-9\u00c0-\u024f](?:[A-Za-z0-9\u00c0-\u024f .,:/\-+%&@_']*[A-Za-z0-9\u00c0-\u024f%])?"
)
_ARABIC_WORD = re.compile(f"[{_ARABIC}\u064b-\u065f\u0670]+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,،؛:!?؟)\]])")
_SPACES = re.compile(r"\s{2,}")
_GLUE = frozenset(".،,؛:")


def repair(page_text: str) -> str:
    """Repair the right-to-left lines of one page of pypdf output."""
    lines = page_text.split("\n")
    rtl = [line for line in lines if _is_rtl(line)]
    if not rtl:
        return page_text
    if _letters_reversed(rtl):
        fix = _unreverse_letters
    elif _runs_reversed(rtl):
        fix = _reverse_runs
    else:
        return page_text
    return "\n".join(fix(line) if _is_rtl(line) else line for line in lines)


def _is_rtl(line: str) -> bool:
    return len(_ARABIC_LETTER.findall(line)) > len(_LATIN_LETTER.findall(line))


def _letters_reversed(lines: list[str]) -> bool:
    """Arabic words never start with ة or ى, and the article ال starts words
    rather than ending them; reversed text shows the mirror image."""
    reversed_signs = logical_signs = 0
    for line in lines:
        for word in _ARABIC_WORD.findall(unicodedata.normalize("NFKC", line)):
            if len(word) < 3:
                continue
            reversed_signs += (word[0] in "ةى") + (len(word) > 3 and word.endswith("لا"))
            logical_signs += (word[-1] in "ةى") + (len(word) > 3 and word.startswith("ال"))
    return reversed_signs >= 2 and reversed_signs > logical_signs


def _runs_reversed(lines: list[str]) -> bool:
    """In correctly ordered text a number or Latin word inside Arabic is
    preceded by a space. When the runs are reversed, the space ends up after
    it and the run is glued to the end of the previous Arabic run instead
    ("الإدارةWorkday ", "من1.4 ")."""
    glued = spaced = 0
    for line in lines:
        for match in _LTR_RUN.finditer(line):
            if match.start() == 0:
                continue
            before = line[match.start() - 1]
            if before.isspace():
                spaced += 1
            elif before in _GLUE or _ARABIC_LETTER.match(before):
                glued += 1
    return glued > spaced


def _runs(line: str) -> list[tuple[str, bool]]:
    """The line split into (text, is_left_to_right) runs."""
    runs: list[tuple[str, bool]] = []
    position = 0
    for match in _LTR_RUN.finditer(line):
        if match.start() > position:
            runs.append((line[position : match.start()], False))
        runs.append((match.group(), True))
        position = match.end()
    if position < len(line):
        runs.append((line[position:], False))
    return runs


def _join(pieces: list[str]) -> str:
    text = " ".join(p.strip() for p in pieces if p.strip())
    return _SPACES.sub(" ", _SPACE_BEFORE_PUNCT.sub(r"\1", text))


def _reverse_runs(line: str) -> str:
    return _join([text for text, _ in reversed(_runs(line))])


def _unreverse_letters(line: str) -> str:
    return _join([text if ltr else _reverse_graphemes(text) for text, ltr in _runs(line)])


def _reverse_graphemes(text: str) -> str:
    """Reverse text while keeping each combining mark after its letter."""
    clusters: list[str] = []
    for ch in text:
        if clusters and unicodedata.combining(ch):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return "".join(reversed(clusters))
