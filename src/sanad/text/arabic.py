"""Arabic orthographic folding and light stemming.

Everything here is for matching, never for display. Stored chunk text keeps the
author's spelling; only the index and the query see the folded form.
"""

from __future__ import annotations

import re

# Harakat, tanween, shadda, sukun, dagger alef and Quranic annotation marks.
# Dropping them is lossy (كَتَبَ vs كُتُب) but queries almost never carry them and
# documents only sometimes do, so keeping them would split the vocabulary.
_DIACRITICS = re.compile(
    "[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)
_TATWEEL = "\u0640"

_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        # A hamza on a waw or ya seat is spelled inconsistently (مسؤول / مسئول).
        # Folding both seats to a bare hamza makes the variants meet; folding to
        # و and ي instead would keep them apart.
        "ؤ": "ء",
        "ئ": "ء",
        "ى": "ي",
        "ة": "ه",
        # Persian code points that leak in from some keyboards and PDF fonts.
        "ی": "ي",
        "ک": "ك",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٫": ".",
        "٬": ",",
    }
)


def fold(text: str) -> str:
    """Remove diacritics and tatweel and collapse common letter variants.

    Expects NFKC input, which has already mapped presentation forms (common in
    text extracted from PDFs) back to base letters.
    """
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    return text.translate(_FOLD)


# Inputs below are folded words. Stems shorter than three letters are never
# produced: most Arabic roots are triliteral, so anything shorter is noise.
_MIN_STEM = 3

# Preposition + article clusters, longest first. Bare ب/ك/ل without the article
# are deliberately not stripped: كتاب, بنك and لغة start with those letters far
# more often than they carry a proclitic.
_ARTICLES = ("بال", "كال", "لل", "ال")
_CONJUNCTIONS = frozenset("وف")
_PREPOSITIONS = frozenset("بلك")
_PRONOUN_SUFFIXES = ("هما", "كما", "ها", "هم", "هن", "كم", "نا", "ني", "ه")
# A final ي is either a nisba ending (سنوي, شهري) or "my" (راتبي, جهازي).
# Documents mostly use the first and questions often the second, so ي is not
# in the list above; longer words get both readings instead (see below).
_INFLECTION_SUFFIXES = ("ات", "ان", "ون", "ين", "ا")


def _strip_article(word: str) -> tuple[str, bool]:
    for prefix in _ARTICLES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 2:
            return word[len(prefix) :], True
    return word, False


def _strip_suffixes(word: str) -> list[str]:
    for suffix in _PRONOUN_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            return _after_pronoun(word[: -len(suffix)])
    return [_strip_inflection(word)]


def _after_pronoun(word: str) -> list[str]:
    # Ta marbuta is written ت once a pronoun attaches (إجازتها). A long -ات is
    # more likely the feminine plural, which the inflection pass handles.
    if word.endswith("ت") and not (word.endswith("ات") and len(word) - 2 >= _MIN_STEM):
        if len(word) - 1 >= _MIN_STEM:
            return [word[:-1]]
        # Too short to tell: مدتها is مدة + ها, وقتها is وقت + ها. Keep both.
        return [word, word[:-1] + "ه"]
    return [_strip_inflection(word)]


def _strip_inflection(word: str) -> str:
    for suffix in _INFLECTION_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            return word[: -len(suffix)]
    return word


# Broken plurals change the word's internal pattern, so no affix stripping can
# reach the singular. A lexicon would; this short list covers the plurals that
# dominate administrative and policy text, mapped to their singular's stem.
_BROKEN_PLURALS = {
    "ايام": "يوم",
    "اشهر": "شهر",
    "شهور": "شهر",
    "اسابيع": "اسبوع",
    "اعوام": "عام",
    "سنين": "سنه",
    "سنوات": "سنه",
    "اطفال": "طفل",
    "اولاد": "ولد",
    "تذاكر": "تذكر",
    "فنادق": "فندق",
    "وثاءق": "وثيق",
    "اوراق": "ورق",
    "قواعد": "قاعد",
    "شروط": "شرط",
    "حقوق": "حق",
    "مدن": "مدين",
    "دول": "دول",
    "رواتب": "راتب",
    "مكاتب": "مكتب",
    "اجهزه": "جهاز",
}


def _suffix_readings(word: str) -> list[str]:
    word, _ = _strip_article(word)
    if word in _BROKEN_PLURALS:
        return [_BROKEN_PLURALS[word]]
    readings = _strip_suffixes(word)
    if word.endswith("ي") and len(word) >= 5:
        readings += _after_pronoun(word[:-1])
    return readings


def stem_variants(word: str) -> tuple[str, ...]:
    """Light stems for a folded Arabic word, one per plausible reading.

    Some affixes are ambiguous without a lexicon. A leading و or ف is the
    conjunction "and"/"so" or the first root letter (وظيفة, فندق); a leading
    ب, ل or ك is a preposition (بأجر "with pay") or a root letter (كتاب); a
    final ي is a nisba ending or the possessive "my". Rather than guess, we
    return every reading, most literal first, and let retrieval match any of
    them. Followed by an article, a leading و/ف can only be a conjunction.
    """
    if len(word) <= _MIN_STEM:
        return (word,)
    prefixes = [word]
    if word[0] in _CONJUNCTIONS:
        rest = word[1:]
        if any(rest.startswith(p) and len(rest) - len(p) >= 2 for p in _ARTICLES):
            prefixes = [rest]
        else:
            prefixes.append(rest)
    for p in list(prefixes):
        # Preposition plus article (بال، لل، كال) is handled as an article.
        if p[0] in _PREPOSITIONS and not p.startswith(_ARTICLES) and len(p) - 1 >= _MIN_STEM:
            prefixes.append(p[1:])
    readings = [r for p in prefixes for r in _suffix_readings(p)]
    return tuple(dict.fromkeys(readings))


def stem(word: str) -> str:
    """The most literal light stem of a folded Arabic word."""
    return stem_variants(word)[0]


_STOPWORDS_RAW = """
في من الى إلى على عن أن إن ان او أو ثم هذا هذه ذلك تلك هؤلاء التي الذي الذين اللذان
اللتان هو هي هم هن انت أنت نحن انا أنا كان كانت يكون تكون كانوا قد لقد لا لم لن ما ماذا
لماذا متى كيف أين اين هل مع كل بعض غير عند عندما حتى إذا اذا كما لكن بل بين فيه فيها
منه منها عليه عليها به بها له لها لهم أي اي أيضا ايضا هناك هنا حيث ضمن خلال حول دون
قبل بعد وقد وهو وهي ولا ولم أم ام إلا الا التى اى كم لي لك
"""

STOPWORDS: frozenset[str] = frozenset(fold(w) for w in _STOPWORDS_RAW.split())


def is_stopword(word: str) -> bool:
    """True for function words, including those carrying a leading conjunction."""
    if word in STOPWORDS:
        return True
    return len(word) > 2 and word[0] in _CONJUNCTIONS and word[1:] in STOPWORDS
