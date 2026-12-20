import pytest

from sanad.text import arabic
from sanad.text.analysis import (
    analyze,
    answer_language,
    detect_language,
    heading,
    normalize,
    split_blocks,
    split_long,
    split_sentences,
    terms,
)


class TestNormalize:
    def test_strips_tashkeel_and_tatweel(self) -> None:
        assert normalize("الْمُوَظَّفِينَ") == "الموظفين"
        assert normalize("المـــوظفين") == "الموظفين"

    def test_dagger_alef_is_removed(self) -> None:
        assert normalize("هٰذا") == "هذا"

    def test_alef_variants_fold_to_bare_alef(self) -> None:
        assert {normalize(w) for w in ("أحمد", "إحمد", "آحمد", "ٱحمد", "احمد")} == {"احمد"}

    def test_hamza_seat_variants_meet(self) -> None:
        assert normalize("مسؤول") == normalize("مسئول")

    def test_alef_maqsura_and_ta_marbuta(self) -> None:
        assert normalize("مستشفى") == "مستشفي"
        assert normalize("سياسة") == "سياسه"

    def test_presentation_forms_from_pdfs_are_decomposed(self) -> None:
        # U+FE8D... is how many PDF text layers encode "الموظفين".
        assert normalize("ﺍﻟﻤﻮﻇﻔﻴﻦ") == "الموظفين"
        assert normalize("ﻻ") == "لا"

    def test_eastern_digits_become_ascii(self) -> None:
        assert normalize("٢١ يوماً و۳۰ ساعة") == "21 يوما و30 ساعه"

    def test_latin_is_casefolded(self) -> None:
        assert normalize("Per DIEM") == "per diem"

    def test_persian_code_points_fold_to_arabic(self) -> None:
        assert normalize("کتاب یک") == "كتاب يك"


class TestStemming:
    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("الموظفين", "موظف"),
            ("للموظفين", "موظف"),
            ("والموظفون", "موظف"),
            ("موظفة", "موظف"),
            ("الموظفات", "موظف"),
            ("بالسيارة", "سيار"),
            ("كالعادة", "عاد"),
            ("إجازتها", "اجاز"),
            ("الإجازات", "اجاز"),
            ("سياراتها", "سيار"),
            ("الحياة", "حيا"),
            ("حياتها", "حيا"),
            ("سنوياً", "سنوي"),
            ("السنوية", "سنوي"),
            ("سنوي", "سنوي"),
            ("الأيام", "يوم"),
            ("يوماً", "يوم"),
        ],
    )
    def test_light_stem(self, word: str, expected: str) -> None:
        assert arabic.stem(normalize(word)) == expected

    @pytest.mark.parametrize("word", ["كتاب", "بنك", "لغة", "وقت", "بيت"])
    def test_does_not_strip_letters_that_belong_to_the_root(self, word: str) -> None:
        folded = normalize(word)
        assert arabic.stem(folded) == folded

    def test_ambiguous_waw_yields_both_readings(self) -> None:
        # و in وظيفة is a root letter; in وموظف it is "and".
        assert "وظيف" in arabic.stem_variants(normalize("وظيفة"))
        assert "موظف" in arabic.stem_variants(normalize("وموظف"))

    def test_waw_before_article_is_always_a_conjunction(self) -> None:
        assert arabic.stem_variants(normalize("والوظيفة")) == ("وظيف",)

    def test_definite_and_indefinite_forms_share_a_term(self) -> None:
        a = set(terms("وظيفة"))
        b = set(terms("الوظيفة"))
        assert a & b

    def test_final_ya_yields_nisba_and_possessive_readings(self) -> None:
        assert arabic.stem_variants(normalize("راتبي")) == ("راتبي", "راتب")
        assert arabic.stem_variants(normalize("إجازتي")) == ("اجازتي", "اجاز")
        # Short nisba adjectives keep a single reading.
        assert arabic.stem_variants(normalize("سنوي")) == ("سنوي",)

    def test_bare_preposition_yields_a_second_reading(self) -> None:
        assert arabic.stem_variants(normalize("بأجر")) == ("باجر", "اجر")
        assert "مره" in arabic.stem_variants(normalize("لمرة"))
        assert "اجر" in arabic.stem_variants(normalize("وبأجر"))
        # The literal reading comes first, so root-initial ك keeps its stem.
        assert arabic.stem(normalize("كتاب")) == "كتاب"
        # بال is the article path, not a bare preposition.
        assert arabic.stem_variants(normalize("بالأجر")) == ("اجر",)

    def test_attached_object_pronoun(self) -> None:
        assert arabic.stem(normalize("يمكنني")) == "يمكن"

    def test_short_stem_before_pronoun_keeps_both_ta_readings(self) -> None:
        # مدتها = مدة + ها; وقتها = وقت + ها. Both must still meet their base form.
        assert normalize("مدة") in arabic.stem_variants(normalize("مدتها"))
        assert "وقت" in arabic.stem_variants(normalize("وقتها"))

    def test_short_words_are_left_alone(self) -> None:
        assert arabic.stem_variants("حق") == ("حق",)


class TestAnalyze:
    def test_drops_stopwords_in_both_languages(self) -> None:
        assert analyze("ما هي مدة الإجازة في الشركة") == [("مده",), ("اجاز",), ("شرك",)]
        assert analyze("What is the duration of the leave") == [("duration",), ("leave",)]

    def test_stopword_with_attached_conjunction(self) -> None:
        assert analyze("وفي الشركة") == [("شرك",)]

    def test_mixed_language_text_is_tokenised_per_script(self) -> None:
        assert terms("سياسة remote work للموظفين") == ["سياس", "remote", "work", "موظف"]

    def test_english_plurals(self) -> None:
        assert terms("policies hotels receipts") == ["policy", "hotel", "receipt"]

    def test_numbers_survive_in_any_script(self) -> None:
        assert "21" in terms("٢١ يوماً")
        assert "21" in terms("21 days")

    def test_digits_glued_to_words_are_separate_terms(self) -> None:
        assert terms("يوماً21 HR12") == ["يوم", "21", "hr", "12"]

    def test_latin_glued_to_arabic_is_a_separate_term(self) -> None:
        assert terms("ويُمنعVPN الإدارةWorkday") == ["ويمنع", "يمنع", "vpn", "ادار", "workday"]

    def test_empty_and_punctuation_only(self) -> None:
        assert analyze("") == []
        assert analyze("؟؟ ، !!") == []


class TestLanguage:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("كم عدد أيام الإجازة السنوية؟", "ar"),
            ("How many days of annual leave?", "en"),
            ("ما هي سياسة الـ remote work؟", "mixed"),
            ("2026-01-01", "und"),
        ],
    )
    def test_detect(self, text: str, expected: str) -> None:
        assert detect_language(text) == expected

    def test_arabic_question_with_english_terms_is_answered_in_arabic(self) -> None:
        assert answer_language("ما هي سياسة الـ remote work؟") == "ar"
        assert answer_language("What is the عيد leave?") == "en"
        assert answer_language("123") == "en"


class TestSegmentation:
    def test_arabic_question_mark_ends_a_sentence_but_comma_does_not(self) -> None:
        assert split_sentences("هل يحق لي إجازة؟ نعم، يحق لك ذلك. شكراً") == [
            "هل يحق لي إجازة؟",
            "نعم، يحق لك ذلك.",
            "شكراً",
        ]

    def test_abbreviations_and_decimals(self) -> None:
        text = "Rates are approx. 3.5 percent, e.g. the base. Dr. Lee approves. Done!"
        assert split_sentences(text) == [
            "Rates are approx. 3.5 percent, e.g. the base.",
            "Dr. Lee approves.",
            "Done!",
        ]

    def test_closing_quotes_stay_with_their_sentence(self) -> None:
        assert split_sentences('He wrote "approved." Then left.') == [
            'He wrote "approved."',
            "Then left.",
        ]

    def test_mixed_language_paragraph(self) -> None:
        text = "The form is called نموذج الإجازة. يجب تقديمه قبل أسبوعين. Submit it online."
        assert split_sentences(text) == [
            "The form is called نموذج الإجازة.",
            "يجب تقديمه قبل أسبوعين.",
            "Submit it online.",
        ]

    def test_blocks_join_soft_wraps_and_keep_list_items(self) -> None:
        text = (
            "# Leave\nEmployees may take\nleave twice.\n- first item\n- ثاني بند\n\n## Sick\nText."
        )
        assert split_blocks(text) == [
            "# Leave",
            "Employees may take leave twice.",
            "first item",
            "ثاني بند",
            "## Sick",
            "Text.",
        ]

    def test_heading(self) -> None:
        assert heading("## سياسة السفر") == (2, "سياسة السفر")
        assert heading("Not a heading") is None

    def test_long_sentences_split_at_semicolons_then_commas(self) -> None:
        sentence = "a b c؛ d e f، g h i j k l m"
        assert split_long(sentence, 4) == ["a b c؛", "d e f،", "g h i j", "k l m"]

    def test_short_sentence_untouched(self) -> None:
        assert split_long("one two", 5) == ["one two"]
