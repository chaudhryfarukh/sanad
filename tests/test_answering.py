from __future__ import annotations

from sanad.answering.base import DECLINE_MESSAGES, Passage, check_citations, is_decline
from sanad.answering.extractive import ExtractiveAnswerer
from sanad.text.glossary import Glossary
from tests.factories import AR_PASSAGE, EN_PASSAGE


class TestCheckCitations:
    def test_valid_citations_are_kept_in_order_of_appearance(self) -> None:
        check = check_citations("A [2]. B [1][2].", 3)
        assert check.cited == [2, 1]
        assert check.unknown == []
        assert check.text == "A [2]. B [1][2]."

    def test_unknown_citations_are_removed_and_reported(self) -> None:
        check = check_citations("Fact one [1]. Fact two [7].", 2)
        assert check.text == "Fact one [1]. Fact two."
        assert check.cited == [1]
        assert check.unknown == [7]

    def test_grouped_and_arabic_indic_forms_are_normalised(self) -> None:
        check = check_citations("نص [١، ٣] ونص [2 , 9]", 3)
        assert check.text == "نص [1][3] ونص [2]"
        assert check.cited == [1, 3, 2]
        assert check.unknown == [9]

    def test_zero_is_not_a_passage(self) -> None:
        assert check_citations("x [0]", 3).unknown == [0]

    def test_brackets_that_are_not_citations_are_left_alone(self) -> None:
        text = "Use form [HR-12] and see [note]."
        assert check_citations(text, 2).text == text

    def test_is_decline_tolerates_whitespace_and_final_stop(self) -> None:
        assert is_decline("  " + DECLINE_MESSAGES["ar"].rstrip(".") + "\n", "ar")
        assert not is_decline(DECLINE_MESSAGES["en"] + " But maybe [1].", "en")


class TestExtractive:
    def _answer(self, question: str, passages: list[Passage], lang: str = "en") -> str:
        return "".join(ExtractiveAnswerer().stream(question, passages, lang))  # type: ignore[arg-type]

    def test_a_glossary_finds_the_sentence_in_the_other_language(self) -> None:
        passage = Passage(
            number=1,
            text=(
                "تسري هذه السياسة على جميع موظفي الشركة. "
                "يجب الاتصال عبر شبكة VPN الخاصة بالشركة عند العمل عن بعد. "
                "يستحق الموظف إجازة سنوية مدتها ٢١ يوماً."
            ),
            filename="policy-ar.md",
            section=None,
            page_start=1,
            page_end=1,
            lang="ar",
        )
        question = "How many days of annual leave do I get?"
        with_glossary = ExtractiveAnswerer(max_sentences=1, glossary=Glossary.load())
        answer = "".join(with_glossary.stream(question, [passage], "en"))
        assert (
            answer
            == "The relevant passage is in Arabic: يستحق الموظف إجازة سنوية مدتها ٢١ يوماً. [1]"
        )
        # Without it nothing overlaps, and the passage's opening is quoted.
        plain = "".join(ExtractiveAnswerer(max_sentences=1).stream(question, [passage], "en"))
        assert "تسري هذه السياسة" in plain

    def test_quotes_the_best_sentence_with_its_citation(self) -> None:
        answer = self._answer(
            "Is business class allowed on long flights?", [AR_PASSAGE, EN_PASSAGE]
        )
        assert answer == "Business class is allowed on flights longer than six hours. [2]"

    def test_arabic_question(self) -> None:
        answer = self._answer("كم مدة الإجازة السنوية؟", [AR_PASSAGE, EN_PASSAGE], "ar")
        assert answer.startswith("يستحق الموظف إجازة سنوية مدتها ٢١ يوماً")
        assert answer.endswith("[1]")

    def test_cross_language_evidence_is_labelled_not_translated(self) -> None:
        # Retrieval found the Arabic passage (as a multilingual embedder would)
        # but nothing overlaps lexically with the English question.
        answer = self._answer("How long is annual leave?", [AR_PASSAGE])
        assert answer.startswith("The relevant passage is in Arabic: يستحق")

    def test_rare_terms_outweigh_repeated_ones(self) -> None:
        passage = Passage(
            number=1,
            text="Book hotels early. Hotels are booked centrally.\nThe Dubai hotel cap is AED 950.",
            filename="travel.md",
            section=None,
            page_start=1,
            page_end=1,
            lang="en",
        )
        answer = "".join(
            ExtractiveAnswerer(max_sentences=1).stream("hotel cap Dubai", [passage], "en")
        )
        assert answer == "The Dubai hotel cap is AED 950. [1]"

    def test_a_list_lead_in_brings_its_matching_item(self) -> None:
        passage = Passage(
            number=1,
            text="The nightly limits are:\nRiyadh: SAR 900\nDubai: AED 950\nOther: USD 250",
            filename="travel.md",
            section=None,
            page_start=1,
            page_end=1,
            lang="en",
        )
        answer = self._answer("What is the nightly limit in Dubai?", [passage])
        assert answer == "The nightly limits are: [1] Dubai: AED 950 [1]"

    def test_a_lead_in_picked_last_still_brings_its_item(self) -> None:
        passages = [
            Passage(
                1, "A nightly limit above the cap needs CFO approval.", "a.md", None, 1, 1, "en"
            ),
            Passage(
                2,
                "The nightly limits are:\nRiyadh: SAR 900\nDubai: AED 950",
                "b.md",
                None,
                1,
                1,
                "en",
            ),
        ]
        answer = self._answer("What is the nightly limit in Dubai?", passages)
        assert answer.endswith("The nightly limits are: [2] Dubai: AED 950 [2]")

    def test_list_items_are_read_with_their_lead_in(self) -> None:
        # The Dubai line shares only "Dubai" with the question; its lead-in
        # supplies "hotel" and "limit".
        passage = Passage(
            number=1,
            text=(
                "Book hotels through the desk. The nightly limits are:\n"
                "Riyadh: SAR 900\nDubai: AED 950\n"
                "A stay above the limit needs approval."
            ),
            filename="travel.md",
            section=None,
            page_start=1,
            page_end=1,
            lang="en",
        )
        answer = self._answer("What is the hotel limit in Dubai?", [passage])
        assert answer == "The nightly limits are: [1] Dubai: AED 950 [1]"

    def test_declines_without_passages(self) -> None:
        assert self._answer("anything", []) == DECLINE_MESSAGES["en"]
