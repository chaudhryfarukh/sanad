import pytest

from sanad.ingest import bidi


class TestReversedRuns:
    """Lines as pypdf extracts them from a PDF drawn in visual order."""

    def test_runs_of_mixed_lines_are_put_back_in_order(self) -> None:
        page = "\n".join(
            [
                "سياسة العمل عن بعد",
                "،2026  فبراير1 ، ساري المفعول اعتباراً من1.4 ، الإصدارHR-POL-007 رقم الوثيقة",
                " ريال لتجهيز مكتب منزلي مناسب1500 قدره",
            ]
        )
        assert bidi.repair(page).split("\n") == [
            "سياسة العمل عن بعد",
            "رقم الوثيقة HR-POL-007، الإصدار 1.4، ساري المفعول اعتباراً من 1 فبراير 2026،",
            "قدره 1500 ريال لتجهيز مكتب منزلي مناسب",
        ]

    def test_punctuation_between_runs_stays_with_its_sentence(self) -> None:
        line = ". ويجوز لمدير الإدارةWorkday موافقة المدير على جدول ثابت في نظام"
        assert bidi.repair(line) == (
            "موافقة المدير على جدول ثابت في نظام Workday. ويجوز لمدير الإدارة"
        )

    def test_latin_lines_on_the_page_are_left_alone(self) -> None:
        page = "Ref: HR-POL-007 v1.4\n، الإصدارHR-POL-007 رقم الوثيقة"
        assert bidi.repair(page) == "Ref: HR-POL-007 v1.4\nرقم الوثيقة HR-POL-007، الإصدار"


class TestReversedLetters:
    """Lines as pypdf extracts them from a PDF that stores text in logical order."""

    def test_arabic_runs_are_reversed_and_latin_and_digits_kept(self) -> None:
        line = " ةكبش ربع لاصتالا بجيVPN  هردق لدب فرصيُو ،ةكرشلاب ةصاخلا200 .لاير"
        assert bidi.repair(line) == (
            "يجب الاتصال عبر شبكة VPN الخاصة بالشركة، ويُصرف بدل قدره 200 ريال."
        )

    def test_combining_marks_stay_on_their_letter(self) -> None:
        assert bidi.repair("ةيونس ةزاجإ مدَّقيُ") == "يُقدَّم إجازة سنوية"


@pytest.mark.parametrize(
    "page",
    [
        "يجب الاتصال عبر شبكة VPN الخاصة بالشركة.\nقدره 1500 ريال.",
        "سياسة الإجازات\nيستحق الموظف إجازة سنوية مدتها 21 يوماً.",
        "Business class is allowed on flights longer than six hours.",
        "",
    ],
)
def test_correctly_ordered_text_is_unchanged(page: str) -> None:
    assert bidi.repair(page) == page
