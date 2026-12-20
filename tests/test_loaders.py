from pathlib import Path

import pytest

from sanad.errors import DocumentTooLarge, EmptyDocument, UnsupportedDocument
from sanad.ingest.loaders import MEDIA_TYPES, detect_media_type, extract_pages
from tests.factories import make_docx, make_pdf

FIXTURES = Path(__file__).parent / "fixtures"
EVAL_CORPUS = Path(__file__).parent.parent / "eval" / "corpus"


class TestDetectMediaType:
    def test_accepts_supported_formats(self) -> None:
        assert detect_media_type("a.pdf", make_pdf(["x"])) == MEDIA_TYPES[".pdf"]
        assert detect_media_type("A.DOCX", make_docx([("p", "x")])) == MEDIA_TYPES[".docx"]
        assert detect_media_type("notes.md", "مرحبا".encode()) == "text/markdown"
        assert detect_media_type("notes.txt", b"hello") == "text/plain"

    @pytest.mark.parametrize("name", ["image.png", "archive.zip", "noextension", "x.doc"])
    def test_rejects_unsupported_extensions(self, name: str) -> None:
        with pytest.raises(UnsupportedDocument, match="unsupported file type"):
            detect_media_type(name, b"data")

    def test_rejects_extension_that_lies_about_content(self) -> None:
        with pytest.raises(UnsupportedDocument, match="not a PDF"):
            detect_media_type("report.pdf", b"<html></html>")
        with pytest.raises(UnsupportedDocument, match="not a Word document"):
            detect_media_type("report.docx", b"PK\x03\x04not really a zip")

    def test_rejects_binary_or_non_utf8_text(self) -> None:
        with pytest.raises(UnsupportedDocument, match="binary"):
            detect_media_type("a.txt", b"abc\x00def")
        with pytest.raises(UnsupportedDocument, match="UTF-8"):
            detect_media_type("a.txt", "سلام".encode("cp1256"))


class TestExtractPages:
    def test_pdf_keeps_page_numbers(self) -> None:
        pages = extract_pages(
            make_pdf(["First page.", "", "Third page."]), MEDIA_TYPES[".pdf"], max_pages=10
        )
        assert [(p.number, p.text) for p in pages] == [(1, "First page."), (3, "Third page.")]

    def test_pdf_page_limit(self) -> None:
        with pytest.raises(DocumentTooLarge, match="3 pages"):
            extract_pages(make_pdf(["a", "b", "c"]), MEDIA_TYPES[".pdf"], max_pages=2)

    def test_arabic_pdf_drawn_in_visual_order_reads_in_order(self) -> None:
        data = (EVAL_CORPUS / "HR-POL-007-remote-work-ar.pdf").read_bytes()
        text = "\n".join(p.text for p in extract_pages(data, MEDIA_TYPES[".pdf"], max_pages=10))
        assert "رقم الوثيقة HR-POL-007، الإصدار 1.4، ساري المفعول" in text
        assert "قدره 1500 ريال لتجهيز مكتب منزلي" in text
        assert "يجب الاتصال عبر شبكة VPN الخاصة بالشركة" in text

    def test_arabic_pdf_stored_in_logical_order_reads_in_order(self) -> None:
        data = (FIXTURES / "arabic-logical-order.pdf").read_bytes()
        [page] = extract_pages(data, MEDIA_TYPES[".pdf"], max_pages=10)
        assert page.text.splitlines() == [
            "سياسة الإجازات (الإصدار الثاني)",
            "يستحق الموظف إجازة سنوية مدتها 21 يوماً عن كل سنة خدمة.",
            "يُقدَّم الطلب عبر نظام Workday قبل أسبوعين على الأقل.",
            "يُصرف بدل إنترنت شهري قدره 200 ريال للموظفين المعتمدين.",
        ]

    def test_corrupt_pdf(self) -> None:
        with pytest.raises(UnsupportedDocument, match="could not read PDF"):
            extract_pages(b"%PDF-1.4\ngarbage", MEDIA_TYPES[".pdf"], max_pages=10)

    def test_docx_headings_and_explicit_page_breaks(self) -> None:
        data = make_docx(
            [
                ("h1", "سياسة السفر"),
                ("p", "تذاكر الطيران بالدرجة السياحية."),
                ("pagebreak", ""),
                ("h2", "Per diem"),
                ("p", "SAR 450 per day."),
            ]
        )
        pages = extract_pages(data, MEDIA_TYPES[".docx"], max_pages=10)
        assert [p.number for p in pages] == [1, 2]
        assert pages[0].text == "# سياسة السفر\n\nتذاكر الطيران بالدرجة السياحية."
        assert pages[1].text == "## Per diem\n\nSAR 450 per day."

    def test_text_form_feeds_are_page_breaks(self) -> None:
        pages = extract_pages(b"one\fpage two\f\f", "text/plain", max_pages=10)
        assert [(p.number, p.text) for p in pages] == [(1, "one"), (2, "page two")]

    def test_markdown_inline_syntax_is_removed(self) -> None:
        md = b"See [the portal](https://x.test) and **bold** `code` ![img](a.png)"
        assert (
            extract_pages(md, "text/markdown", max_pages=1)[0].text
            == "See the portal and bold code"
        )

    def test_arabic_presentation_forms_are_normalised(self) -> None:
        pages = extract_pages("ﺍﻟﻤﻮﻇﻔﻴﻦ".encode(), "text/plain", max_pages=1)
        assert pages[0].text == "الموظفين"

    def test_document_without_text(self) -> None:
        with pytest.raises(EmptyDocument):
            extract_pages(make_pdf([""]), MEDIA_TYPES[".pdf"], max_pages=10)
        with pytest.raises(EmptyDocument):
            extract_pages(b"  \n\n ", "text/plain", max_pages=10)
