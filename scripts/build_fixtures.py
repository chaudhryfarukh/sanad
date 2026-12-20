"""Build the DOCX and PDF evaluation fixtures from their Markdown sources.

The DOCX is written with python-docx, with right-to-left paragraphs as Word
would save them. The PDF is printed by headless Chromium so it has the same
structure as real-world PDFs (embedded subset fonts, shaped Arabic glyphs);
set CHROME to the browser binary if it is not on the default path.

A line containing only `---` in a source marks a page break.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "eval" / "sources"
CORPUS = ROOT / "eval" / "corpus"


def blocks(markdown: str) -> list[tuple[str, str]]:
    """(kind, text) pairs: h1, h2, p or pagebreak."""
    out: list[tuple[str, str]] = []
    for raw in markdown.split("\n\n"):
        block = raw.strip()
        if not block:
            continue
        if block == "---":
            out.append(("pagebreak", ""))
        elif block.startswith("## "):
            out.append(("h2", block[3:]))
        elif block.startswith("# "):
            out.append(("h1", block[2:]))
        else:
            out.append(("p", " ".join(block.split())))
    return out


def _right_to_left(paragraph: Paragraph) -> None:
    paragraph.paragraph_format.alignment = 2  # WD_ALIGN_PARAGRAPH.RIGHT
    paragraph._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    for run in paragraph.runs:
        run._r.get_or_add_rPr().append(OxmlElement("w:rtl"))


def build_docx(source: Path, target: Path) -> None:
    document = docx.Document()
    style = document.styles["Normal"]
    style.font.name = "Arial"
    style.element.rPr.rFonts.set(qn("w:cs"), "Arial")
    for kind, text in blocks(source.read_text(encoding="utf-8")):
        if kind == "pagebreak":
            document.add_page_break()  # type: ignore[no-untyped-call]
            continue
        if kind == "p":
            paragraph = document.add_paragraph(text)
        else:
            paragraph = document.add_heading(text, level=int(kind[1]))
        _right_to_left(paragraph)
    document.save(str(target))


def build_pdf(source: Path, target: Path) -> None:
    chrome = os.environ.get("CHROME") or shutil.which("chromium") or "/opt/pw-browsers/chromium"
    body = []
    for kind, text in blocks(source.read_text(encoding="utf-8")):
        if kind == "pagebreak":
            body.append('<div class="break"></div>')
        else:
            tag = "p" if kind == "p" else kind
            body.append(f"<{tag}>{html.escape(text)}</{tag}>")
    page = f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 25mm 22mm; }}
body {{ font-family: "DejaVu Sans", sans-serif; font-size: 12pt; line-height: 1.7; }}
h1 {{ font-size: 20pt; }} h2 {{ font-size: 14pt; margin-top: 18pt; }}
.break {{ break-after: page; }}
</style></head><body>{"".join(body)}</body></html>"""
    with tempfile.TemporaryDirectory() as tmp:
        page_path = Path(tmp) / "page.html"
        page_path.write_text(page, encoding="utf-8")
        # The browser path comes from the developer's own environment.
        subprocess.run(  # noqa: S603
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--disable-background-networking",
                "--disable-component-update",
                "--no-first-run",
                f"--print-to-pdf={target}",
                page_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    build_docx(SOURCES / "leave-policy-ar.md", CORPUS / "leave-policy-ar.docx")
    build_pdf(SOURCES / "remote-work-ar.md", CORPUS / "remote-work-ar.pdf")
    for path in sorted(CORPUS.iterdir()):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size:>7} bytes")


if __name__ == "__main__":
    main()
