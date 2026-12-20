"""Build the DOCX and PDF evaluation fixtures from their Markdown sources.

The DOCX is written with python-docx, with right-to-left paragraphs as Word
would save them. The PDF is printed by headless Chromium so it has the same
structure as real-world PDFs (embedded subset fonts, shaped Arabic glyphs);
set CHROME to the browser binary if it is not on the default path.

A line containing only `---` in a source marks a page break, and a block of
`| cell | cell |` lines becomes a table.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.document import Document as DocxDocument
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "eval" / "sources"
CORPUS = ROOT / "eval" / "corpus"


FIXTURES = {
    "HR-POL-002-leave-policy-ar.md": "HR-POL-002-leave-policy-ar.docx",
    "HR-POL-007-remote-work-ar.md": "HR-POL-007-remote-work-ar.pdf",
}


def blocks(markdown: str) -> list[tuple[str, str]]:
    """(kind, text) pairs: h1, h2, p, table or pagebreak. Table text keeps
    its lines; split_row() turns each into cells."""
    out: list[tuple[str, str]] = []
    for raw in markdown.split("\n\n"):
        block = raw.strip()
        if not block:
            continue
        if block == "---":
            out.append(("pagebreak", ""))
        elif block.startswith("|"):
            out.append(("table", block))
        elif block.startswith("## "):
            out.append(("h2", block[3:]))
        elif block.startswith("# "):
            out.append(("h1", block[2:]))
        else:
            out.append(("p", " ".join(block.split())))
    return out


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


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
        if kind == "table":
            _add_table(document, [split_row(line) for line in text.splitlines()])
            continue
        if kind == "p":
            paragraph = document.add_paragraph(text)
        else:
            paragraph = document.add_heading(text, level=int(kind[1]))
        _right_to_left(paragraph)
    document.save(str(target))


def _add_table(document: DocxDocument, rows: list[list[str]]) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    # Right-to-left column order, as Word does for an Arabic table.
    table._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    for row, values in zip(table.rows, rows, strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
            for paragraph in cell.paragraphs:
                _right_to_left(paragraph)


def build_pdf(source: Path, target: Path) -> None:
    chrome = os.environ.get("CHROME") or shutil.which("chromium") or "/opt/pw-browsers/chromium"
    body = []
    for kind, text in blocks(source.read_text(encoding="utf-8")):
        if kind == "pagebreak":
            body.append('<div class="break"></div>')
        elif kind == "table":
            cells = (
                "".join(f"<td>{html.escape(c)}</td>" for c in split_row(line))
                for line in text.splitlines()
            )
            body.append("<table>" + "".join(f"<tr>{r}</tr>" for r in cells) + "</table>")
        else:
            tag = "p" if kind == "p" else kind
            body.append(f"<{tag}>{html.escape(text)}</{tag}>")
    page = f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 25mm 22mm; }}
body {{ font-family: "DejaVu Sans", sans-serif; font-size: 12pt; line-height: 1.7; }}
h1 {{ font-size: 20pt; }} h2 {{ font-size: 14pt; margin-top: 18pt; }}
.break {{ break-after: page; }}
td {{ border: 1px solid #999; padding: 3pt 8pt; }} table {{ border-collapse: collapse; }}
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
    for source, target in FIXTURES.items():
        build = build_docx if target.endswith(".docx") else build_pdf
        build(SOURCES / source, CORPUS / target)
    for path in sorted(CORPUS.iterdir()):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size:>7} bytes")


if __name__ == "__main__":
    main()
