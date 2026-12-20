from __future__ import annotations

import io

import docx

from sanad.answering.base import Passage


def make_pdf(pages: list[str]) -> bytes:
    """A minimal multi-page PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {4 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()


def make_docx(blocks: list[tuple[str, str]]) -> bytes:
    """Build a .docx from (kind, text) pairs; kind is h1, h2, p or pagebreak."""
    document = docx.Document()
    for kind, text in blocks:
        if kind == "pagebreak":
            document.add_page_break()  # type: ignore[no-untyped-call]
        elif kind.startswith("h"):
            document.add_heading(text, level=int(kind[1:]))
        else:
            document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


AR_PASSAGE = Passage(
    number=1,
    text="يستحق الموظف إجازة سنوية مدتها ٢١ يوماً مدفوعة الأجر. وتزيد إلى ٣٠ يوماً بعد خمس سنوات.",
    filename="leave.docx",
    section="الإجازة السنوية",
    page_start=2,
    page_end=2,
    lang="ar",
)
EN_PASSAGE = Passage(
    number=2,
    text="Business class is allowed on flights longer than six hours. Economy is the default.",
    filename="travel.md",
    section="Flights",
    page_start=1,
    page_end=3,
    lang="en",
)
