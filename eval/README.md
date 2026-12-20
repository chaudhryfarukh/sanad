# Evaluation fixtures

A small bilingual document set for a fictional company, Saffron Bay Trading Co.
(شركة خليج الزعفران للتجارة). All text is original and written for this project;
policies are invented and are not advice about any real employer or law.

| File | Language | Format | Notes |
|---|---|---|---|
| `corpus/travel-policy.md` | English | Markdown | Travel, hotels, per diem, expense claims |
| `corpus/leave-policy-ar.docx` | Arabic | DOCX | Built from `sources/leave-policy-ar.md` |
| `corpus/remote-work-ar.pdf` | Arabic | PDF, 3 pages | Built from `sources/remote-work-ar.md` with headless Chromium |
| `corpus/new-joiner-guide.md` | Arabic and English | Markdown | Paragraphs alternate languages |

`questions.jsonl` holds the retrieval questions. Each answerable question names
the document and a short evidence phrase; a retrieved chunk counts as a hit when
it comes from that document and contains the phrase (after Arabic normalisation).
Labelling by phrase rather than chunk id keeps the labels valid when chunking
parameters change. `kind` is `mono` (question and evidence in the same language),
`cross` (different languages) or `none` (not answerable from the corpus).

Rebuild the DOCX and PDF after editing a source:

    uv run python scripts/build_fixtures.py
