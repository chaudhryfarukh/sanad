# Evaluation fixtures

A small bilingual document set for a fictional company, Saffron Bay Trading Co.
(شركة خليج الزعفران للتجارة). All text is original and written for this project;
policies are invented and are not advice about any real employer or law.

| File | Language | Format | Contents |
|---|---|---|---|
| `corpus/FIN-POL-004-travel-and-expenses.md` | English | Markdown | Travel approval, flights, hotel limits, per diem, expense claims |
| `corpus/HR-POL-002-leave-policy-ar.docx` | Arabic | DOCX, 2 pages | Annual, sick, maternity, marriage and Hajj leave; built from `sources/` |
| `corpus/HR-POL-007-remote-work-ar.pdf` | Arabic | PDF, 3 pages | Remote work, equipment, allowances; printed from `sources/` by headless Chromium |
| `corpus/new-joiner-guide-2026.md` | Arabic and English | Markdown | First day, probation, systems, insurance, payroll |

The documents follow the conventions of real Gulf HR and finance policies
(document numbers, versions, numbered clauses, approval chains, SAR and AED
amounts) so that chunking and retrieval meet the structure they would see in
practice.

`questions.jsonl` holds the retrieval questions. Each answerable question names
the document and a short evidence phrase; a retrieved chunk counts as a hit when
it comes from that document and contains the phrase (after Arabic normalisation).
Labelling by phrase rather than chunk id keeps the labels valid when chunking
parameters change. `kind` is `mono` (question and evidence in the same language),
`cross` (different languages) or `none` (not answerable from the corpus).

Rebuild the DOCX and PDF after editing a source:

    uv run python scripts/build_fixtures.py
