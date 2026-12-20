# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-20

Retrieval numbers below are from `scripts/eval_retrieval.py` on the
54-question set, hashing embedder; see the README for the full tables.

### Added

- Cross-lingual search offline: a built-in English-Arabic glossary (581 terms
  for HR, payroll, travel, expenses and IT) expands each query into the other
  language. Cross-lingual hybrid hit@5 went from 0.11 to 1.00. Add company
  terms with `SANAD_GLOSSARY=<file>`, or turn it off with `off`.
- Optional query translation with Claude (`SANAD_QUERY_TRANSLATOR=claude`):
  the question and its translation are both searched and their rankings
  fused. Failures fall back to the glossary. Not measured: no API key was
  available while building this.
- Optional re-ranking of the top 20 candidates (`SANAD_RERANKER`): `proximity`
  (offline; prefers passages where the question's words sit together) or
  `cross-encoder` (sentence-transformers, unmeasured). Off by default.
- `SANAD_DENSE_WEIGHT` sets the embedding ranking's weight in hybrid fusion.
- Uploaded files are kept in `data/originals`, and `sanad reindex [id ...]`
  or `POST /documents/{id}/reindex` rebuilds documents from them with the
  current parsers and chunker. The CLI gains an explicit `sanad serve`.
- Optional API key (`SANAD_API_KEY`) for the document and question routes;
  the web page asks for it on the first 401.
- Per-client rate limit on questions, uploads and reindexing
  (`SANAD_RATE_LIMIT_PER_MINUTE`, default 60), and a 32 KB cap on question
  request bodies.
- OpenAPI examples and documented error responses for every route.
- Evaluation: 54 questions (was 31) with 19 cross-lingual and 10
  unanswerable, results split by question language, a check that every
  label's evidence is findable, and a check that answers cite a passage
  holding the evidence.

### Changed

- Hybrid fusion weights the embedding ranking at 0.5 against BM25's 1.0.
  Equal weighting let the offline embedder push short Arabic questions'
  answers down: Arabic hybrid hit@1 goes from 0.73 to 0.87.
- The extractive answerer matches sentences through the glossary, so it
  quotes the right Arabic sentence for an English question: answers citing
  the evidence on cross-lingual questions went from 8/19 to 17/19.
- Dense similarity compares each chunk with the question in the chunk's own
  language (the question or its glossary translation).
- Every error response, including unknown routes, wrong methods and server
  faults, has the shape `{"error": {"code", "message", "request_id"}}`.
- The hashing embedder's name is now `hashing-v2`; stored vectors are
  re-embedded automatically on the first start.

### Fixed

- Arabic text extracted from PDFs is put back in reading order: runs of
  mixed Arabic and Latin lines reversed by visual-order producers, and
  letters reversed by logical-order ones. Documents uploaded with 0.1.0 keep
  the old text until uploaded again, since 0.1.0 did not keep uploads.
- Tokens where Arabic and Latin script meet without a space
  (`الإدارةWorkday`) are split into two words.
- In the evidence score, a word with an alternative reading the corpus never
  uses no longer weighs as much as a word the corpus has never seen; its
  weight comes from the first reading that occurs.
- Client-supplied `x-request-id` values are only echoed when short and plain.

### Known regressions

- Arabic hybrid hit@3 is 0.93 (was 1.00) and Arabic BM25 hit@1 0.87 (was
  1.00): the repaired PDF text chunks differently, and two questions now
  rank their clause second or lower.
- One more unanswerable question (8/10 declined, was 9/10) clears the
  default evidence threshold, through a glossary match on "car" and
  "company".

## [0.1.0] - 2026-12-20

### Added

- Upload of PDF, DOCX, TXT and Markdown documents in Arabic, English or both;
  Arabic normalisation, light stemming and sentence-aware chunking.
- Hybrid retrieval (BM25 and an offline hashing embedder, or
  sentence-transformers) with reciprocal rank fusion.
- An evidence gate that declines weakly supported questions, cited answers
  from Claude or an offline extractive answerer, and citation verification.
- FastAPI service with streaming answers, a web page, Docker image and a
  retrieval evaluation on a bilingual fixture corpus.
