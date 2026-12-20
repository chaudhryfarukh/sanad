# sanad · سند

[![ci](https://github.com/chaudhryfarukh/sanad/actions/workflows/ci.yml/badge.svg)](https://github.com/chaudhryfarukh/sanad/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776ab)
![license](https://img.shields.io/badge/license-MIT-green)

Question answering over Arabic and English documents where every answer
points back to the page it came from. Upload PDFs, Word files, text or
Markdown, ask in either language, and get an answer with numbered citations
that open the exact passage, or a plain "I could not find this" when the
documents do not support an answer.

*Sanad* (سند) is the chain of transmission that backs up a report in Arabic
scholarship: a claim is only as good as the sources it can name.

![Arabic question answered with citations to a Word document](docs/screenshot.png)

## Why

Most document Q&A examples are built and tested on English and treat Arabic
as just another string. In practice, Gulf companies keep policies, contracts
and circulars in both languages, often in the same file, and an assistant
that answers confidently without evidence is worse than none. sanad focuses
on three things:

- **Arabic retrieval that works without a GPU.** Normalisation (diacritics,
  tatweel, alef/hamza forms, ى/ي, ة/ه, Arabic-Indic digits), light stemming for
  the clitics that break exact matching (و، ف، ال، ب، ل، ك and pronoun
  suffixes), and sentence splitting on ؟ ، ؛.
- **Citations you can check.** Each answer cites numbered passages with file,
  page and section. Citations to passages that were not provided are stripped
  and reported.
- **Declining on weak evidence.** If retrieval finds nothing that covers the
  question's distinctive terms, sanad says so instead of calling a model.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    up[Upload<br/>PDF · DOCX · TXT · MD] --> pages[Extract pages]
    pages --> chunk[Normalise, split sentences,<br/>chunk with overlap]
    chunk --> db[(SQLite<br/>documents, chunks)]
    chunk --> emb[Embedder] --> vec[(vectors.npz)]
  end
  subgraph ask [Ask]
    q[Question] --> bm25[BM25 over<br/>Arabic light stems]
    q --> dense[Dense cosine]
    bm25 --> rrf[Reciprocal rank fusion]
    dense --> rrf
    rrf --> gate{evidence above<br/>threshold?}
    gate -- no --> decline[Decline]
    gate -- yes --> llm[Answerer<br/>Claude or extractive]
    llm --> check[Citation check]
    check --> out[Answer + sources]
  end
  db -.-> bm25
  vec -.-> dense
```

| Module | Responsibility |
|---|---|
| `text/arabic.py` | Folding, light stemming with alternative readings, stopwords |
| `text/analysis.py` | Tokenisation, language detection, block and sentence splitting |
| `ingest/` | Page extraction (pypdf, python-docx) and sentence-aware chunking |
| `index.py` | BM25, exact cosine index, reciprocal rank fusion |
| `store.py` | SQLite schema, migrations, transactional writes |
| `corpus.py` | Idempotent ingest, startup reconciliation, hybrid search |
| `answering/` | Answerer protocol, Claude and extractive answerers, citation check |
| `qa.py` | The ask pipeline: retrieve, gate, answer, verify |
| `api.py` | FastAPI app, upload limits, SSE streaming, error envelope |

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync
uv run sanad            # http://127.0.0.1:8000
```

Open the page and drop files on it, or use the API. The `eval/corpus` folder
has four sample policies for a fictional Riyadh and Dubai company, Saffron Bay
Trading Co.:

```bash
for f in eval/corpus/*; do curl -s -F "file=@$f" localhost:8000/documents; echo; done

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "كم يوماً إجازة الزواج؟"}'
```

```json
{
  "language": "ar",
  "answer": "6-1 يستحق الموظف إجازة زواج مدتها خمسة أيام بأجر كامل مرة واحدة خلال مدة خدمته. [1] ...",
  "declined": false,
  "citations": [1],
  "sources": [
    {"n": 1, "cited": true, "filename": "HR-POL-002-leave-policy-ar.docx",
     "section": "سياسة الإجازات › المادة السادسة: إجازة الزواج والوفاة",
     "page_start": 2, "page_end": 2, "coverage": 1.0, "similarity": 0.484, "...": "..."}
  ]
}
```

(Output trimmed; the default offline answerer quotes sentences rather than
writing prose.)

### Answering with Claude

The default answerer is offline and extractive. To have Claude write the
answer from the retrieved passages:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
SANAD_ANSWERER=claude uv run sanad
```

The model defaults to `claude-sonnet-5-5` (`SANAD_CLAUDE_MODEL`), with effort
`low` since the task is grounded reading rather than open reasoning. Requests
stream, use the server-side refusal fallback, and mark the constant system
prompt for prompt caching; cache reads and writes are logged per request.

### Docker

```bash
cp .env.example .env    # optional: set SANAD_ANSWERER, ANTHROPIC_API_KEY
docker compose up --build
```

The image runs as a non-root user and keeps data on the `sanad-data` volume.
Inside the container an API key is the only way to authenticate with Claude.

### Configuration

All settings are environment variables; see [`.env.example`](.env.example).
The ones you are most likely to change:

| Variable | Default | |
|---|---|---|
| `SANAD_ANSWERER` | `extractive` | `extractive` or `claude` |
| `SANAD_EMBEDDER` | `hashing` | `hashing` (offline) or `st` (sentence-transformers) |
| `SANAD_QUERY_TRANSLATOR` | `none` | `claude` also searches with Claude's translation of the question |
| `SANAD_GLOSSARY` | built-in | A file of extra English-Arabic terms, or `off` |
| `SANAD_DENSE_WEIGHT` | `0.5` | Weight of the embedding ranking in hybrid search (BM25 is 1.0) |
| `SANAD_RERANKER` | `none` | `proximity` (offline) or `cross-encoder` (sentence-transformers) |
| `SANAD_MIN_EVIDENCE` | `0.4` | Decline below this evidence score |
| `SANAD_TOP_K` | `5` | Passages given to the answerer |
| `SANAD_MAX_UPLOAD_MB` | `20` | Upload size limit |
| `SANAD_RATE_LIMIT_PER_MINUTE` | `60` | Questions, uploads and reindex calls per client address; `0` is off |
| `SANAD_API_KEY` | unset | Require `Authorization: Bearer <key>` on document and question routes |
| `SANAD_DATA_DIR` | `data` | SQLite database, vector matrix and uploaded files |

For a multilingual neural embedder, `uv sync --extra st` and set
`SANAD_EMBEDDER=st` (downloads `intfloat/multilingual-e5-small` on first
start). Existing chunks are re-embedded automatically when the embedder
changes.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/documents` | Multipart upload (`file`). 201 when new, 200 when the same bytes were already indexed |
| `GET` | `/documents` | List documents, newest first |
| `DELETE` | `/documents/{id}` | Remove a document, its chunks and its kept upload (204) |
| `POST` | `/documents/{id}/reindex` | Extract, chunk and embed the document again from its kept upload |
| `POST` | `/ask` | `{"question", "top_k"?, "stream"?}`. With `stream: true` the response is Server-Sent Events: `sources`, `token`..., `done` |
| `GET` | `/healthz` | Status, counts, active embedder and answerer |

Every error, including unknown routes and server faults, has one shape:
`{"error": {"code", "message", "request_id"}}`. The request id is also in
the `x-request-id` header and in the server log line for the request. 401 is
for a missing or wrong API key, 404 for unknown ids, 409 when a document's
upload was not kept (it was uploaded before v0.2), 411 and 413 for question
bodies of unknown length or over 32 KB, 413 for oversized uploads, 415 for
unsupported or unreadable files, 422 for invalid input and empty documents,
429 (with `Retry-After`) over the rate limit and 502 when the model call
fails.

### Re-indexing

Uploads are kept in `data/originals`, so documents can be rebuilt after an
upgrade that changes how text is extracted or chunked:

```bash
uv run sanad reindex            # every document; stop the server first
uv run sanad reindex <id> ...   # some documents
```

The server holds its own copy of the index in memory, so while it runs use
`POST /documents/{id}/reindex` instead. A changed embedder needs neither:
the server re-embeds at startup.

## Evaluation

`scripts/eval_retrieval.py` indexes `eval/corpus` and runs 31 labelled
questions against it. The corpus is four policies of a fictional company,
written for this project in the style of real Gulf HR and finance documents
(document numbers, numbered clauses, approval chains, SAR and AED amounts):
an English travel and expenses policy (Markdown), an Arabic leave policy
(DOCX), an Arabic remote-work policy (PDF) and a mixed Arabic and English new
joiner guide, 31 chunks in all. Of the questions, 20 are answered by a
document in the same language, 6 are cross-lingual and 5 are not answered by
the documents. A hit is a retrieved chunk from the labelled document that
contains the labelled evidence phrase.

Measured with the default hashing embedder on an x86_64 container (4 vCPU
Xeon 2.30 GHz), Python 3.13; median search latency under 1 ms. No model is
involved in retrieval, so `make eval` reproduces these numbers exactly.

**Same-language questions (n=20)**

| Retrieval | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 1.00 | 1.00 | 1.00 | 1.00 |
| Dense (hashed n-grams) | 0.85 | 0.90 | 0.95 | 0.89 |
| Hybrid (RRF) | 0.85 | 1.00 | 1.00 | 0.93 |

**Cross-lingual questions (n=6)**

| Retrieval | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.00 | 0.00 | 0.00 | 0.00 |
| Dense (hashed n-grams) | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid (RRF) | 0.00 | 0.00 | 0.00 | 0.00 |

**Decline threshold.** Questions declined before any answerer runs, for the
hybrid top 5:

| `min_evidence` | unanswerable | same-language | cross-lingual |
|---:|---:|---:|---:|
| 0.30 | 4/5 | 0/20 | 5/6 |
| 0.35 | 5/5 | 0/20 | 5/6 |
| **0.40** | **5/5** | **1/20** | 5/6 |
| 0.45 | 5/5 | 2/20 | 6/6 |
| 0.50 | 5/5 | 3/20 | 6/6 |

What these numbers say:

- On a small, well-structured corpus, BM25 over normalised and stemmed Arabic
  finds every same-language answer at rank 1. The offline dense side is
  weaker: on three short Arabic questions it ranks the wrong clause of the
  leave policy first, and fusion carries that into the hybrid ranking, where
  the right chunk lands at rank 2. The
  answerer reads the top 5, where hybrid and BM25 are both at 1.00. The
  hybrid default is there for paraphrase and for a real multilingual
  embedder, which this run does not measure.
- The offline embedder shares no vocabulary across scripts, so cross-lingual
  questions are not answered. Five of the six are declined; the sixth ("What
  should I do if my laptop is stolen?") clears the threshold on a loosely
  related English passage, and the extractive answerer quotes that passage,
  which does not answer the question.
- 0.35 does slightly better than the 0.4 default on this set. The default is
  kept at the more conservative value because declining costs less than a
  wrong answer about pay or leave; either way it is a starting point to
  recalibrate on your own documents, not a calibrated value.
- The sentence-transformers embedder was not evaluated because the build
  environment has no model downloads.

## Design notes

- **Hybrid retrieval with rank fusion.** BM25 carries exact terms (amounts,
  system names, Arabic stems); the dense side catches paraphrase and spelling
  variation. Reciprocal rank fusion (k=60) combines rankings without
  calibrating two unrelated score scales.
- **Alternative readings instead of a stemmer guess.** Arabic clitics are
  ambiguous without a lexicon: the و in وظيفة is a root letter, in وبدل it is
  "and". Each token keeps every plausible stem as a group, and BM25 counts the
  best-matching reading once. This avoids pulling in a morphological analyser
  while handling the common cases. Broken plurals (أيام → يوم) use a small
  table.
- **Evidence gate before generation.** The evidence score is the larger of
  IDF-weighted term coverage and cosine similarity for the best passage.
  Weighting by IDF stops questions made of common words ("policy",
  "employees") from looking well supported. Declining is cheaper and safer
  than asking a model to refuse.
- **Citations are verified, not trusted.** The prompt asks for `[n]` markers
  only from the numbered sources. Afterwards, Arabic-Indic digits and grouped
  forms (`[1، 3]`) are normalised, unknown numbers are removed with a warning,
  and an uncited answer is flagged.
- **Content-addressed storage.** A document id is a hash of its bytes and
  chunk ids hash the document, position and text, so re-uploading is a no-op
  and the vector file can be reconciled against SQLite on startup (stale
  vectors dropped, missing ones embedded).
- **SQLite plus a NumPy matrix.** At the scale of a team's policy library
  (thousands of chunks) exact cosine search is sub-millisecond and needs no
  extra service. SQLite is the source of truth; the matrix is rebuilt from it
  if missing or written by a different embedder.
- **An offline answerer as a first-class implementation.** The extractive
  answerer quotes the sentences that cover the question's rarest terms, and
  reads a list item together with the line that introduces it (policies put
  the numbers in lists). It cannot hallucinate, makes tests deterministic,
  and keeps the app useful without an API key.
- **No build step for the UI.** One HTML file, one stylesheet, one script.
  Document and model text is only inserted with `textContent`, and the page
  ships a strict Content-Security-Policy. The Arabic font is vendored (OFL).

## Known limitations

- **Arabic PDF text extraction depends on how the PDF was made.** pypdf
  returns Arabic in logical order for many generators, but numbers and Latin
  words inside Arabic lines can land at the wrong position, and some fonts come
  out in visual (reversed) order. The sample PDF shows the first problem in a
  few sentences. Scanned PDFs need OCR, which is not included.
- **No cross-lingual retrieval offline.** The hashing embedder cannot match an
  English question to an Arabic passage. The sentence-transformers option is
  wired in but untested in CI.
- **Light stemming, not morphology.** Irregular forms beyond the broken-plural
  table and weak-root verbs will miss. English uses a plural-only S-stemmer.
- **Single process.** The corpus lives in one process with an in-memory
  index; run one worker per data directory. Each upload rewrites the vector
  file, which is fine for thousands of chunks and slow for millions.
- **The Claude path is tested against recorded responses only.** Streaming,
  refusal, error and citation handling are covered with a mock HTTP
  transport; no live model call was made while building this. Whether the
  system prompt clears the model's minimum cacheable length has not been
  checked against the API; `cache_read_input_tokens` in the logs will show it.
- **The decline threshold was tuned on 31 questions.** Recalibrate it with
  `scripts/eval_retrieval.py` on your own documents, and again after switching
  embedders.

## Roadmap

- OCR fallback for scanned PDFs, and a layout-aware extractor for Arabic PDFs
- Evaluate the multilingual embedder and a cross-encoder reranker on the
  cross-lingual set
- Answer-level evaluation (citation precision, faithfulness) alongside
  retrieval metrics
- Per-collection access control and an audit log of questions and sources

## Development

```bash
make check        # ruff, mypy --strict, pytest (all offline)
make eval         # retrieval metrics on eval/corpus
make fixtures     # rebuild the sample DOCX and PDF (needs Chromium)
make screenshot   # needs a running server and Playwright
```

## License

MIT. IBM Plex Sans Arabic is included under the SIL Open Font License; see
`src/sanad/static/fonts/OFL.txt`.
