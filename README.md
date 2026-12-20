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
  suffixes), sentence splitting on ؟ ، ؛, and repair of the right-to-left
  ordering that PDF text extraction scrambles.
- **Questions in one language, answers from the other.** An English question
  finds the Arabic clause that answers it, offline, through a bilingual
  glossary of HR, finance and IT terms; Claude can translate what the
  glossary does not cover.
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
    q[Question] --> expand[Glossary expansion,<br/>optional Claude translation]
    expand --> bm25[BM25 over<br/>Arabic light stems]
    expand --> dense[Dense cosine in<br/>each chunk's language]
    bm25 --> rrf[Weighted rank fusion]
    dense --> rrf
    rrf --> rerank[Optional re-ranker]
    rerank --> gate{evidence above<br/>threshold?}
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
| `text/glossary.py` | English-Arabic term map and query expansion (`glossary.txt`) |
| `ingest/` | Page extraction (pypdf, python-docx), right-to-left repair (`bidi.py`), sentence-aware chunking |
| `index.py` | BM25, exact cosine index, weighted reciprocal rank fusion |
| `rerank.py` | Re-ranker protocol, proximity and cross-encoder re-rankers |
| `translate.py` | Optional query translation with Claude |
| `store.py` | SQLite schema, migrations, transactional writes |
| `corpus.py` | Idempotent ingest, reindexing, startup reconciliation, hybrid search |
| `answering/` | Answerer protocol, Claude and extractive answerers, citation check |
| `qa.py` | The ask pipeline: retrieve, gate, answer, verify |
| `limits.py` | Per-client rate limiting |
| `api.py` | FastAPI app, API key, size and rate limits, SSE streaming, error envelope |
| `__main__.py` | `sanad serve` and `sanad reindex` |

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
writing prose.) Asked in English, "How many days of marriage leave do I
get?", the same clause comes back first, introduced with "The relevant
passage is in Arabic:".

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

Company vocabulary (product names, internal system names, department
names) can be added to the glossary in a file of the same format as
[`glossary.txt`](src/sanad/text/glossary.txt), one entry per line with
synonyms separated by commas. Single words match in both directions; a
multi-word translation only reaches the embedder.

```text
# terms.txt, used with SANAD_GLOSSARY=terms.txt
gym, fitness = نادي, لياقة
canteen, cafeteria = مقصف, كافتيريا
```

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

`scripts/eval_retrieval.py` indexes `eval/corpus` and runs 54 labelled
questions against it. The corpus is four policies of a fictional company,
written for this project in the style of real Gulf HR and finance documents
(document numbers, numbered clauses, approval chains, SAR and AED amounts):
an English travel and expenses policy (Markdown), an Arabic leave policy
(DOCX), an Arabic remote-work policy (PDF) and a mixed Arabic and English new
joiner guide, 31 chunks in all. Of the questions, 25 are answered by a
document in the same language (15 Arabic, 10 English), 19 are cross-lingual
(an English question answered by an Arabic clause, or the reverse) and 10 are
not answered by the documents. A hit is a retrieved chunk from the labelled
document that contains the labelled evidence phrase; the script stops if a
label's phrase is in no chunk, so a typo cannot pass as a retrieval miss.

Measured with the default settings (hashing embedder, built-in glossary,
dense weight 0.5, no re-ranker) on an x86_64 container, Python 3.13; median
search latency under 1 ms. No model is involved, so `make eval` reproduces
these numbers exactly. The v0.1 column is the v0.1.0 code run on the same 54
questions.

**Hybrid retrieval, v0.1 → v0.2**

| Questions | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Same-language, Arabic (15) | 0.73 → 0.87 | 1.00 → 0.93 | 1.00 → 1.00 | 0.87 → 0.91 |
| Same-language, English (10) | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 |
| Cross-lingual (19) | 0.05 → 0.89 | 0.11 → 1.00 | 0.11 → 1.00 | 0.09 → 0.94 |
| All answerable (44) | 0.50 → 0.91 | 0.61 → 0.98 | 0.61 → 1.00 | 0.56 → 0.94 |

**v0.2 by retriever** (hit@1 / hit@3 / MRR@10)

| Retrieval | Arabic (15) | English (10) | Cross-lingual (19) | All (44) |
|---|---:|---:|---:|---:|
| BM25 | 0.87 / 1.00 / 0.92 | 1.00 / 1.00 / 1.00 | 0.95 / 1.00 / 0.97 | 0.93 / 1.00 / 0.96 |
| Dense (hashed n-grams) | 0.60 / 0.80 / 0.71 | 1.00 / 1.00 / 1.00 | 0.68 / 0.89 / 0.79 | 0.73 / 0.89 / 0.81 |
| Hybrid | 0.87 / 0.93 / 0.91 | 1.00 / 1.00 / 1.00 | 0.89 / 1.00 / 0.94 | 0.91 / 0.98 / 0.94 |
| Hybrid + proximity re-ranker | 0.87 / 1.00 / 0.92 | 1.00 / 1.00 / 1.00 | 0.89 / 1.00 / 0.94 | 0.91 / 1.00 / 0.95 |

Turning single changes off on top of v0.2 (hybrid hit@1):

| Run | Arabic | Cross-lingual | All |
|---|---:|---:|---:|
| v0.2 defaults | 0.87 | 0.89 | 0.91 |
| `--no-glossary` | 0.87 | 0.05 | 0.55 |
| `--dense-weight 1` (v0.1's equal fusion) | 0.73 | 0.79 | 0.82 |

**Decline threshold.** Questions declined before any answerer runs, for the
hybrid top 5, v0.1 → v0.2:

| `min_evidence` | unanswerable | same-language | cross-lingual |
|---:|---:|---:|---:|
| 0.30 | 8/10 → 7/10 | 0/25 → 0/25 | 13/19 → 0/19 |
| 0.35 | 9/10 → 7/10 | 0/25 → 0/25 | 15/19 → 0/19 |
| **0.40** | **9/10 → 8/10** | **1/25 → 0/25** | **17/19 → 1/19** |
| 0.45 | 9/10 → 8/10 | 2/25 → 0/25 | 19/19 → 3/19 |
| 0.50 | 9/10 → 9/10 | 3/25 → 3/25 | 19/19 → 5/19 |

**Answers.** Answerable questions whose extractive answer cites at least one
passage holding the evidence (new in v0.2, so there is no v0.1 figure):
15/15 Arabic, 10/10 English, 17/19 cross-lingual, 42/44 in all. Before the
extractive answerer used the glossary it was 8/19 cross-lingual, and with
`--no-glossary` (retrieval and answers) it is 1/19.

What these numbers say:

- Cross-lingual questions now work offline, and almost all of it is the
  glossary: without it, cross-lingual hit@1 is 0.05. The glossary and the
  questions were written by the same person for this corpus, so expect less
  on other documents; vocabulary the glossary lacks still fails, which is
  what the optional Claude translation is for. That path has not been
  measured, because the build environment has no API key.
- The v0.1 regression where hybrid ranked short Arabic questions below BM25
  alone is gone at hit@1 (0.73 → 0.87), from weighting the embedding ranking
  at half of BM25. With the hashing embedder BM25 alone is still as good or
  better everywhere on this set; hybrid stays the default for paraphrase and
  for a neural embedder, neither of which this set measures.
- Arabic hybrid hit@3 fell from 1.00 to 0.93, and BM25 hit@1 from 1.00 to
  0.87. Both come from the remote-work PDF: v0.1 indexed its mixed Arabic and
  Latin lines with the runs in the wrong order, the repaired text chunks
  differently, and two questions (q13, q47) no longer find their clause
  first because a neighbouring chunk shares their words; q13 is at rank 5
  in hybrid. The proximity re-ranker brings hit@3 back to 1.00 but is off by
  default: one question is too little evidence.
- Two of the ten unanswerable questions are answered at the default
  threshold, against one in v0.1. q53 (overtime pay, in Arabic) was already
  missed. q30 (company cars for managers) now retrieves the travel policy's
  clause on car rental and personal cars, which shares "car" and "company"
  through the glossary. The gain on cross-lingual questions, from 17 of 19
  declined to 1, outweighs it, and 0.50 would decline 3 same-language
  questions, so the default stays at 0.4; recalibrate on your own documents.
- The sentence-transformers embedder and the cross-encoder re-ranker were not
  evaluated because the build environment has no model downloads.

## Design notes

- **Hybrid retrieval with weighted rank fusion.** BM25 carries exact terms
  (amounts, system names, Arabic stems); the dense side catches paraphrase
  and spelling variation. Reciprocal rank fusion (k=60) combines rankings
  without calibrating two unrelated score scales. The embedding ranking
  counts half as much as BM25's (`SANAD_DENSE_WEIGHT`): at equal weight the
  offline embedder's weaker ranking pulled its own picks above BM25's first
  hit on short Arabic questions.
- **Cross-lingual search through the glossary, not the embedder.** A hashed
  n-gram embedder shares no features between scripts. Instead each query
  word's glossary translations join its group of alternative readings, so
  BM25 scores a word by its best reading in either language and the
  evidence score counts it once. Each translation is credited to one query
  word, and multi-word translations only feed the embedder, so "overtime"
  does not match every passage that mentions work. On the dense side, each
  chunk is compared with the question in the chunk's language: the question
  itself, or its translation. Mixing both into one query vector cut
  same-language Arabic dense hit@1 from 0.73 to 0.27 in testing.
- **Alternative readings instead of a stemmer guess.** Arabic clitics are
  ambiguous without a lexicon: the و in وظيفة is a root letter, in وبدل it is
  "and". Each token keeps every plausible stem as a group, and BM25 counts the
  best-matching reading once. This avoids pulling in a morphological analyser
  while handling the common cases. Broken plurals (أيام → يوم) use a small
  table.
- **Evidence gate before generation.** The evidence score is the larger of
  IDF-weighted term coverage and cosine similarity for the best passage.
  Weighting by IDF stops questions made of common words ("policy",
  "employees") from looking well supported. A word's weight comes from the
  first of its readings the corpus contains, so an English translation that
  is rare only because little of the corpus is English does not make the
  Arabic word look rare. Declining is cheaper and safer than asking a model
  to refuse.
- **Repairing PDF text order instead of replacing the extractor.** pypdf
  reverses each right-to-left run it reads and keeps the runs in stream
  order. PDFs written in visual order (Chromium, for one) come out with the
  runs of a mixed line in reverse; PDFs written in logical order come out
  with each Arabic word spelled backwards. `ingest/bidi.py` detects each
  case from signals that are reliable in Arabic text (ة and ى only end
  words, ال only starts them; a number or Latin word glued to the end of an
  Arabic word) and repairs a page only when the reversed pattern outnumbers
  the normal one. pdfminer.six was tried and returns this corpus's PDF in
  full visual order.
- **Re-ranking as a separate, optional stage.** A re-ranker sees the top 20
  fused candidates and the question together. The offline one prefers
  passages where the question's words occur within 30 words of each other,
  fused with the incoming order rather than replacing it. A cross-encoder
  plugs into the same protocol.
- **Citations are verified, not trusted.** The prompt asks for `[n]` markers
  only from the numbered sources. Afterwards, Arabic-Indic digits and grouped
  forms (`[1، 3]`) are normalised, unknown numbers are removed with a warning,
  and an uncited answer is flagged.
- **Content-addressed storage.** A document id is a hash of its bytes and
  chunk ids hash the document, position and text, so re-uploading is a no-op
  and the vector file can be reconciled against SQLite on startup (stale
  vectors dropped, missing ones embedded). Uploads are kept, so `reindex`
  can apply a parser fix to documents already in the library; it swaps a
  document's chunks in one transaction and one index update.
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

- **Arabic PDF repair is a heuristic.** It handles the two orderings pypdf
  produces for the PDFs tested here (one made by Chromium in visual order,
  one in logical order), and leaves a page alone when the reversed pattern
  is not clearly there. Other generators may scramble text in ways it does not
  detect. Scanned PDFs need OCR, which is not included. Documents uploaded
  before v0.2 were indexed without the repair and without keeping the
  upload, so they must be uploaded again to benefit.
- **Offline cross-lingual search is only as good as the glossary.** The
  built-in one has 581 terms for HR, payroll, travel, expenses and IT. Words
  outside it do not cross languages unless Claude translation is on
  (`SANAD_QUERY_TRANSLATOR=claude`), and its effect has not been measured.
  Company-specific terms can be added with `SANAD_GLOSSARY`.
- **Light stemming, not morphology.** Irregular forms beyond the broken-plural
  table and weak-root verbs will miss. English uses a plural-only S-stemmer.
- **Single process.** The corpus lives in one process with an in-memory
  index, and so do the rate limiter's counters; run one worker per data
  directory, and stop the server before `sanad reindex`. Each upload
  rewrites the vector file, which is fine for thousands of chunks and slow
  for millions. Behind a reverse proxy the rate limit applies to the proxy's
  address unless uvicorn trusts its forwarding headers.
- **The Claude paths are tested against recorded responses only.** Streaming,
  refusal, error and citation handling for answers, and the translation
  request and its failure modes, are covered with a mock HTTP transport; no
  live model call was made while building this. Whether the system prompts
  clear the model's minimum cacheable length has not been checked against
  the API; `cache_read_input_tokens` in the logs will show it.
- **One API key, no users.** `SANAD_API_KEY` gates the document and question
  routes as a whole; there are no per-user permissions or collections.
- **The decline threshold and the fusion weight were tuned on 54
  questions** written alongside the glossary. Recalibrate both with
  `scripts/eval_retrieval.py` on your own documents, and again after
  switching embedders.

## Roadmap

- OCR fallback for scanned PDFs
- Measure the multilingual embedder, the cross-encoder re-ranker and Claude
  query translation on the cross-lingual set
- Answer faithfulness checks for generated answers, beyond whether they cite
  a passage that holds the evidence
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
