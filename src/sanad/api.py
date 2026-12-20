"""HTTP API and the static web UI."""

from __future__ import annotations

import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path, PurePath
from typing import Annotated, Any

import anthropic
from fastapi import Depends, FastAPI, File, Request, Response, Security, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from sanad import __version__
from sanad.answering.base import Answerer
from sanad.answering.claude import ClaudeAnswerer
from sanad.answering.extractive import ExtractiveAnswerer
from sanad.config import Settings
from sanad.corpus import Corpus
from sanad.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from sanad.errors import (
    AnswerUnavailable,
    DocumentNotFound,
    DocumentTooLarge,
    EmptyDocument,
    OriginalMissing,
    RateLimited,
    SanadError,
    Unauthorized,
    UnsupportedDocument,
)
from sanad.limits import RateLimiter
from sanad.qa import Answer, DoneEvent, Event, Source, SourcesEvent, TokenEvent, ask_stream
from sanad.rerank import CrossEncoderReranker, ProximityReranker, Reranker
from sanad.store import Document
from sanad.text.glossary import Glossary
from sanad.translate import ClaudeTranslator, QueryTranslator

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
_READ_CHUNK = 1024 * 1024
# Multipart framing around the file; generous so honest uploads near the
# limit are not rejected by the Content-Length pre-check.
_MULTIPART_OVERHEAD = 64 * 1024
# A question is at most 2,000 characters; this leaves room for JSON escaping.
_MAX_JSON_BYTES = 32 * 1024

_ERROR_STATUS: dict[type[SanadError], tuple[int, str]] = {
    UnsupportedDocument: (status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported_document"),
    DocumentTooLarge: (status.HTTP_413_CONTENT_TOO_LARGE, "document_too_large"),
    EmptyDocument: (status.HTTP_422_UNPROCESSABLE_CONTENT, "empty_document"),
    DocumentNotFound: (status.HTTP_404_NOT_FOUND, "not_found"),
    OriginalMissing: (status.HTTP_409_CONFLICT, "original_missing"),
    Unauthorized: (status.HTTP_401_UNAUTHORIZED, "unauthorized"),
    RateLimited: (status.HTTP_429_TOO_MANY_REQUESTS, "rate_limited"),
    AnswerUnavailable: (status.HTTP_502_BAD_GATEWAY, "answer_unavailable"),
}


class DocumentOut(BaseModel):
    id: str
    filename: str
    media_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    lang: str
    created_at: datetime

    @classmethod
    def of(cls, document: Document) -> DocumentOut:
        return cls(
            id=document.id,
            filename=document.filename,
            media_type=document.media_type,
            size_bytes=document.size_bytes,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            lang=document.lang,
            created_at=document.created_at,
        )


class UploadOut(BaseModel):
    document: DocumentOut
    created: bool


class SourceOut(BaseModel):
    n: int
    cited: bool
    document_id: str
    chunk_id: str
    filename: str
    section: str | None
    page_start: int
    page_end: int
    lang: str
    text: str
    score: float
    coverage: float
    similarity: float
    bm25_rank: int | None
    dense_rank: int | None

    @classmethod
    def of(cls, source: Source) -> SourceOut:
        hit, chunk = source.hit, source.hit.chunk
        return cls(
            n=source.number,
            cited=source.cited,
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            filename=chunk.filename,
            section=chunk.section,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            lang=chunk.lang,
            text=chunk.text,
            score=round(hit.score, 5),
            coverage=round(hit.coverage, 3),
            similarity=round(hit.similarity, 3),
            bm25_rank=hit.bm25_rank,
            dense_rank=hit.dense_rank,
        )


# Examples for the OpenAPI page, taken from a real run over eval/corpus with
# the extractive answerer (sources trimmed to one).
_SOURCE_EXAMPLE: dict[str, Any] = {
    "n": 1,
    "cited": True,
    "document_id": "01ea3f2d2f172ba703e0b290",
    "chunk_id": "3fad2124db8e4c23ae8886d5",
    "filename": "FIN-POL-004-travel-and-expenses.md",
    "section": "Business Travel and Expenses Policy › 4. Hotels",
    "page_start": 1,
    "page_end": 1,
    "lang": "en",
    "text": (
        "4.1 Book hotels through the travel desk. The nightly limits below exclude VAT, "
        "the Tourism Dirham and municipality fees:\nRiyadh and Jeddah: SAR 900 per night\n"
        "Dubai and Abu Dhabi: AED 950 per night\n..."
    ),
    "score": 0.02459,
    "coverage": 1.0,
    "similarity": 0.246,
    "bm25_rank": 1,
    "dense_rank": 1,
}


class AnswerOut(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "question": "What is the hotel limit in Dubai?",
                    "language": "en",
                    "answer": (
                        "The nightly limits below exclude VAT, the Tourism Dirham and "
                        "municipality fees: [1] Dubai and Abu Dhabi: AED 950 per night [1]"
                    ),
                    "declined": False,
                    "decline_reason": None,
                    "citations": [1],
                    "sources": [_SOURCE_EXAMPLE],
                    "warnings": [],
                    "answerer": "extractive",
                    "timings_ms": {"retrieval": 1, "total": 2},
                }
            ]
        }
    )

    question: str
    language: str
    answer: str
    declined: bool
    decline_reason: str | None
    citations: list[int]
    sources: list[SourceOut]
    warnings: list[str]
    answerer: str
    timings_ms: dict[str, int]

    @classmethod
    def of(cls, answer: Answer) -> AnswerOut:
        return cls(
            question=answer.question,
            language=answer.language,
            answer=answer.text,
            declined=answer.declined,
            decline_reason=answer.decline_reason,
            citations=[s.number for s in answer.citations],
            sources=[SourceOut.of(s) for s in answer.sources],
            warnings=answer.warnings,
            answerer=answer.answerer,
            timings_ms=answer.timings_ms,
        )


class AskIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"question": "What is the hotel limit in Dubai?"},
                {"question": "كم يوماً للإجازة السنوية؟", "top_k": 5, "stream": True},
            ]
        }
    )

    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Passages to retrieve")
    stream: bool = Field(default=False, description="Answer as Server-Sent Events")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ErrorBody(BaseModel):
    code: str = Field(examples=["not_found"])
    message: str = Field(examples=["no document with id 01ea3f2d2f172ba703e0b290"])
    request_id: str | None = Field(default=None, examples=["5f0c2a9d81b34e07"])


class ErrorOut(BaseModel):
    """The shape of every error response."""

    error: ErrorBody


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI entries for the error responses a route can give."""
    return {s: {"model": ErrorOut, "description": _ERROR_DOCS[s]} for s in statuses}


_ERROR_DOCS = {
    401: "Missing or wrong API key (only when SANAD_API_KEY is set)",
    404: "No document with this id",
    409: "The document's upload was not kept; upload it again",
    411: "The request did not declare its length",
    413: "The upload or request body is over the limit",
    415: "Not a readable PDF, DOCX, TXT or Markdown file",
    422: "Invalid input, or a document with no extractable text",
    429: "Over the rate limit; see Retry-After",
    502: "The answering model failed",
}


class HealthOut(BaseModel):
    status: str
    version: str
    documents: int
    chunks: int
    embedder: str
    answerer: str


def build_corpus(settings: Settings) -> Corpus:
    return Corpus(
        settings.data_dir,
        build_embedder(settings),
        max_pages=settings.max_pages,
        glossary=build_glossary(settings),
        dense_weight=settings.dense_weight,
        reranker=build_reranker(settings),
        translator=build_translator(settings),
    )


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "st":
        return SentenceTransformerEmbedder(settings.st_model)
    return HashingEmbedder()


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "proximity":
        return ProximityReranker()
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    return None


def build_translator(settings: Settings) -> QueryTranslator | None:
    if settings.query_translator != "claude":
        return None
    # Every search waits for the translation, and the glossary still works
    # without it, so give up sooner than the answerer does.
    client = anthropic.Anthropic(timeout=min(settings.llm_timeout_s, 10.0), max_retries=1)
    return ClaudeTranslator(client, model=settings.claude_model)


def build_glossary(settings: Settings) -> Glossary | None:
    if settings.glossary == "off":
        return None
    return Glossary.load(*([Path(settings.glossary)] if settings.glossary else []))


def build_answerer(settings: Settings) -> Answerer:
    if settings.answerer == "claude":
        # Credentials resolve the SDK's usual way: ANTHROPIC_API_KEY, or a
        # profile from `ant auth login`.
        client = anthropic.Anthropic(timeout=settings.llm_timeout_s, max_retries=2)
        return ClaudeAnswerer(
            client,
            model=settings.claude_model,
            effort=settings.claude_effort,
            max_tokens=settings.claude_max_tokens,
        )
    return ExtractiveAnswerer(glossary=build_glossary(settings))


def create_app(settings: Settings | None = None, *, answerer: Answerer | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        corpus = build_corpus(settings)
        app.state.corpus = corpus
        app.state.answerer = answerer or build_answerer(settings)
        log.info(
            "sanad ready",
            extra={
                "embedder": corpus.embedder_name,
                "answerer": app.state.answerer.name,
                **corpus.stats(),
            },
        )
        try:
            yield
        finally:
            corpus.close()

    app = FastAPI(title="sanad", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id", "")
        if not _REQUEST_ID.fullmatch(request_id):
            # Client ids end up in logs and responses; accept only plain ones.
            request_id = uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        if rejected := _check_size(request, settings):
            return rejected
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        response.headers["x-content-type-options"] = "nosniff"
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return response

    _add_error_handlers(app)

    protected = [Depends(_key_check(settings.api_key))]
    # Applied after the key check, so requests without the key do not use
    # up a client's allowance.
    limited = [*protected, Depends(_rate_check(RateLimiter(settings.rate_limit_per_minute)))]

    def corpus_of(request: Request) -> Corpus:
        corpus: Corpus = request.app.state.corpus
        return corpus

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={
                "content-security-policy": (
                    "default-src 'self'; img-src 'self' data:; object-src 'none'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                )
            },
        )

    @app.get("/healthz")
    def healthz(request: Request) -> HealthOut:
        stats = corpus_of(request).stats()
        return HealthOut(
            status="ok",
            version=__version__,
            documents=stats["documents"],
            chunks=stats["chunks"],
            embedder=corpus_of(request).embedder_name,
            answerer=request.app.state.answerer.name,
        )

    @app.get("/documents", dependencies=protected, responses=_errors(401))
    def list_documents(request: Request) -> list[DocumentOut]:
        return [DocumentOut.of(d) for d in corpus_of(request).documents()]

    @app.post(
        "/documents",
        status_code=status.HTTP_201_CREATED,
        dependencies=limited,
        responses={
            200: {"model": UploadOut, "description": "The same bytes were already indexed"},
            **_errors(401, 413, 415, 422, 429),
        },
    )
    def upload(
        request: Request, response: Response, file: Annotated[UploadFile, File()]
    ) -> UploadOut:
        data = _read_limited(file, settings.max_upload_bytes)
        filename = _safe_filename(file.filename)
        document, created = corpus_of(request).add(filename, data)
        if not created:
            response.status_code = status.HTTP_200_OK
        return UploadOut(document=DocumentOut.of(document), created=created)

    @app.delete(
        "/documents/{document_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        dependencies=protected,
        responses=_errors(401, 404, 422),
    )
    def delete_document(request: Request, document_id: str) -> Response:
        corpus_of(request).delete(document_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post(
        "/documents/{document_id}/reindex",
        dependencies=limited,
        responses=_errors(401, 404, 409, 422, 429),
    )
    def reindex_document(request: Request, document_id: str) -> DocumentOut:
        """Extract and index the document again from its kept upload, for
        example after an upgrade that improves a parser."""
        return DocumentOut.of(corpus_of(request).reindex(document_id))

    @app.post(
        "/ask",
        response_model=AnswerOut,
        dependencies=limited,
        responses={
            200: {
                "description": "The answer as JSON, or with `stream: true` as Server-Sent "
                "Events: `sources`, then `token` events, then `done` with the answer",
                "content": {"text/event-stream": {}},
            },
            **_errors(401, 411, 413, 422, 429, 502),
        },
    )
    def ask(request: Request, body: AskIn) -> Response:
        events = ask_stream(
            corpus_of(request),
            request.app.state.answerer,
            body.question,
            top_k=body.top_k or settings.top_k,
            min_evidence=settings.min_evidence,
        )
        if body.stream:
            return StreamingResponse(
                _sse(events),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        for event in events:
            if isinstance(event, DoneEvent):
                return JSONResponse(AnswerOut.of(event.answer).model_dump(mode="json"))
        raise AssertionError("ask_stream ended without a DoneEvent")

    return app


def _check_size(request: Request, settings: Settings) -> JSONResponse | None:
    """Refuse oversized bodies from their declared length, before Starlette
    reads them: uploads are spooled to disk, and JSON is parsed in memory.
    Chunked uploads are capped while reading instead."""
    if request.method != "POST":
        return None
    declared = _declared_length(request)
    if (
        request.url.path == "/documents"
        and declared > settings.max_upload_bytes + _MULTIPART_OVERHEAD
    ):
        message = f"uploads are limited to {settings.max_upload_mb} MB"
        return _error(413, "document_too_large", message, request)
    if request.url.path != "/ask":
        return None
    if "content-length" not in request.headers:
        return _error(411, "length_required", "send a Content-Length header", request)
    if declared > _MAX_JSON_BYTES:
        message = f"request bodies are limited to {_MAX_JSON_BYTES // 1024} KB"
        return _error(413, "request_too_large", message, request)
    return None


def _declared_length(request: Request) -> int:
    declared = request.headers.get("content-length", "")
    return int(declared) if declared.isdigit() else 0


def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read an upload, refusing as soon as it exceeds `limit` bytes; the
    Content-Length check alone is not enough for chunked requests."""
    buffer = bytearray()
    while chunk := file.file.read(_READ_CHUNK):
        buffer += chunk
        if len(buffer) > limit:
            raise DocumentTooLarge(f"uploads are limited to {limit // (1024 * 1024)} MB")
    return bytes(buffer)


def _safe_filename(name: str | None) -> str:
    """Display name for an upload: no directories, no control characters."""
    base = PurePath((name or "").replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if ch.isprintable()).strip()
    if not cleaned:
        raise UnsupportedDocument("upload has no filename")
    return cleaned[:255]


def _sse(events: Iterator[Event]) -> Iterator[str]:
    def frame(event: str, data: Any) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    try:
        for event in events:
            if isinstance(event, SourcesEvent):
                sources = [SourceOut.of(s).model_dump(mode="json") for s in event.sources]
                yield frame("sources", {"sources": sources})
            elif isinstance(event, TokenEvent):
                yield frame("token", {"text": event.text})
            else:
                yield frame("done", AnswerOut.of(event.answer).model_dump(mode="json"))
    except AnswerUnavailable as exc:
        # Headers are already sent, so the failure travels as an event.
        log.warning("answer failed mid-stream", extra={"error": str(exc)})
        yield frame("error", {"code": "answer_unavailable", "message": str(exc)})


def _add_error_handlers(app: FastAPI) -> None:
    # Every failure, including unknown routes and crashes, answers with the
    # same {"error": {...}} shape, so clients need one error path.
    @app.exception_handler(SanadError)
    async def sanad_error(request: Request, exc: SanadError) -> JSONResponse:
        code, name = _ERROR_STATUS.get(type(exc), (500, "internal_error"))
        response = _error(code, name, str(exc), request)
        if isinstance(exc, Unauthorized):
            response.headers["www-authenticate"] = "Bearer"
        if isinstance(exc, RateLimited):
            response.headers["retry-after"] = str(exc.retry_after)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "invalid_request", _describe(exc), request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        name = _HTTP_CODES.get(exc.status_code, "http_error")
        response = _error(exc.status_code, name, str(exc.detail).lower(), request)
        response.headers.update(exc.headers or {})
        return response

    @app.exception_handler(Exception)
    async def crash(request: Request, exc: Exception) -> JSONResponse:
        # The client gets only the request id; the log has the traceback
        # under the same id.
        request_id = getattr(request.state, "request_id", None)
        log.error("unhandled error", exc_info=exc, extra={"request_id": request_id})
        return _error(500, "internal_error", "internal error", request)


# Declared for the OpenAPI schema; `_key_check` decides whether a key is
# needed at all.
_bearer = HTTPBearer(auto_error=False, description="The server's SANAD_API_KEY, when it has one")


def _key_check(api_key: str) -> Callable[[HTTPAuthorizationCredentials | None], None]:
    def require_key(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)],
    ) -> None:
        if not api_key:
            return
        supplied = credentials.credentials if credentials else ""
        # Constant time, so response timing does not reveal a matching prefix.
        if not hmac.compare_digest(supplied.encode(), api_key.encode()):
            raise Unauthorized("missing or wrong API key")

    return require_key


def _rate_check(limiter: RateLimiter) -> Callable[[Request], None]:
    def limit(request: Request) -> None:
        # Behind a reverse proxy this is the proxy's address unless uvicorn
        # trusts its forwarding headers (FORWARDED_ALLOW_IPS).
        client = request.client.host if request.client else "unknown"
        if wait := limiter.acquire(client):
            raise RateLimited(wait)

    return limit


_HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _describe(exc: RequestValidationError) -> str:
    problems = []
    for e in exc.errors():
        if e["type"] == "json_invalid":
            problems.append("body: not valid JSON")
            continue
        where = ".".join(str(p) for p in e["loc"][1:]) or "body"
        problems.append(f"{where}: {e['msg']}")
    return "; ".join(problems)


def _error(
    status_code: int, code: str, message: str, request: Request | None = None
) -> JSONResponse:
    error = {"code": code, "message": message}
    request_id = getattr(request.state, "request_id", None) if request else None
    if request_id:
        error["request_id"] = request_id
    response = JSONResponse({"error": error}, status_code=status_code)
    if request_id:
        response.headers["x-request-id"] = request_id
    return response
