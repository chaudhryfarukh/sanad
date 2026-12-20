from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sanad.answering.base import AnswerLanguage, Passage
from sanad.api import create_app
from sanad.config import Settings
from sanad.errors import AnswerUnavailable
from tests.factories import make_pdf

MD = "text/markdown"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(Settings(data_dir=tmp_path, max_upload_mb=1))
    with TestClient(app) as c:
        yield c


def upload(client: TestClient, name: str, data: bytes, content_type: str = MD) -> Any:
    return client.post("/documents", files={"file": (name, data, content_type)})


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for frame in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class Broken:
    name = "broken"

    def stream(
        self, question: str, passages: Sequence[Passage], language: AnswerLanguage
    ) -> Iterator[str]:
        yield "Partial"
        raise AnswerUnavailable("the answering model is rate limited; try again")


def test_health(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 0
    assert body["answerer"] == "extractive"
    assert body["embedder"].startswith("hashing")


def test_index_page_is_served_with_a_csp(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_request_id_is_echoed(client: TestClient) -> None:
    assert (
        client.get("/healthz", headers={"x-request-id": "abc123"}).headers["x-request-id"]
        == "abc123"
    )


def test_unusual_request_ids_are_replaced(client: TestClient) -> None:
    for sent in ("a" * 65, "<script>", "id with spaces"):
        echoed = client.get("/healthz", headers={"x-request-id": sent}).headers["x-request-id"]
        assert echoed != sent
        assert len(echoed) == 16


class TestErrors:
    @pytest.mark.parametrize(
        ("method", "path", "status", "code"),
        [
            ("GET", "/nope", 404, "not_found"),
            ("PUT", "/documents", 405, "method_not_allowed"),
            ("DELETE", "/documents/nope", 404, "not_found"),
        ],
    )
    def test_every_error_has_one_shape(
        self, client: TestClient, method: str, path: str, status: int, code: str
    ) -> None:
        response = client.request(method, path, headers={"x-request-id": "req-1"})
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert response.json()["error"]["request_id"] == "req-1"
        assert response.headers["x-request-id"] == "req-1"

    def test_method_not_allowed_lists_the_allowed_methods(self, client: TestClient) -> None:
        assert "GET" in client.put("/documents").headers["allow"]

    def test_malformed_json(self, client: TestClient) -> None:
        response = client.post(
            "/ask", content=b"{bad", headers={"content-type": "application/json"}
        )
        assert response.status_code == 422
        assert response.json()["error"]["message"] == "body: not valid JSON"

    def test_a_crash_answers_500_without_details(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        class Crashing:
            name = "crashing"

            def stream(
                self, question: str, passages: Sequence[Passage], language: AnswerLanguage
            ) -> Iterator[str]:
                raise RuntimeError("secret internals")

        app = create_app(Settings(data_dir=tmp_path), answerer=Crashing())
        with TestClient(app, raise_server_exceptions=False) as client:
            upload(client, "leave.md", b"Annual leave is 21 days.")
            response = client.post(
                "/ask", json={"question": "annual leave days"}, headers={"x-request-id": "r9"}
            )
        assert response.status_code == 500
        assert response.json() == {
            "error": {"code": "internal_error", "message": "internal error", "request_id": "r9"}
        }
        assert response.headers["x-request-id"] == "r9"
        (record,) = [r for r in caplog.records if r.message == "unhandled error"]
        assert getattr(record, "request_id", None) == "r9"
        assert "secret internals" in caplog.text


class TestDocuments:
    def test_upload_list_delete(self, client: TestClient, leave_policy_md: bytes) -> None:
        created = upload(client, "leave.md", leave_policy_md)
        assert created.status_code == 201
        document = created.json()["document"]
        assert created.json()["created"] is True
        assert document["filename"] == "leave.md"
        assert document["lang"] == "mixed"
        assert document["chunk_count"] == 3

        assert [d["id"] for d in client.get("/documents").json()] == [document["id"]]
        assert client.delete(f"/documents/{document['id']}").status_code == 204
        assert client.get("/documents").json() == []
        missing = client.delete(f"/documents/{document['id']}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "not_found"

    def test_reupload_returns_200_and_the_same_document(
        self, client: TestClient, leave_policy_md: bytes
    ) -> None:
        first = upload(client, "leave.md", leave_policy_md).json()["document"]
        again = upload(client, "copy.md", leave_policy_md, "application/octet-stream")
        assert again.status_code == 200
        assert again.json() == {"document": first, "created": False}

    def test_pdf_upload(self, client: TestClient) -> None:
        response = upload(client, "handbook.pdf", make_pdf(["One.", "Two."]), "application/pdf")
        assert response.status_code == 201
        assert response.json()["document"]["page_count"] == 2

    @pytest.mark.parametrize(
        ("name", "data", "status", "code"),
        [
            ("photo.png", b"\x89PNG", 415, "unsupported_document"),
            ("fake.pdf", b"<html>", 415, "unsupported_document"),
            ("scan.pdf", make_pdf([""]), 422, "empty_document"),
            ("blank.md", b"   ", 422, "empty_document"),
        ],
    )
    def test_rejections(
        self, client: TestClient, name: str, data: bytes, status: int, code: str
    ) -> None:
        response = upload(client, name, data, "application/octet-stream")
        assert response.status_code == status
        assert response.json()["error"]["code"] == code

    def test_oversized_upload_rejected_from_content_length(self, client: TestClient) -> None:
        response = upload(client, "big.txt", b"a " * 1024 * 1024)
        assert response.status_code == 413
        assert response.json()["error"]["message"] == "uploads are limited to 1 MB"

    def test_oversized_upload_rejected_while_reading(self, client: TestClient) -> None:
        # Just over the limit but within the multipart allowance, so only the
        # streaming read can catch it.
        response = upload(client, "big.txt", b"a" * (1024 * 1024 + 10))
        assert response.status_code == 413

    def test_filename_directories_are_stripped(
        self, client: TestClient, leave_policy_md: bytes
    ) -> None:
        response = upload(client, "../../etc/سياسة.md", leave_policy_md)
        assert response.json()["document"]["filename"] == "سياسة.md"

    def test_missing_file_field(self, client: TestClient) -> None:
        response = client.post("/documents", data={"nope": "x"})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"


class TestAsk:
    @pytest.fixture(autouse=True)
    def _documents(self, client: TestClient, leave_policy_md: bytes) -> None:
        upload(client, "leave.md", leave_policy_md)

    def test_arabic_question_gets_a_cited_arabic_answer(self, client: TestClient) -> None:
        response = client.post("/ask", json={"question": "كم مدة الإجازة السنوية؟"})
        assert response.status_code == 200
        body = response.json()
        assert body["language"] == "ar"
        assert body["declined"] is False
        assert "٢١ يوماً" in body["answer"]
        assert body["citations"] == [1]
        cited = body["sources"][0]
        assert cited["cited"] is True
        assert cited["filename"] == "leave.md"
        assert cited["section"] == "سياسة الإجازات › الإجازة السنوية"
        assert cited["page_start"] == 1

    def test_unrelated_question_is_declined(self, client: TestClient) -> None:
        body = client.post("/ask", json={"question": "What is the dress code in Berlin?"}).json()
        assert body["declined"] is True
        assert body["decline_reason"] == "weak_evidence"
        assert body["citations"] == []

    @pytest.mark.parametrize(
        "payload",
        [{"question": "   "}, {"question": ""}, {"question": "ok", "top_k": 0}, {}],
    )
    def test_invalid_requests(self, client: TestClient, payload: dict[str, Any]) -> None:
        response = client.post("/ask", json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"

    def test_streaming(self, client: TestClient) -> None:
        response = client.post(
            "/ask", json={"question": "Can employees work remotely?", "stream": True}
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.text)
        kinds = [kind for kind, _ in events]
        assert kinds[0] == "sources"
        assert kinds[-1] == "done"
        assert set(kinds[1:-1]) == {"token"}
        streamed = "".join(data["text"] for kind, data in events if kind == "token")
        assert streamed == events[-1][1]["answer"]
        assert "two days a week" in streamed


class TestAnswerFailures:
    @pytest.fixture
    def broken(self, tmp_path: Path, leave_policy_md: bytes) -> Iterator[TestClient]:
        app = create_app(Settings(data_dir=tmp_path), answerer=Broken())
        with TestClient(app) as c:
            upload(c, "leave.md", leave_policy_md)
            yield c

    def test_json_request_gets_502(self, broken: TestClient) -> None:
        response = broken.post("/ask", json={"question": "Can employees work remotely?"})
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "answer_unavailable"

    def test_stream_ends_with_an_error_event(self, broken: TestClient) -> None:
        response = broken.post(
            "/ask", json={"question": "Can employees work remotely?", "stream": True}
        )
        events = parse_sse(response.text)
        assert [kind for kind, _ in events] == ["sources", "token", "error"]
        assert events[-1][1]["message"] == "the answering model is rate limited; try again"


def test_state_survives_restart(tmp_path: Path, leave_policy_md: bytes) -> None:
    with TestClient(create_app(Settings(data_dir=tmp_path))) as first:
        upload(first, "leave.md", leave_policy_md)
    with TestClient(create_app(Settings(data_dir=tmp_path))) as second:
        assert second.get("/healthz").json()["documents"] == 1
        body = second.post("/ask", json={"question": "كم مدة الإجازة السنوية؟"}).json()
        assert body["citations"] == [1]


def test_reindex_endpoint(client: TestClient, tmp_path: Path, leave_policy_md: bytes) -> None:
    document = upload(client, "leave.md", leave_policy_md).json()["document"]
    rebuilt = client.post(f"/documents/{document['id']}/reindex")
    assert rebuilt.status_code == 200
    assert rebuilt.json() == document

    (tmp_path / "originals" / document["id"]).unlink()
    missing = client.post(f"/documents/{document['id']}/reindex")
    assert missing.status_code == 409
    assert missing.json()["error"]["code"] == "original_missing"
    assert client.post("/documents/nope/reindex").status_code == 404


class TestApiKey:
    KEY = "test-key-0123456789abcdef"

    @pytest.fixture
    def locked(self, tmp_path: Path) -> Iterator[TestClient]:
        with TestClient(create_app(Settings(data_dir=tmp_path, api_key=self.KEY))) as c:
            yield c

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/documents"),
            ("POST", "/documents"),
            ("DELETE", "/documents/x"),
            ("POST", "/documents/x/reindex"),
            ("POST", "/ask"),
        ],
    )
    @pytest.mark.parametrize("authorization", [None, "Bearer wrong-key", "Basic dXNlcjpwYXNz"])
    def test_data_routes_need_the_key(
        self, locked: TestClient, method: str, path: str, authorization: str | None
    ) -> None:
        headers = {"authorization": authorization} if authorization else {}
        response = locked.request(method, path, headers=headers, json={"question": "q"})
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["www-authenticate"] == "Bearer"

    def test_the_key_opens_them(self, locked: TestClient, leave_policy_md: bytes) -> None:
        auth = {"authorization": f"Bearer {self.KEY}"}
        files = {"file": ("leave.md", leave_policy_md, MD)}
        assert locked.post("/documents", files=files, headers=auth).status_code == 201
        assert len(locked.get("/documents", headers=auth).json()) == 1
        answer = locked.post("/ask", json={"question": "كم مدة الإجازة السنوية؟"}, headers=auth)
        assert answer.status_code == 200

    def test_health_and_the_page_stay_open(self, locked: TestClient) -> None:
        assert locked.get("/healthz").status_code == 200
        assert locked.get("/").status_code == 200

    def test_openapi_declares_the_scheme(self, locked: TestClient) -> None:
        schema = locked.get("/openapi.json").json()
        assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
        assert schema["paths"]["/ask"]["post"]["security"] == [{"HTTPBearer": []}]


class TestLimits:
    def test_questions_are_rate_limited_per_client(self, tmp_path: Path) -> None:
        settings = Settings(data_dir=tmp_path, rate_limit_per_minute=2)
        with TestClient(create_app(settings)) as client:
            statuses = [client.post("/ask", json={"question": "q"}).status_code for _ in range(3)]
            limited = client.post("/ask", json={"question": "q"})
            assert client.get("/documents").status_code == 200
        assert statuses == [200, 200, 429]
        assert limited.json()["error"]["code"] == "rate_limited"
        assert limited.headers["retry-after"] == "30"

    def test_requests_without_the_key_do_not_use_the_allowance(self, tmp_path: Path) -> None:
        key = "k" * 16
        settings = Settings(data_dir=tmp_path, rate_limit_per_minute=1, api_key=key)
        with TestClient(create_app(settings)) as client:
            for _ in range(3):
                assert client.post("/ask", json={"question": "q"}).status_code == 401
            ok = client.post(
                "/ask", json={"question": "q"}, headers={"authorization": f"Bearer {key}"}
            )
        assert ok.status_code == 200

    def test_oversized_json_is_refused_before_parsing(self, client: TestClient) -> None:
        body = json.dumps({"question": "x" * 40_000}).encode()
        response = client.post("/ask", content=body, headers={"content-type": "application/json"})
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"

    def test_json_of_unknown_length_is_refused(self, client: TestClient) -> None:
        def chunks() -> Iterator[bytes]:
            yield b'{"question": "annual leave"}'

        response = client.post(
            "/ask", content=chunks(), headers={"content-type": "application/json"}
        )
        assert response.status_code == 411
        assert response.json()["error"]["code"] == "length_required"


def test_openapi_documents_examples_and_one_error_shape(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert schema["components"]["schemas"]["AskIn"]["examples"][0]["question"]
    assert schema["components"]["schemas"]["AnswerOut"]["examples"][0]["citations"] == [1]
    ask = schema["paths"]["/ask"]["post"]["responses"]
    assert "text/event-stream" in ask["200"]["content"]
    error_schemas = {
        response["content"]["application/json"]["schema"]["$ref"]
        for operations in schema["paths"].values()
        for operation in operations.values()
        for status, response in operation["responses"].items()
        if int(status) >= 400
    }
    assert error_schemas == {"#/components/schemas/ErrorOut"}
