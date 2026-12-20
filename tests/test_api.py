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
