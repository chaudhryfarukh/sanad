from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from sanad.corpus import Corpus
from sanad.embeddings import HashingEmbedder
from sanad.text.glossary import Glossary
from sanad.translate import SYSTEM_PROMPT, ClaudeTranslator

Handler = Callable[[httpx2.Request], httpx2.Response]


def message(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 300, "output_tokens": 20},
    }


def translator(handler: Handler) -> ClaudeTranslator:
    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeTranslator(client, model="claude-sonnet-5-5")


class TestClaudeTranslator:
    @pytest.mark.parametrize(
        ("query", "target", "translation"),
        [
            (
                "Can I claim my gym membership?",
                "Arabic",
                "هل يمكنني استرداد اشتراك النادي الرياضي؟",
            ),
            ("هل يمكنني استرداد اشتراك النادي؟", "English", "Can I claim my gym membership?"),
        ],
    )
    def test_translates_into_the_other_language(
        self, query: str, target: str, translation: str
    ) -> None:
        requests: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return httpx2.Response(200, json=message(json.dumps({"translation": translation})))

        assert translator(handler).translate(query) == translation
        (request,) = requests
        body = json.loads(request.content)
        assert body["model"] == "claude-sonnet-5-5"
        assert body["system"] == [
            {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
        ]
        assert body["output_config"]["effort"] == "low"
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert body["fallbacks"] == "default"
        assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
        content = body["messages"][0]["content"]
        assert content == f"Target language: {target}\n\n<query>\n{query}\n</query>"

    @pytest.mark.parametrize(
        "response",
        [
            httpx2.Response(500, json={"type": "error", "error": {"type": "api_error"}}),
            httpx2.Response(401, json={"type": "error", "error": {"type": "auth_error"}}),
            httpx2.Response(200, json=message("", stop_reason="refusal")),
            httpx2.Response(200, json=message('{"translation": "cut', stop_reason="max_tokens")),
            httpx2.Response(200, json=message("not json")),
            httpx2.Response(200, json=message('{"translation": "  "}')),
        ],
        ids=["server-error", "bad-key", "refusal", "truncated", "not-json", "blank"],
    )
    def test_failures_fall_back_to_no_translation(self, response: httpx2.Response) -> None:
        assert translator(lambda request: response).translate("annual leave") is None

    def test_unreachable_model_falls_back_to_no_translation(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("unreachable")

        assert translator(handler).translate("annual leave") is None


class FixedTranslator:
    name = "fixed"

    def __init__(self, translations: dict[str, str]) -> None:
        self.translations = translations
        self.calls: list[str] = []

    def translate(self, query: str) -> str | None:
        self.calls.append(query)
        return self.translations.get(query)


GYM = "يحق للموظف استرداد رسوم اشتراك النادي الرياضي حتى ٢٠٠ ريال شهرياً.".encode()
OTHER = b"Hotel stays are capped at SAR 900 per night in Riyadh."


class TestCorpusWithTranslator:
    def test_translation_finds_words_the_glossary_does_not_know(self, tmp_path: Path) -> None:
        question = "Can I get my fitness club fees back?"
        fixed = FixedTranslator({question: "هل يمكنني استرداد رسوم النادي الرياضي؟"})
        corpus = Corpus(tmp_path, HashingEmbedder(dim=512), glossary=Glossary([]), translator=fixed)
        try:
            corpus.add("benefits-ar.md", GYM)
            corpus.add("hotels.md", OTHER)
            (top, *_) = corpus.search(question, k=2)
            assert top.chunk.filename == "benefits-ar.md"
            assert top.coverage > 0.5
            assert fixed.calls == [question]
        finally:
            corpus.close()

    def test_no_translation_searches_the_question_alone(self, tmp_path: Path) -> None:
        corpus = Corpus(tmp_path, HashingEmbedder(dim=512), translator=FixedTranslator({}))
        plain = Corpus(tmp_path / "plain", HashingEmbedder(dim=512))
        try:
            for c in (corpus, plain):
                c.add("benefits-ar.md", GYM)
                c.add("hotels.md", OTHER)
            assert corpus.search("hotel cap Riyadh") == plain.search("hotel cap Riyadh")
        finally:
            corpus.close()
            plain.close()
