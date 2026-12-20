from __future__ import annotations

import json
import logging

from sanad.logs import JsonFormatter


def _record(msg: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("sanad.test", logging.INFO, __file__, 1, msg, (), None)
    record.__dict__.update(extra)
    return record


def test_extras_become_top_level_keys() -> None:
    line = JsonFormatter().format(_record("uploaded", document_id="abc", chunks=3))
    payload = json.loads(line)
    assert payload["msg"] == "uploaded"
    assert payload["level"] == "info"
    assert payload["document_id"] == "abc"
    assert payload["chunks"] == 3


def test_arabic_is_written_as_text_not_escapes() -> None:
    line = JsonFormatter().format(_record("ملف"))
    assert "ملف" in line


def test_uvicorn_colour_copy_is_dropped() -> None:
    line = JsonFormatter().format(_record("Started", color_message="\x1b[36mStarted\x1b[0m"))
    assert "color_message" not in json.loads(line)
