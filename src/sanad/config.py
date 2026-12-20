"""Settings read from SANAD_* environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, get_args

AnswererName = Literal["extractive", "claude"]
EmbedderName = Literal["hashing", "st"]
RerankerName = Literal["none", "proximity", "cross-encoder"]
TranslatorName = Literal["none", "claude"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path = Path("data")
    answerer: AnswererName = "extractive"
    claude_model: str = "claude-sonnet-5-5"
    claude_effort: Effort = "low"
    claude_max_tokens: int = 16_000
    llm_timeout_s: float = 60.0
    embedder: EmbedderName = "hashing"
    st_model: str = "intfloat/multilingual-e5-small"
    query_translator: TranslatorName = "none"
    """Also search with a model's translation of the question."""
    glossary: str = ""
    """Empty for the built-in glossary, "off" for none, or a file of extra terms."""
    dense_weight: float = 0.5
    """Weight of the embedding ranking against BM25's 1.0 in hybrid fusion."""
    reranker: RerankerName = "none"
    cross_encoder_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    max_upload_mb: int = 20
    rate_limit_per_minute: int = 60
    """Questions, uploads and reindexing per client address; 0 turns it off."""
    max_pages: int = 500
    top_k: int = 5
    min_evidence: float = 0.4
    api_key: str = field(default="", repr=False)
    """When set, document and question routes need `Authorization: Bearer <key>`."""
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        """Build settings from the environment, failing fast on bad values
        rather than discovering them on the first request."""
        values: dict[str, Any] = {}
        for f in fields(cls):
            raw = env.get(f"SANAD_{f.name.upper()}")
            if raw is None or raw == "":
                continue
            values[f.name] = _parse(f"SANAD_{f.name.upper()}", raw, f.default)
        settings = cls(**values)
        for name, kind in (
            ("answerer", AnswererName),
            ("embedder", EmbedderName),
            ("reranker", RerankerName),
            ("query_translator", TranslatorName),
            ("claude_effort", Effort),
        ):
            allowed = get_args(kind)
            if getattr(settings, name) not in allowed:
                raise ValueError(f"SANAD_{name.upper()} must be one of {', '.join(allowed)}")
        if not 0.0 <= settings.min_evidence <= 1.0:
            raise ValueError("SANAD_MIN_EVIDENCE must be between 0 and 1")
        if not 0.0 <= settings.dense_weight <= 2.0:
            raise ValueError("SANAD_DENSE_WEIGHT must be between 0 and 2")
        if not 1 <= settings.top_k <= 20:
            raise ValueError("SANAD_TOP_K must be between 1 and 20")
        if settings.rate_limit_per_minute < 0:
            raise ValueError("SANAD_RATE_LIMIT_PER_MINUTE must be 0 (off) or more")
        if settings.api_key and len(settings.api_key) < 16:
            raise ValueError("SANAD_API_KEY must be at least 16 characters")
        if settings.glossary not in ("", "off") and not Path(settings.glossary).is_file():
            raise ValueError(f"SANAD_GLOSSARY: no such file {settings.glossary}")
        return settings

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def _parse(name: str, raw: str, default: object) -> object:
    try:
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a {type(default).__name__}, got {raw!r}") from None
    if isinstance(default, Path):
        return Path(raw)
    return raw
