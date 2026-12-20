from pathlib import Path

import pytest

from sanad.config import Settings


def test_defaults_without_environment() -> None:
    assert Settings.from_env({}) == Settings()


def test_values_are_parsed_by_field_type(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "SANAD_TOP_K": "8",
            "SANAD_MIN_EVIDENCE": "0.35",
            "SANAD_DENSE_WEIGHT": "1",
            "SANAD_DATA_DIR": str(tmp_path),
        }
    )
    assert (settings.top_k, settings.min_evidence, settings.dense_weight, settings.data_dir) == (
        8,
        0.35,
        1.0,
        tmp_path,
    )


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"SANAD_TOP_K": "many"}, "SANAD_TOP_K must be a int"),
        ({"SANAD_ANSWERER": "gpt"}, "SANAD_ANSWERER must be one of"),
        ({"SANAD_QUERY_TRANSLATOR": "gpt"}, "SANAD_QUERY_TRANSLATOR must be one of none, claude"),
        ({"SANAD_RERANKER": "llm"}, "SANAD_RERANKER must be one of none, proximity, cross-encoder"),
        ({"SANAD_MIN_EVIDENCE": "2"}, "between 0 and 1"),
        ({"SANAD_API_KEY": "short"}, "SANAD_API_KEY must be at least 16 characters"),
        ({"SANAD_DENSE_WEIGHT": "-0.5"}, "SANAD_DENSE_WEIGHT must be between 0 and 2"),
        ({"SANAD_GLOSSARY": "/nonexistent/terms.txt"}, "no such file"),
    ],
)
def test_bad_values_fail_at_startup(env: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Settings.from_env(env)


def test_glossary_can_be_turned_off_or_extended(tmp_path: Path) -> None:
    terms = tmp_path / "terms.txt"
    terms.write_text("gym = نادي\n", encoding="utf-8")
    assert Settings.from_env({"SANAD_GLOSSARY": "off"}).glossary == "off"
    assert Settings.from_env({"SANAD_GLOSSARY": str(terms)}).glossary == str(terms)


def test_the_api_key_stays_out_of_reprs() -> None:
    settings = Settings.from_env({"SANAD_API_KEY": "k" * 32})
    assert settings.api_key == "k" * 32
    assert "k" * 32 not in repr(settings)
