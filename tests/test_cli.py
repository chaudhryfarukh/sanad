from pathlib import Path

import pytest

from sanad.__main__ import main
from sanad.api import build_corpus
from sanad.config import Settings

TRAVEL = b"# Travel\n\nEconomy class is the default for all flights.\n"
LEAVE = b"# Leave\n\nAnnual leave is 21 days a year.\n"


def test_reindex_rebuilds_every_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SANAD_DATA_DIR", str(tmp_path))
    corpus = build_corpus(Settings(data_dir=tmp_path))
    travel, _ = corpus.add("travel.md", TRAVEL)
    leave, _ = corpus.add("leave.md", LEAVE)
    corpus.close()
    (tmp_path / "originals" / leave.id).unlink()

    assert main(["reindex"]) == 1
    out, err = capsys.readouterr()
    assert out.strip() == f"{travel.id}  travel.md: 1 -> 1 chunks"
    assert f"{leave.id}  leave.md: leave.md was uploaded before" in err

    assert main(["reindex", travel.id]) == 0
    assert main(["reindex", "nope"]) == 1
    assert "nope  nope: no document with id nope" in capsys.readouterr().err
