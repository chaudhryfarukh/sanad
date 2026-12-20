"""Command line: `sanad serve` (the default) runs the API server, and
`sanad reindex` extracts documents again from their kept uploads."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import uvicorn

from sanad import logs
from sanad.api import build_corpus, create_app
from sanad.config import Settings
from sanad.errors import SanadError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sanad", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the API server (default)")
    reindex = commands.add_parser(
        "reindex",
        help="extract, chunk and embed documents again from their kept uploads",
        description=(
            "Rebuild documents with the current parsers, chunker and embedder. "
            "Stop the server first: it keeps its own copy of the index in memory. "
            "A running server can reindex one document through "
            "POST /documents/{id}/reindex instead."
        ),
    )
    reindex.add_argument("document_ids", nargs="*", help="documents to rebuild (default: all)")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    logs.configure(settings.log_level)
    if args.command == "reindex":
        return _reindex(settings, args.document_ids)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        # In-flight answers may be streaming from the model; give them a moment.
        timeout_graceful_shutdown=15,
    )
    return 0


def _reindex(settings: Settings, document_ids: Sequence[str]) -> int:
    corpus = build_corpus(settings)
    failed = 0
    try:
        before = {d.id: d for d in corpus.documents()}
        for document_id in document_ids or list(before):
            label = before[document_id].filename if document_id in before else document_id
            try:
                document = corpus.reindex(document_id)
            except SanadError as exc:
                failed += 1
                print(f"{document_id}  {label}: {exc}", file=sys.stderr)
                continue
            old = before[document_id].chunk_count
            print(f"{document_id}  {label}: {old} -> {document.chunk_count} chunks")
    finally:
        corpus.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
