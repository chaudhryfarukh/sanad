"""Measure retrieval quality on the bilingual fixture corpus.

Reports hit@k and MRR for BM25 only, dense only and hybrid (RRF) retrieval,
split by monolingual and cross-lingual questions, and sweeps the decline
threshold against the unanswerable questions. Prints Markdown tables.

    uv run python scripts/eval_retrieval.py
    uv run python scripts/eval_retrieval.py --embedder st   # needs sanad[st]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from sanad.api import build_embedder
from sanad.config import Settings
from sanad.corpus import Corpus, SearchMode
from sanad.text.analysis import normalize

ROOT = Path(__file__).resolve().parent.parent
MODES: tuple[SearchMode, ...] = ("bm25", "dense", "hybrid")
DEPTH = 10


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    document: str | None
    evidence: str | None
    kind: str


def load_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as fh:
        return [Question(**json.loads(line)) for line in fh if line.strip()]


def first_relevant_rank(corpus: Corpus, q: Question, mode: SearchMode) -> int | None:
    assert q.document is not None
    assert q.evidence is not None
    evidence = normalize(q.evidence)
    for rank, hit in enumerate(corpus.search(q.question, k=DEPTH, mode=mode), start=1):
        if hit.chunk.filename == q.document and evidence in normalize(hit.chunk.text):
            return rank
    return None


def metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "hit@1": sum(1 for r in ranks if r is not None and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r is not None and r <= 3) / n,
        "hit@5": sum(1 for r in ranks if r is not None and r <= 5) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None) / n,
    }


def print_retrieval_tables(
    answerable: list[Question], ranks: dict[SearchMode, dict[str, int | None]]
) -> None:
    for subset, label in (("mono", "Monolingual"), ("cross", "Cross-lingual"), (None, "All")):
        chosen = [q for q in answerable if subset is None or q.kind == subset]
        print(f"\n{label} questions (n={len(chosen)})\n")
        print("| Retrieval | hit@1 | hit@3 | hit@5 | MRR@10 |")
        print("|---|---:|---:|---:|---:|")
        for mode in MODES:
            m = metrics([ranks[mode][q.id] for q in chosen])
            print(
                f"| {mode} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@5']:.2f} "
                f"| {m['mrr@10']:.2f} |"
            )


def print_decline_sweep(
    questions: list[Question], evidence: dict[str, float], top_k: int, default: float
) -> None:
    print(f"\nDecline threshold (hybrid, top {top_k}; default {default})\n")
    print(
        "| min_evidence | unanswerable declined | monolingual declined | cross-lingual declined |"
    )
    print("|---:|---:|---:|---:|")
    groups = [[q for q in questions if q.kind == kind] for kind in ("none", "mono", "cross")]
    for step in range(4, 13):
        threshold = round(step * 0.05, 2)
        cells = [f"{sum(evidence[q.id] < threshold for q in g)}/{len(g)}" for g in groups]
        print(f"| {threshold:.2f} | " + " | ".join(cells) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--embedder", choices=["hashing", "st"], default="hashing")
    parser.add_argument("--top-k", type=int, default=5, help="passages used for the decline check")
    parser.add_argument(
        "--fail-under",
        type=float,
        help="exit non-zero if hybrid hit@5 on monolingual questions is below this",
    )
    parser.add_argument("--verbose", action="store_true", help="list misses per mode")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    answerable = [q for q in questions if q.kind != "none"]
    unanswerable = [q for q in questions if q.kind == "none"]
    settings = Settings(embedder=args.embedder)

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Corpus(Path(tmp), build_embedder(settings))
        for path in sorted(args.corpus.iterdir()):
            corpus.add(path.name, path.read_bytes())
        stats = corpus.stats()

        ranks: dict[SearchMode, dict[str, int | None]] = {m: {} for m in MODES}
        latencies: list[float] = []
        for mode in MODES:
            for q in answerable:
                started = time.perf_counter()
                ranks[mode][q.id] = first_relevant_rank(corpus, q, mode)
                latencies.append((time.perf_counter() - started) * 1000)

        evidence: dict[str, float] = {}
        for q in questions:
            hits = corpus.search(q.question, k=args.top_k)
            evidence[q.id] = max((h.evidence for h in hits), default=0.0)
        corpus.close()

    print(f"Corpus: {stats['documents']} documents, {stats['chunks']} chunks")
    print(
        f"Questions: {len(answerable)} answerable "
        f"({sum(q.kind == 'mono' for q in answerable)} monolingual, "
        f"{sum(q.kind == 'cross' for q in answerable)} cross-lingual), "
        f"{len(unanswerable)} unanswerable"
    )
    print(f"Embedder: {corpus.embedder_name}")
    print(
        f"Machine: {platform.machine()}, Python {platform.python_version()}; "
        f"median search {statistics.median(latencies):.1f} ms"
    )

    print_retrieval_tables(answerable, ranks)
    print_decline_sweep(questions, evidence, args.top_k, settings.min_evidence)

    if args.verbose:
        for mode in MODES:
            missed = [q for q in answerable if ranks[mode][q.id] is None]
            print(f"\n{mode} misses: " + ", ".join(f"{q.id} ({q.kind})" for q in missed))
        print("\nEvidence per question:")
        for q in questions:
            print(f"  {q.id} {q.kind:5} {evidence[q.id]:.2f}  {q.question}")

    if args.fail_under is not None:
        mono = metrics([ranks["hybrid"][q.id] for q in answerable if q.kind == "mono"])
        if mono["hit@5"] < args.fail_under:
            print(f"\nhybrid monolingual hit@5 {mono['hit@5']:.2f} < {args.fail_under}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
