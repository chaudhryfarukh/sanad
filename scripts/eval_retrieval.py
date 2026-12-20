"""Measure retrieval quality on the bilingual fixture corpus.

Reports hit@k and MRR for BM25 only, dense only and hybrid (RRF) retrieval,
split into same-language questions (Arabic and English separately) and
cross-lingual ones, sweeps the decline threshold against the unanswerable
questions, and checks whether the offline extractive answerer cites a passage
that holds the answer. Prints Markdown tables.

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

from sanad.answering.base import Answerer
from sanad.api import build_answerer, build_embedder, build_glossary, build_reranker
from sanad.config import Settings
from sanad.corpus import Corpus, SearchMode
from sanad.qa import ask
from sanad.text.analysis import answer_language, normalize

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

    @property
    def subset(self) -> str:
        if self.kind == "mono":
            return f"mono-{answer_language(self.question)}"
        return self.kind


SUBSETS = (
    ("mono-ar", "Same-language, Arabic"),
    ("mono-en", "Same-language, English"),
    ("cross", "Cross-lingual"),
    (None, "All answerable"),
)


def load_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as fh:
        return [Question(**json.loads(line)) for line in fh if line.strip()]


def is_relevant(q: Question, filename: str, text: str) -> bool:
    assert q.evidence is not None
    return filename == q.document and normalize(q.evidence) in normalize(text)


def first_relevant_rank(corpus: Corpus, q: Question, mode: SearchMode) -> int | None:
    for rank, hit in enumerate(corpus.search(q.question, k=DEPTH, mode=mode), start=1):
        if is_relevant(q, hit.chunk.filename, hit.chunk.text):
            return rank
    return None


def unfindable(corpus: Corpus, answerable: list[Question]) -> list[Question]:
    """Questions whose evidence phrase is in no chunk of their document.

    Such a label can never score a hit, so a typo in the question file (or an
    extraction bug that mangles the phrase) would read as a retrieval failure.
    """
    chunks = corpus.chunks()
    return [q for q in answerable if not any(is_relevant(q, c.filename, c.text) for c in chunks)]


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
    for subset, label in SUBSETS:
        chosen = [q for q in answerable if subset is None or q.subset == subset]
        print(f"\n{label} questions (n={len(chosen)})\n")
        print("| Retrieval | hit@1 | hit@3 | hit@5 | MRR@10 |")
        print("|---|---:|---:|---:|---:|")
        for mode in MODES:
            m = metrics([ranks[mode][q.id] for q in chosen])
            print(
                f"| {mode} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@5']:.2f} "
                f"| {m['mrr@10']:.2f} |"
            )


def cites_evidence(
    corpus: Corpus, answerer: Answerer, q: Question, top_k: int, min_evidence: float
) -> bool:
    """Whether the answer cites at least one passage holding the evidence."""
    answer = ask(corpus, answerer, q.question, top_k=top_k, min_evidence=min_evidence)
    return any(is_relevant(q, s.hit.chunk.filename, s.hit.chunk.text) for s in answer.citations)


def print_answer_table(answerable: list[Question], cited: dict[str, bool], name: str) -> None:
    print(f"\nAnswers ({name} answerer, hybrid retrieval, default threshold)\n")
    print("| Questions | cite a passage with the answer |")
    print("|---|---:|")
    for subset, label in SUBSETS:
        chosen = [q for q in answerable if subset is None or q.subset == subset]
        print(f"| {label} | {sum(cited[q.id] for q in chosen)}/{len(chosen)} |")


def print_decline_sweep(
    questions: list[Question], evidence: dict[str, float], top_k: int, default: float
) -> None:
    print(f"\nDecline threshold (hybrid, top {top_k}; default {default})\n")
    print(
        "| min_evidence | unanswerable declined | same-language declined | cross-lingual declined |"
    )
    print("|---:|---:|---:|---:|")
    groups = [[q for q in questions if q.kind == kind] for kind in ("none", "mono", "cross")]
    for step in range(4, 13):
        threshold = round(step * 0.05, 2)
        cells = [f"{sum(evidence[q.id] < threshold for q in g)}/{len(g)}" for g in groups]
        print(f"| {threshold:.2f} | " + " | ".join(cells) + " |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=ROOT / "eval" / "corpus")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--embedder", choices=["hashing", "st"], default="hashing")
    parser.add_argument(
        "--no-glossary",
        action="store_true",
        help="search and answer without cross-lingual expansion",
    )
    parser.add_argument(
        "--dense-weight", type=float, default=Settings().dense_weight, help="hybrid fusion weight"
    )
    parser.add_argument("--reranker", choices=["none", "proximity"], default="none")
    parser.add_argument("--top-k", type=int, default=5, help="passages used for the decline check")
    parser.add_argument(
        "--fail-under",
        type=float,
        help="exit non-zero if hybrid hit@5 on same-language questions is below this",
    )
    parser.add_argument("--verbose", action="store_true", help="ranks and evidence per question")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    questions = load_questions(args.questions)
    answerable = [q for q in questions if q.kind != "none"]
    unanswerable = [q for q in questions if q.kind == "none"]
    settings = Settings(
        embedder=args.embedder,
        reranker=args.reranker,
        glossary="off" if args.no_glossary else "",
    )

    with tempfile.TemporaryDirectory() as tmp:
        glossary = build_glossary(settings)
        corpus = Corpus(
            Path(tmp),
            build_embedder(settings),
            glossary=glossary,
            dense_weight=args.dense_weight,
            reranker=build_reranker(settings),
        )
        for path in sorted(args.corpus.iterdir()):
            corpus.add(path.name, path.read_bytes())
        stats = corpus.stats()
        bad_labels = unfindable(corpus, answerable)
        if bad_labels:
            corpus.close()
            for q in bad_labels:
                print(f"{q.id}: evidence {q.evidence!r} is not in any chunk of {q.document}")
            return 2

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
        answerer = build_answerer(settings)
        cited = {
            q.id: cites_evidence(corpus, answerer, q, args.top_k, settings.min_evidence)
            for q in answerable
        }
        corpus.close()

    print(f"Corpus: {stats['documents']} documents, {stats['chunks']} chunks")
    print(
        f"Questions: {len(answerable)} answerable "
        f"({sum(q.kind == 'mono' for q in answerable)} same-language, "
        f"{sum(q.kind == 'cross' for q in answerable)} cross-lingual), "
        f"{len(unanswerable)} unanswerable"
    )
    print(f"Embedder: {corpus.embedder_name}")
    print(f"Glossary: {'off' if glossary is None else f'{len(glossary)} terms'}")
    print(f"Hybrid fusion: BM25 weight 1.0, dense weight {args.dense_weight}")
    print(f"Re-ranker: {args.reranker}")
    print(
        f"Machine: {platform.machine()}, Python {platform.python_version()}; "
        f"median search {statistics.median(latencies):.1f} ms"
    )

    print_retrieval_tables(answerable, ranks)
    print_decline_sweep(questions, evidence, args.top_k, settings.min_evidence)
    print_answer_table(answerable, cited, answerer.name)

    if args.verbose:
        print("\nPer question: rank of the first relevant chunk (- = not in top 10)\n")
        print(f"  {'id':4} {'subset':7} " + " ".join(f"{m:>6}" for m in MODES) + "  evidence")
        for q in questions:
            cells = " ".join(
                f"{ranks[m].get(q.id) or '-':>6}" if q.kind != "none" else f"{'':>6}" for m in MODES
            )
            print(f"  {q.id:4} {q.subset:7} {cells}  {evidence[q.id]:.2f}  {q.question}")

    if args.fail_under is not None:
        mono = metrics([ranks["hybrid"][q.id] for q in answerable if q.kind == "mono"])
        if mono["hit@5"] < args.fail_under:
            print(f"\nhybrid monolingual hit@5 {mono['hit@5']:.2f} < {args.fail_under}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
