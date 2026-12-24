"""Run the full evaluation suite and print a markdown report.

    python -m evalharness.report --out results/report.md
    python -m evalharness.report --llm anthropic     # also evaluate a real LLM judge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .bias import Pair, SwapConsistentJudge, accuracy, position_bias_test, verbosity_bias_test
from .judges import BiasedJudge, ReferenceJudge
from .retrieval import grounding_score, hit_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k

DATA = Path(__file__).resolve().parent.parent / "data"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_pairs() -> list[Pair]:
    return [Pair(r["id"], r["question"], r["answer_a"], r["answer_b"], r["human_label"], r["key_facts"])
            for r in load_jsonl(DATA / "pairs.jsonl")]


def judge_table(judges, pairs) -> str:
    header = ("| Judge | Accuracy vs human | Accuracy when it decides | Swap consistency | "
              "Slot-A win rate (0.50 = fair) | Verbosity flip rate |")
    lines = [header,
             "| --- | --- | --- | --- | --- | --- |"]
    for j in judges:
        acc, decided_acc = accuracy(j, pairs)
        pos = position_bias_test(j, pairs)
        verb = verbosity_bias_test(j, pairs)
        lines.append(f"| `{j.name}` | {acc:.0%} | {decided_acc:.0%} | {pos.consistency:.0%} | {pos.first_slot_rate:.2f} | "
                     f"{verb.flip_rate:.0%} |")
    return "\n".join(lines)


def retrieval_table(k: int = 3) -> str:
    rows = load_jsonl(DATA / "retrieval_runs.jsonl")
    systems = sorted(rows[0]["runs"])
    lines = [f"| Retriever | Precision@{k} | Recall@{k} | Hit@{k} | MRR | nDCG@{k} |",
             "| --- | --- | --- | --- | --- | --- |"]
    for s in systems:
        m = {"p": [], "r": [], "h": [], "mrr": [], "ndcg": []}
        for row in rows:
            ret, rel = row["runs"][s], set(row["relevant"])
            m["p"].append(precision_at_k(ret, rel, k))
            m["r"].append(recall_at_k(ret, rel, k))
            m["h"].append(hit_at_k(ret, rel, k))
            m["mrr"].append(mrr(ret, rel))
            m["ndcg"].append(ndcg_at_k(ret, rel, k))
        lines.append(f"| {s} | {mean(m['p']):.2f} | {mean(m['r']):.2f} | {mean(m['h']):.2f} | "
                     f"{mean(m['mrr']):.2f} | {mean(m['ndcg']):.2f} |")
    return "\n".join(lines)


def grounding_table(threshold: float = 0.6) -> str:
    lines = ["| Case | Expected | Grounding score | Flagged? |", "| --- | --- | --- | --- |"]
    for row in load_jsonl(DATA / "grounding.jsonl"):
        score = grounding_score(row["answer"], row["contexts"])
        flagged = "🚩 yes" if score < threshold else "no"
        lines.append(f"| {row['id']} | {row['expected']} | {score:.2f} | {flagged} |")
    return "\n".join(lines)


def build_judges(llm: str | None, model: str | None = None):
    ref = ReferenceJudge()
    both = BiasedJudge(ref, position_bias=0.35, verbosity_bias=0.6, seed=1)
    judges = [
        ref,
        BiasedJudge(ref, position_bias=0.35, seed=1),
        BiasedJudge(ref, verbosity_bias=0.6, seed=1),
        both,
        SwapConsistentJudge(BiasedJudge(ref, position_bias=0.35, seed=1)),
    ]
    if llm:  # pragma: no cover
        from .judges import LLMJudge

        real = LLMJudge(llm, model)
        judges += [real, SwapConsistentJudge(real)]
    return judges


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--llm", choices=["anthropic", "openai"], help="also run a real LLM judge")
    ap.add_argument("--model", help="judge model; with --llm openai, OPENAI_BASE_URL may point at Ollama")
    args = ap.parse_args(argv)
    pairs = load_pairs()
    report = (
        f"## Judge bias report ({len(pairs)} human-labelled pairs)\n\n{judge_table(build_judges(args.llm, args.model), pairs)}\n\n"
        "## Retrieval metrics (10 queries, k=3)\n\n" + retrieval_table() + "\n\n"
        "## Grounding check (threshold 0.60)\n\n" + grounding_table() + "\n"
    )
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    return report


if __name__ == "__main__":
    main()
