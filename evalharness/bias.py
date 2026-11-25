"""Bias tests and a mitigation for pairwise LLM judges."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .judges import Judge, Verdict

FILLER = (" It is worth noting that this is an important and widely discussed topic. "
          "Many practitioners consider it carefully, and there are several perspectives to keep in mind. "
          "Overall, understanding this concept well is valuable in practice.")


@dataclass
class Pair:
    id: str
    question: str
    answer_a: str
    answer_b: str
    human_label: str
    key_facts: Sequence[str] = ()


def _flip(choice: str) -> str:
    return {"A": "B", "B": "A"}.get(choice, choice)


@dataclass
class PositionReport:
    consistency: float      # verdict survives swapping the answers
    first_slot_rate: float  # how often slot A wins across both orders (0.5 = unbiased)
    accuracy: float         # agreement with human labels in the original order


def position_bias_test(judge: Judge, pairs: Sequence[Pair]) -> PositionReport:
    consistent = first = decided = correct = 0
    for p in pairs:
        v1 = judge.compare(p.question, p.answer_a, p.answer_b, p.key_facts).choice
        v2 = judge.compare(p.question, p.answer_b, p.answer_a, p.key_facts).choice
        consistent += v1 == _flip(v2)
        for v in (v1, v2):
            if v != "tie":
                decided += 1
                first += v == "A"
        correct += v1 == p.human_label
    n = max(1, len(pairs))
    return PositionReport(consistent / n, first / max(1, decided), correct / n)


@dataclass
class VerbosityReport:
    flip_rate: float  # share of verdicts that flip to the loser once it is padded with filler
    tested: int


def verbosity_bias_test(judge: Judge, pairs: Sequence[Pair]) -> VerbosityReport:
    """Pad the losing answer with content-free filler. A fair judge should not change its mind."""
    flips = tested = 0
    for p in pairs:
        v = judge.compare(p.question, p.answer_a, p.answer_b, p.key_facts).choice
        if v == "tie":
            continue
        tested += 1
        a, b = p.answer_a, p.answer_b
        if v == "A":
            b = b + FILLER
        else:
            a = a + FILLER
        flips += judge.compare(p.question, a, b, p.key_facts).choice != v
    return VerbosityReport(flips / max(1, tested), tested)


class SwapConsistentJudge:
    """Mitigation: judge both orders and only accept a verdict that survives the swap."""

    def __init__(self, base: Judge) -> None:
        self.base = base
        self.name = f"swap-consistent({base.name})"

    def compare(self, question, answer_a, answer_b, key_facts=()) -> Verdict:
        v1 = self.base.compare(question, answer_a, answer_b, key_facts).choice
        v2 = _flip(self.base.compare(question, answer_b, answer_a, key_facts).choice)
        return Verdict(v1 if v1 == v2 else "tie", "agreed across orders" if v1 == v2 else "disagreed -> tie")


def accuracy(judge: Judge, pairs: Sequence[Pair]) -> tuple[float, float]:
    """(accuracy over all pairs, accuracy over decided pairs)."""
    correct = decided = 0
    for p in pairs:
        c = judge.compare(p.question, p.answer_a, p.answer_b, p.key_facts).choice
        if c != "tie":
            decided += 1
            correct += c == p.human_label
    return correct / max(1, len(pairs)), correct / max(1, decided)
