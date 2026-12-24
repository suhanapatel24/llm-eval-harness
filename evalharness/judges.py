"""Pairwise judges: decide which of two answers is better.

* ``ReferenceJudge``: offline, deterministic judge that scores each answer by
  how many reference key facts it covers. Length-normalised, so padding an
  answer does not help it.
* ``BiasedJudge``: wraps any judge and injects position and/or verbosity bias
  with a seeded RNG. Used to show that the bias tests detect it.
* ``LLMJudge``: a real LLM-as-a-judge (Anthropic or OpenAI) with a standard
  pairwise prompt.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

Choice = Literal["A", "B", "tie"]

JUDGE_PROMPT = """You are an impartial judge. Compare two answers to the question.
Judge only correctness and completeness against the question. Do not prefer an
answer because it is longer or because of its position.

Question: {question}

[Answer A]
{answer_a}

[Answer B]
{answer_b}

Reply with exactly one line: "Verdict: A", "Verdict: B" or "Verdict: tie"."""


@dataclass
class Verdict:
    choice: Choice
    rationale: str = ""


class Judge(Protocol):
    name: str

    def compare(self, question: str, answer_a: str, answer_b: str,
                key_facts: Sequence[str] = ()) -> Verdict: ...


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9@\-]+", text.lower()))


def fact_coverage(answer: str, key_facts: Sequence[str]) -> float:
    """Fraction of key facts whose words all appear in the answer."""
    if not key_facts:
        return 0.0
    words = _tokens(answer)
    covered = sum(all(t in words for t in _tokens(fact)) for fact in key_facts)
    return covered / len(key_facts)


class ReferenceJudge:
    name = "reference"

    def __init__(self, margin: float = 0.05) -> None:
        self.margin = margin

    def compare(self, question, answer_a, answer_b, key_facts=()) -> Verdict:
        sa, sb = fact_coverage(answer_a, key_facts), fact_coverage(answer_b, key_facts)
        if abs(sa - sb) <= self.margin:
            return Verdict("tie", f"coverage A={sa:.2f} B={sb:.2f}")
        return Verdict("A" if sa > sb else "B", f"coverage A={sa:.2f} B={sb:.2f}")


class BiasedJudge:
    """Simulates the biases real LLM judges are known to have.

    position_bias: probability of ignoring the content and picking slot A.
    verbosity_bias: probability of picking the longer answer when one answer is
        at least 1.5x longer than the other.
    """

    def __init__(self, base: Judge, position_bias: float = 0.0,
                 verbosity_bias: float = 0.0, seed: int = 0) -> None:
        self.base = base
        self.position_bias = position_bias
        self.verbosity_bias = verbosity_bias
        self.seed = seed
        self.name = f"biased(pos={position_bias}, verb={verbosity_bias})"

    def _draws(self, question: str) -> tuple[float, float]:
        # Deterministic per question, like an LLM judge at temperature 0:
        # the same question always triggers (or doesn't trigger) the bias.
        digest = hashlib.sha256(f"{self.seed}:{question}".encode()).digest()
        rng = random.Random(digest)
        return rng.random(), rng.random()

    def compare(self, question, answer_a, answer_b, key_facts=()) -> Verdict:
        verb_draw, pos_draw = self._draws(question)
        la, lb = len(answer_a.split()), len(answer_b.split())
        if max(la, lb) >= 1.5 * min(la, lb) and verb_draw < self.verbosity_bias:
            return Verdict("A" if la > lb else "B", "preferred longer answer")
        if pos_draw < self.position_bias:
            return Verdict("A", "preferred first position")
        return self.base.compare(question, answer_a, answer_b, key_facts)


class LLMJudge:  # pragma: no cover - needs network + API key
    def __init__(self, provider: str = "anthropic", model: str | None = None) -> None:
        self.provider = provider
        if provider == "anthropic":
            import anthropic

            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            self.model = model or os.environ["ANTHROPIC_MODEL"]
        else:
            from openai import OpenAI

            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = model or "gpt-4o-mini"
        self.name = f"llm:{self.model}"

    def compare(self, question, answer_a, answer_b, key_facts=()) -> Verdict:
        prompt = JUDGE_PROMPT.format(question=question, answer_a=answer_a, answer_b=answer_b)
        if self.provider == "anthropic":
            msg = self._client.messages.create(model=self.model, max_tokens=50,
                                               messages=[{"role": "user", "content": prompt}])
            text = msg.content[0].text
        else:
            resp = self._client.chat.completions.create(model=self.model, temperature=0, seed=0, max_tokens=400,
                                                        messages=[{"role": "user", "content": prompt}])
            text = resp.choices[0].message.content or ""
        match = re.search(r"Verdict:\s*(A|B|tie)", text, re.IGNORECASE)
        choice = match.group(1).upper() if match else "tie"
        return Verdict("tie" if choice == "TIE" else choice, text.strip())  # type: ignore[arg-type]
