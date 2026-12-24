<div align="center">

# ⚖️ LLM Eval Harness

**Can you trust your LLM judge? A test suite that catches position and verbosity bias in LLM-as-a-judge evaluation, plus retrieval and grounding metrics for RAG.**

[![CI](https://github.com/suhanapatel24/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/suhanapatel24/llm-eval-harness/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/core%20deps-zero-success)
![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

[Key finding](#-key-finding) · [Bias tests](#-the-bias-tests) · [RAG metrics](#-rag-metrics) · [Quickstart](#-quickstart) · [Roadmap](#-roadmap)

</div>

---

## 🎯 Why I built this

"LLM-as-a-judge" is now the default way to evaluate chatbots and RAG systems. But LLM judges have well-documented biases:

- **Position bias**: preferring whichever answer is shown first.
- **Verbosity bias**: preferring the longer answer, even when the extra length adds nothing.

If your judge is biased, every number on your eval dashboard is quietly wrong. This harness **measures** those biases against human labels and applies a known fix (swap-consistency), so you can check a judge before you trust it.

## 💡 Key finding

> **Accuracy alone hides verbosity bias.** A judge that scores **100% agreement with humans** still changed its verdict **62% of the time** once the losing answer was padded with content-free filler.

| Judge | Accuracy vs human | Accuracy when it decides | Swap consistency | Slot-A win rate *(0.50 = fair)* | Verbosity flip rate |
| --- | :---: | :---: | :---: | :---: | :---: |
| `reference` (fact coverage) | 100% | 100% | 100% | 0.50 | 0% |
| `biased(pos=0.35)` | 79% | 79% | ⚠️ 71% | ⚠️ 0.65 | 0% |
| `biased(verb=0.6)` | **100%** | 100% | 100% | 0.50 | 🚨 **62%** |
| `biased(pos=0.35, verb=0.6)` | 88% | 88% | 79% | 0.60 | 62% |
| ✅ `swap-consistent(biased(pos=0.35))` | 71% | **100%** | **100%** | **0.50** | 0% |

### A real judge

| Judge | Accuracy vs human | Swap consistency | Slot-A win rate | Verbosity flip rate |
| --- | :---: | :---: | :---: | :---: |
| Llama 3.2 3B | 96% | 96% | 0.48 | 4% |
| Swap-consistent Llama 3.2 3B | 96% (100% when it decides) | 100% | 0.50 | 9% |

Run locally through Ollama at temperature 0 on the same 24 pairs. Swapping answer order fixed the one position disagreement, but it did not reduce the padding effect, so verbosity needs its own fix.

```bash
pip install openai
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
  python -m evalharness.report --llm openai --model llama3.2:3b
```

*24 human-labelled answer pairs on ML/CS questions. The biased judges are simulations with known, injected bias, which is how you validate that a bias test actually works before trusting it on a real LLM.*

**What the mitigation does:** the swap-consistent judge evaluates both orders and abstains (returns a tie) when they disagree. It turns **5 wrong verdicts into 7 abstentions** and is never wrong when it does decide. That's the right trade-off for an eval pipeline: a "don't know" is far cheaper than a confident wrong score.

## 🧪 The bias tests

```mermaid
flowchart TB
    P[(Human-labelled pairs<br/>question · answer A · answer B · label)] --> J{Judge under test}
    J --> T1[Position test<br/>judge A,B then B,A]
    J --> T2[Verbosity test<br/>pad the loser with filler]
    J --> T3[Accuracy<br/>vs human labels]
    T1 --> M1[Swap consistency<br/>Slot-A win rate]
    T2 --> M2[Flip rate]
    T3 --> M3[Accuracy · decided accuracy]
    M1 & M2 & M3 --> R[[Markdown report]]
```

| Test | How it works | A fair judge scores |
| --- | --- | --- |
| **Position** | Judge every pair in both orders. Count verdicts that survive the swap, and how often slot A wins. | 100% consistency, 0.50 slot-A rate |
| **Verbosity** | Append three sentences of filler (no new facts) to the losing answer and re-judge. | 0% flips |
| **Accuracy** | Compare verdicts to human labels, overall and on decided (non-tie) pairs. | High on both |

## 📐 RAG metrics

The harness also covers the retrieval side of RAG evaluation, implemented from scratch with tests.

| Retriever | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 |
| --- | :---: | :---: | :---: | :---: | :---: |
| bm25 | 0.30 | 0.65 | 0.80 | 0.65 | 0.59 |
| **hybrid** | **0.47** | **1.00** | **1.00** | **0.95** | **0.96** |

*Example run files in [`data/retrieval_runs.jsonl`](data/retrieval_runs.jsonl). Drop in your own retriever's ranked output to compare systems.*

**Grounding check.** This is a cheap faithfulness proxy: the share of an answer's content words that are supported by the retrieved context. It correctly flagged both hallucinated answers in the sample set:

| Case | Expected | Grounding score | Flagged? |
| --- | --- | :---: | :---: |
| g1 | grounded | 0.82 | no |
| g2 | unsupported | 0.30 | 🚩 yes |
| g3 | grounded | 0.92 | no |
| g4 | unsupported | 0.11 | 🚩 yes |

## 🚀 Quickstart

```bash
git clone https://github.com/suhanapatel24/llm-eval-harness.git
cd llm-eval-harness
python -m venv .venv && source .venv/bin/activate

python -m evalharness.report --out results/report.md   # zero dependencies needed
pip install pytest && pytest -q                         # 10 tests
```

<details>
<summary><b>Test a real LLM judge</b></summary>

```bash
pip install anthropic            # or: pip install openai
export ANTHROPIC_API_KEY=...     # never commit keys
export ANTHROPIC_MODEL=...       # the model ID to judge with
python -m evalharness.report --llm anthropic
```

The `LLMJudge` uses a standard pairwise prompt that explicitly asks the model to ignore length and position. The point of the harness is to check whether it actually does.

</details>

<details>
<summary><b>Use the tests on your own judge</b></summary>

```python
from evalharness.bias import Pair, position_bias_test, verbosity_bias_test, SwapConsistentJudge

class MyJudge:
    name = "my-judge"
    def compare(self, question, answer_a, answer_b, key_facts=()):
        ...  # return Verdict("A" | "B" | "tie")

pairs = [Pair("p1", "What is overfitting?", "...", "...", human_label="A")]
print(position_bias_test(MyJudge(), pairs))
print(verbosity_bias_test(MyJudge(), pairs))
safer = SwapConsistentJudge(MyJudge())   # the mitigation, in one line
```

</details>

## 🧩 Design decisions

- **Validate the test before trusting it.** Injecting known biases into a simulated judge proves the tests detect what they claim to. A real LLM judge is evaluated the same way.
- **Deterministic bias simulation.** Bias triggers are seeded per question (like a temperature-0 LLM), so the same input always gets the same verdict and the results are reproducible.
- **Report decided accuracy separately.** Otherwise a judge that abstains looks worse than one that guesses wrong.
- **Zero core dependencies.** Metrics are written from scratch in plain Python, so they're easy to read, audit and test.

## 📁 Project structure

```text
llm-eval-harness/
├── evalharness/
│   ├── judges.py      # ReferenceJudge, BiasedJudge, LLMJudge (Anthropic/OpenAI)
│   ├── bias.py        # position + verbosity tests, SwapConsistentJudge mitigation
│   ├── retrieval.py   # precision/recall/hit@k, MRR, nDCG, grounding score
│   └── report.py      # CLI → markdown report
├── data/              # labelled pairs, retrieval runs, grounding cases
├── results/report.md  # generated report
└── tests/             # 10 pytest tests
```

## ⚠️ Limitations

- 24 pairs is enough to demonstrate the method, not to certify a production judge. Use a few hundred pairs for that.
- The grounding score is lexical. Paraphrased but faithful answers can score low, so treat it as a triage flag, not a verdict.
- Other known judge biases (self-preference, sycophancy) aren't covered yet.

## 🗺️ Roadmap

- [x] Position and verbosity bias tests
- [x] Swap-consistency mitigation
- [x] Retrieval metrics + grounding proxy
- [ ] Run the full suite against hosted judge models and publish the comparison
- [ ] Self-preference bias test (judge rates its own model's answers)
- [ ] NLI-based grounding score
- [ ] Bootstrap confidence intervals for every metric

## 🛠️ Tech stack

`Python` · `pytest` · `GitHub Actions` · `Ruff` · optional `Anthropic` / `OpenAI` SDKs

---

<div align="center">

Built by **[Suhana Patel](https://github.com/suhanapatel24)**, MS Computer Science @ San Diego State University

⭐ If this was useful, consider starring the repo!

</div>
