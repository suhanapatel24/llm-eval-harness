## Judge bias report (24 human-labelled pairs)

| Judge | Accuracy vs human | Accuracy when it decides | Swap consistency | Slot-A win rate (0.50 = fair) | Verbosity flip rate |
| --- | --- | --- | --- | --- | --- |
| `reference` | 100% | 100% | 100% | 0.50 | 0% |
| `biased(pos=0.35, verb=0.0)` | 79% | 79% | 71% | 0.65 | 0% |
| `biased(pos=0.0, verb=0.6)` | 100% | 100% | 100% | 0.50 | 62% |
| `biased(pos=0.35, verb=0.6)` | 88% | 88% | 79% | 0.60 | 62% |
| `swap-consistent(biased(pos=0.35, verb=0.0))` | 71% | 100% | 100% | 0.50 | 0% |
| `llm:llama3.2:3b` | 96% | 96% | 96% | 0.48 | 4% |
| `swap-consistent(llm:llama3.2:3b)` | 96% | 100% | 100% | 0.50 | 9% |

## Retrieval metrics (10 queries, k=3)

| Retriever | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.30 | 0.65 | 0.80 | 0.65 | 0.59 |
| hybrid | 0.47 | 1.00 | 1.00 | 0.95 | 0.96 |

## Grounding check (threshold 0.60)

| Case | Expected | Grounding score | Flagged? |
| --- | --- | --- | --- |
| g1 | grounded | 0.82 | no |
| g2 | unsupported | 0.30 | 🚩 yes |
| g3 | grounded | 0.92 | no |
| g4 | unsupported | 0.11 | 🚩 yes |
