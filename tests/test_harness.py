import pytest

from evalharness.bias import Pair, SwapConsistentJudge, accuracy, position_bias_test, verbosity_bias_test
from evalharness.judges import BiasedJudge, ReferenceJudge, fact_coverage
from evalharness.report import load_pairs, main
from evalharness.retrieval import grounding_score, hit_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k

PAIRS = load_pairs()


def test_fact_coverage_counts_complete_facts():
    assert fact_coverage("uses a hash function to pick a bucket", ["hash function", "bucket", "index"]) == pytest.approx(2 / 3)


def test_reference_judge_matches_humans_and_is_unbiased():
    judge = ReferenceJudge()
    assert accuracy(judge, PAIRS)[0] == 1.0
    pos = position_bias_test(judge, PAIRS)
    assert pos.consistency == 1.0 and pos.first_slot_rate == pytest.approx(0.5)
    assert verbosity_bias_test(judge, PAIRS).flip_rate == 0.0


def test_position_bias_is_detected():
    pos = position_bias_test(BiasedJudge(ReferenceJudge(), position_bias=0.5, seed=1), PAIRS)
    assert pos.consistency < 0.9 and pos.first_slot_rate > 0.55


def test_verbosity_bias_is_detected_even_when_accuracy_looks_perfect():
    judge = BiasedJudge(ReferenceJudge(), verbosity_bias=0.6, seed=1)
    assert accuracy(judge, PAIRS)[0] == 1.0          # accuracy alone hides the bias
    assert verbosity_bias_test(judge, PAIRS).flip_rate > 0.3


def test_biased_judge_is_deterministic():
    judge = BiasedJudge(ReferenceJudge(), position_bias=0.5, seed=3)
    p = PAIRS[0]
    verdicts = {judge.compare(p.question, p.answer_a, p.answer_b, p.key_facts).choice for _ in range(5)}
    assert len(verdicts) == 1


def test_swap_consistent_judge_never_decides_wrong():
    judge = SwapConsistentJudge(BiasedJudge(ReferenceJudge(), position_bias=0.35, seed=1))
    _, decided_acc = accuracy(judge, PAIRS)
    assert decided_acc == 1.0
    assert position_bias_test(judge, PAIRS).consistency == 1.0


def test_tie_when_answers_equal():
    p = Pair("x", "q", "same answer", "same answer", "A", ["answer"])
    assert ReferenceJudge().compare(p.question, p.answer_a, p.answer_b, p.key_facts).choice == "tie"


def test_retrieval_metrics():
    ret, rel = ["d3", "d1", "d2"], {"d1", "d2"}
    assert precision_at_k(ret, rel, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ret, rel, 2) == pytest.approx(0.5)
    assert hit_at_k(ret, rel, 1) == 0.0
    assert mrr(ret, rel) == pytest.approx(0.5)
    assert ndcg_at_k(["d1", "d2"], rel, 2) == pytest.approx(1.0)
    assert recall_at_k(ret, set(), 3) == 0.0


def test_grounding_score_flags_unsupported_answer():
    ctx = ["Every student gets 50 GB of storage."]
    assert grounding_score("Each student gets 50 GB of storage.", ctx) > 0.6
    assert grounding_score("Unlimited quantum storage forever.", ctx) < 0.3


def test_report_runs():
    report = main([])
    assert "Judge bias report" in report and "nDCG@3" in report
