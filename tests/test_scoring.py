import pytest

from proteval.scoring import score_task_results, unbiased_pass_at_k


@pytest.mark.parametrize(
    ("n", "c", "k", "expected"),
    [(10, 0, 10, 0.0), (10, 1, 10, 1.0), (20, 1, 10, 0.5),
     (20, 20, 10, 1.0), (10, 2, 1, 0.2)],
)
def test_unbiased_pass_at_k(n, c, k, expected):
    assert unbiased_pass_at_k(n, c, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("n", "c", "k"),
    [(0, 0, 1), (10, -1, 1), (10, 11, 1), (10, 1, 0), (10, 1, 11)],
)
def test_unbiased_pass_at_k_rejects_invalid_inputs(n, c, k):
    with pytest.raises(ValueError):
        unbiased_pass_at_k(n, c, k)


def test_greedy_only_score_omits_sampled_metric():
    result = score_task_results(
        [{"task_id": "t1", "family": "motif", "greedy_pass": True,
          "sample_passes": []}],
        k=None,
    )
    assert result["proteval_score"] == 100.0
    assert "pass@10" not in result["overall"]


def test_score_rejects_incomplete_sampling():
    with pytest.raises(ValueError, match="samples available"):
        score_task_results(
            [{"task_id": "t1", "family": "motif", "greedy_pass": True,
              "sample_passes": [True]}],
            k=10,
        )


def test_score_rejects_duplicate_tasks():
    row = {"task_id": "t1", "family": "motif", "greedy_pass": True,
           "sample_passes": []}
    with pytest.raises(ValueError, match="duplicate"):
        score_task_results([row, row], k=None)


def test_score_rejects_non_boolean_greedy_value():
    with pytest.raises(ValueError, match="greedy result is unavailable"):
        score_task_results(
            [{"task_id": "t1", "family": "motif", "greedy_pass": 1,
              "sample_passes": []}],
            k=None,
        )
