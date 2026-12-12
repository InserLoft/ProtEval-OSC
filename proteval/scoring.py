"""Scoring for ProtEval.

The headline ProtEval Score is overall greedy pass@1 multiplied by 100.
Sampled pass@k is reported separately and never folded into the headline.
"""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP


def _round_half_up(value: float, ndigits: int = 1) -> float:
    """Round using decimal half-up semantics rather than banker's rounding."""
    quantum = Decimal(1).scaleb(-ndigits)
    return float(Decimal(repr(value)).quantize(
        quantum, rounding=ROUND_HALF_UP))


def _comb(n: int, k: int) -> int:
    """Return n choose k, or zero when k is outside the valid range."""
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased pass@k estimator from n samples and c passes."""
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise TypeError("n, c and k must be integers")
    if n <= 0:
        raise ValueError("n must be positive")
    if c < 0 or c > n:
        raise ValueError("c must be between 0 and n")
    if k < 1 or k > n:
        raise ValueError("k must be between 1 and n")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (_comb(n - c, k) / _comb(n, k))


def score_task_results(task_results: list[dict], k: int | None = 10) -> dict:
    """Score complete task results.

    Each row contains task_id, family, greedy_pass and sample_passes.
    Set k=None for greedy-only runs. Evaluation errors must be handled by
    the caller and must not be converted into failed model samples.
    """
    if not task_results:
        raise ValueError("no task results to score")

    ids = [row.get("task_id") for row in task_results]
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("every result must have a task_id")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task results are not allowed")
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("k must be a positive integer or None")

    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in task_results:
        if type(row.get("greedy_pass")) is not bool:
            raise ValueError(f"{row['task_id']}: greedy result is unavailable")
        family = row.get("family")
        if not isinstance(family, str) or not family:
            raise ValueError(f"{row['task_id']}: missing family")
        samples = row.get("sample_passes", [])
        if not isinstance(samples, list) or any(type(value) is not bool for value in samples):
            raise ValueError(f"{row['task_id']}: sample results must be booleans")
        if k is not None and len(samples) < k:
            raise ValueError(
                f"{row['task_id']}: {len(samples)} samples available, {k} required")
        by_family[family].append(row)

    def _score(rows: list[dict]) -> dict:
        count = len(rows)
        pass1 = sum(row["greedy_pass"] for row in rows) / count
        result = {"n_tasks": count, "pass@1": round(pass1, 4)}
        if k is not None:
            passk = sum(
                unbiased_pass_at_k(len(row["sample_passes"]),
                                   sum(row["sample_passes"]), k)
                for row in rows
            ) / count
            result[f"pass@{k}"] = round(passk, 4)
        return result

    output = {"overall": _score(task_results)}
    for family in sorted(by_family):
        output[family] = _score(by_family[family])
    output["proteval_score"] = _round_half_up(
        output["overall"]["pass@1"] * 100, 1)
    return output
