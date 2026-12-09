"""Scoring for ProtEval: pass@1 (greedy) and pass@10 (sampling).

pass@k uses the unbiased estimator:
  pass@k = 1 - C(n - c, k) / C(n, k)
where n = samples per task and c = passing samples. With n = k = 10 this
reduces to "at least one of the 10 samples passed".

The headline number is the ProtEval Score (0-100): overall pass@1 x 100.
It is the single number a model reports in benchmark tables; the
per-family pass@1/pass@10 values are reported alongside it.
"""

from __future__ import annotations

import math
from collections import defaultdict


def _round_half_up(x: float, ndigits: int = 1) -> float:
    """Round half up (6.25 -> 6.3), not banker's rounding.

    A benchmark score must match what a reader computes by hand: 3/48
    is 6.25%, shown as 6.3. Python's round() would give 6.2.
    """
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-ndigits)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - _comb(n - c, k) / _comb(n, k)


def score_task_results(task_results: list[dict], k: int = 10) -> dict:
    """Score a list of per-task results.

    Each entry: {"task_id", "family", "greedy_pass": bool,
                 "sample_passes": [bool, ...]}.
    Returns overall + per-family pass@1 and pass@k, plus the headline
    ProtEval Score (0-100): overall pass@1 x 100. The three families
    have the same number of tasks, so the score also equals the mean of
    the three family pass@1 values. pass@k is reported alongside and is
    never folded into the score.
    """
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in task_results:
        by_family[r["family"]].append(r)

    def _score(rows: list[dict]) -> dict:
        n = len(rows)
        p1 = sum(1 for r in rows if r["greedy_pass"]) / n if n else 0.0
        pk = 0.0
        for r in rows:
            samples = r["sample_passes"]
            pk += unbiased_pass_at_k(len(samples), sum(samples), k)
        pk = pk / n if n else 0.0
        out = {"n_tasks": n, "pass@1": round(p1, 4)}
        # k == 1 would collide with the greedy pass@1 key and overwrite
        # it with the (empty-sample) sampled value; a sampled pass@1 is
        # meaningless, so it is simply not reported.
        if k != 1:
            out[f"pass@{k}"] = round(pk, 4)
        return out

    out = {"overall": _score(task_results)}
    for fam in sorted(by_family):
        out[fam] = _score(by_family[fam])
    out["proteval_score"] = _round_half_up(out["overall"]["pass@1"] * 100, 1)
    return out
