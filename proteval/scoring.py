"""Scoring for ProtEval: pass@1 (greedy) and pass@10 (sampling).

pass@k uses the unbiased estimator:
  pass@k = 1 - C(n - c, k) / C(n, k)
where n = samples per task and c = passing samples. With n = k = 10 this
reduces to "at least one of the 10 samples passed".
"""

from __future__ import annotations

import math
from collections import defaultdict


def _comb(n: int, k: int) -> int:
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
    Returns overall + per-family pass@1 and pass@k.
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
        return {"n_tasks": n, "pass@1": round(p1, 4),
                f"pass@{k}": round(pk, 4)}

    out = {"overall": _score(task_results)}
    for fam in sorted(by_family):
        out[fam] = _score(by_family[fam])
    return out
