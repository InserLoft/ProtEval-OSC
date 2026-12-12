"""Command-line interface for ProtEval."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

from . import __version__, checks, generate, scoring, tasks


def _print(message: str) -> None:
    print(message, flush=True)


def cmd_validate(args) -> int:
    if args.n_random <= 0:
        raise ValueError("--n-random must be positive")
    loaded = tasks.load_tasks(args.task_dir)
    _print(f"loaded {len(loaded)} tasks from {args.task_dir}")
    bad = 0
    for task in loaded:
        has_family = any(check["type"] == "family" for check in task.checks)
        pending = has_family and not checks.family_backend_available() and not args.hmm_dir
        report = checks.audit_task(task, n_random=args.n_random, seed=args.seed,
                                   hmm_dir=args.hmm_dir, family_pending=pending)
        status = ("PENDING" if pending else
                  ("OK" if report["canonical_pass"] else "CANONICAL-FAIL"))
        if pending:
            status += " (family check pending HMMER)"
        if report["canonical_error"]:
            status += f" (error: {report['canonical_error']})"
        if report["random_error"]:
            status += f" (random error: {report['random_error']})"
        if report["random_pass"] > 0:
            status += f" RANDOM-PASS {report['random_pass']}/{args.n_random}"
        if (pending or report["random_pass"] > 0 or not report["canonical_pass"]
                or report["canonical_error"] or report["random_error"]):
            bad += 1
        _print(f"  {task.id}: {status} "
               f"[random pass {report['random_pass']}/{report['random_n']}]")
    _print(f"validate: {len(loaded) - bad}/{len(loaded)} tasks clean")
    return 1 if bad else 0


def _evaluate(sequence: str, task, hmm_dir: str | None) -> dict:
    try:
        results = checks.run_checks(sequence, task.checks, hmm_dir)
        return {"status": "passed" if checks.all_passed(results) else "failed",
                "checks": results, "error": None}
    except checks.CheckError as error:
        return {"status": "error", "checks": None, "error": str(error)}


def _run_one_task(model, tokenizer, task, args) -> dict:
    started = time.time()
    greedy = generate.generate_greedy(
        model, tokenizer, task.prefix, task.max_new_tokens)
    greedy_result = _evaluate(task.prefix + greedy, task, args.hmm_dir)
    samples = []
    sample_results = []
    if not args.greedy_only:
        samples = generate.generate_samples(
            model, tokenizer, task.prefix, args.n, task.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, seed=args.seed)
        sample_results = [
            _evaluate(task.prefix + sample, task, args.hmm_dir)
            for sample in samples
        ]
    return {
        "task_id": task.id,
        "family": task.family,
        "greedy_completion": greedy,
        "greedy_status": greedy_result["status"],
        "greedy_pass": (greedy_result["status"] == "passed"
                        if greedy_result["status"] != "error" else None),
        "greedy_checks": greedy_result["checks"],
        "greedy_error": greedy_result["error"],
        "samples": samples,
        "sample_statuses": [result["status"] for result in sample_results],
        "sample_passes": [
            result["status"] == "passed" if result["status"] != "error" else None
            for result in sample_results
        ],
        "sample_errors": [result["error"] for result in sample_results],
        "time_s": round(time.time() - started, 1),
    }


def _result_rows(results: list[dict]) -> list[dict]:
    return [{
        "task_id": row["task_id"],
        "family": row["family"],
        "greedy_pass": row["greedy_pass"],
        "sample_passes": row["sample_passes"],
    } for row in results]


def cmd_run(args) -> int:
    all_tasks = tasks.load_tasks(args.task_dir)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        loaded = all_tasks[:args.limit]
    else:
        loaded = all_tasks
    complete = len(loaded) == len(all_tasks)
    if args.n <= 0 and not args.greedy_only:
        raise ValueError("--n must be positive unless --greedy-only is used")

    _print(f"ProtEval v{__version__}: {len(loaded)} tasks, "
           f"model {args.model}, dtype {args.dtype}, device {args.device}")
    model, tokenizer, info = generate.load_model(
        args.model, dtype=args.dtype, trust_remote_code=args.trust_remote_code,
        device=args.device)
    _print(f"model loaded: {info['params'] / 1e6:.0f}M params "
           f"in {info['load_time_s']}s ({info['dtype']}, {info['device']})")

    results = []
    started = time.time()
    for index, task in enumerate(loaded, 1):
        result = _run_one_task(model, tokenizer, task, args)
        results.append(result)
        sample_summary = (
            f"samples={sum(value is True for value in result['sample_passes'])}/"
            f"{len(result['sample_passes'])}"
            if result["sample_passes"] else "samples=not-run"
        )
        _print(f"  [{index}/{len(loaded)}] {task.id}: "
               f"greedy={result['greedy_status']} {sample_summary} "
               f"({result['time_s']}s)")

    has_errors = any(
        row["greedy_status"] == "error" or "error" in row["sample_statuses"]
        for row in results
    )
    scores = None
    if not has_errors:
        scores = scoring.score_task_results(
            _result_rows(results), k=None if args.greedy_only else args.n)
        scope = "complete" if complete else "partial"
        _print(f"{scope} scores: {json.dumps(scores)}")
        _print(f"ProtEval score ({scope}): {scores['proteval_score']} / 100")
    else:
        _print("Scores withheld: one or more checks could not be evaluated.")

    output = {
        "proteval_version": __version__,
        "model": args.model,
        "model_info": info,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "complete": complete,
        "official_score_eligible": complete and not has_errors,
        "config": {
            "n": 0 if args.greedy_only else args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
            "dtype": args.dtype,
            "device": info["device"],
            "greedy_only": args.greedy_only,
        },
        "scores": scores,
        "results": results,
        "time_s": round(time.time() - started, 1),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
        _print(f"wrote {args.out}")
    return 2 if has_errors else 0


def cmd_score(args) -> int:
    loaded = tasks.load_tasks(args.task_dir)
    by_id = {task.id: task for task in loaded}
    with open(args.completions, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["results"] if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("completions must contain a results list")
    supplied_ids = [row.get("task_id") for row in rows]
    if len(supplied_ids) != len(set(supplied_ids)):
        raise ValueError("completions contain duplicate task ids")
    expected_ids = set(by_id)
    if set(supplied_ids) != expected_ids:
        missing = sorted(expected_ids - set(supplied_ids))
        unknown = sorted(set(supplied_ids) - expected_ids)
        raise ValueError(f"task set mismatch; missing={missing}, unknown={unknown}")

    sample_counts = {len(row.get("samples", [])) for row in rows}
    if len(sample_counts) != 1:
        raise ValueError("all tasks must have the same number of samples")
    sample_count = sample_counts.pop()
    k = sample_count if sample_count else None

    task_results = []
    for row in rows:
        task = by_id[row["task_id"]]
        if not isinstance(row.get("greedy_completion"), str):
            raise ValueError(f"{task.id}: missing greedy_completion")
        greedy = _evaluate(task.prefix + row["greedy_completion"],
                           task, args.hmm_dir)
        if greedy["status"] == "error":
            raise checks.CheckError(
                f"{task.id}: greedy check unavailable: {greedy['error']}")
        sample_passes = []
        for sample in row.get("samples", []):
            if not isinstance(sample, str):
                raise ValueError(f"{task.id}: sample completions must be strings")
            evaluated = _evaluate(task.prefix + sample, task, args.hmm_dir)
            if evaluated["status"] == "error":
                raise checks.CheckError(
                    f"{task.id}: sample check unavailable: {evaluated['error']}")
            sample_passes.append(evaluated["status"] == "passed")
        task_results.append({
            "task_id": task.id,
            "family": task.family,
            "greedy_pass": greedy["status"] == "passed",
            "sample_passes": sample_passes,
        })

    scores = scoring.score_task_results(task_results, k=k)
    _print(json.dumps(scores, indent=2))
    _print(f"ProtEval score: {scores['proteval_score']} / 100")
    return 0


def cmd_dist(args) -> int:
    model, tokenizer, info = generate.load_model(
        args.model, dtype=args.dtype, trust_remote_code=args.trust_remote_code,
        device=args.device)
    _print(f"model loaded: {info['params'] / 1e6:.0f}M params "
           f"in {info['load_time_s']}s ({info['device']})")
    sequences = generate.generate_samples(
        model, tokenizer, "", args.n, 200, temperature=0.8,
        top_p=0.95, top_k=50, seed=args.seed)
    valid = 0
    charges, pis, gravies, lengths = [], [], [], []
    for sequence in sequences:
        ok, _ = checks.check_valid_aa(sequence)
        if ok and sequence:
            valid += 1
            charges.append(checks.charge_at_ph(sequence))
            pis.append(checks.isoelectric_point(sequence))
            gravies.append(checks.gravy(sequence))
            lengths.append(len(sequence))
    import statistics

    def stats(values):
        if not values:
            return None
        return {"mean": round(statistics.mean(values), 2),
                "min": round(min(values), 2), "max": round(max(values), 2)}

    report = {
        "model": args.model,
        "model_info": info,
        "n": args.n,
        "valid_aa_fraction": round(valid / len(sequences), 3) if sequences else 0,
        "charge": stats(charges),
        "pi": stats(pis),
        "gravy": stats(gravies),
        "length": stats(lengths),
    }
    _print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proteval", description="ProtEval: pass@k for protein generators")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    validate = sub.add_parser("validate", help="audit task files")
    validate.add_argument("task_dir")
    validate.add_argument("--n-random", type=int, default=100)
    validate.add_argument("--seed", type=int, default=0)
    validate.add_argument("--hmm-dir", default=None)
    validate.set_defaults(func=cmd_validate)

    run = sub.add_parser("run", help="run a model on a task set")
    run.add_argument("--tasks", dest="task_dir", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", default=None)
    run.add_argument("--n", type=int, default=10)
    run.add_argument("--temperature", type=float, default=0.8)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--top-k", type=int, default=50)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--dtype", default="float32",
                     choices=("float32", "float16", "bfloat16"))
    run.add_argument("--device", default="auto",
                     help="auto, cpu, cuda, or a CUDA device such as cuda:1")
    run.add_argument("--greedy-only", action="store_true")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--hmm-dir", default=None)
    run.add_argument("--trust-remote-code", action="store_true")
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", help="score a completions file")
    score.add_argument("--tasks", dest="task_dir", required=True)
    score.add_argument("--completions", required=True)
    score.add_argument("--hmm-dir", default=None)
    score.set_defaults(func=cmd_score)

    dist = sub.add_parser("dist", help="distribution suite (unconditional)")
    dist.add_argument("--model", required=True)
    dist.add_argument("--n", type=int, default=100)
    dist.add_argument("--seed", type=int, default=0)
    dist.add_argument("--dtype", default="float32",
                      choices=("float32", "float16", "bfloat16"))
    dist.add_argument("--device", default="auto")
    dist.add_argument("--trust-remote-code", action="store_true")
    dist.set_defaults(func=cmd_dist)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
