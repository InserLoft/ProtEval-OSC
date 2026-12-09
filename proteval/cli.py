"""Command-line interface for ProtEval.

Usage:
  python -m proteval validate <task_dir> [--n-random 100] [--seed 0]
  python -m proteval run --tasks <task_dir> --model <path> [--out results.json]
                         [--n 10] [--temperature 0.8] [--top-p 0.95]
                         [--seed 0] [--dtype float32] [--greedy-only]
  python -m proteval score --tasks <task_dir> --completions <json>
  python -m proteval dist --model <path> [--n 100] [--seed 0] [--dtype float32]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, checks, generate, scoring, tasks


def _print(msg: str) -> None:
    print(msg, flush=True)


def cmd_validate(args) -> int:
    loaded = tasks.load_tasks(args.task_dir)
    _print(f"loaded {len(loaded)} tasks from {args.task_dir}")
    bad = 0
    for t in loaded:
        has_family = any(c["type"] == "family" for c in t.checks)
        pending = has_family and not checks.family_backend_available() \
            and not args.hmm_dir
        report = checks.audit_task(t, n_random=args.n_random,
                                   seed=args.seed, hmm_dir=args.hmm_dir,
                                   family_pending=pending)
        status = "OK" if report["canonical_pass"] else "CANONICAL-FAIL"
        if pending:
            status += " (family check pending HMMER)"
        if report["canonical_error"]:
            status += f" (error: {report['canonical_error']})"
        if report["random_error"]:
            status += f" (random error: {report['random_error']})"
        if report["random_pass"] > 0:
            status += f" RANDOM-PASS {report['random_pass']}/{args.n_random}"
            bad += 1
        if not report["canonical_pass"]:
            bad += 1
        _print(f"  {t.id}: {status} "
              f"[random pass {report['random_pass']}/{report['random_n']}]")
    _print(f"validate: {len(loaded) - bad}/{len(loaded)} tasks clean")
    return 1 if bad else 0


def _run_one_task(model, tokenizer, task, args) -> dict:
    t0 = time.time()
    greedy = generate.generate_greedy(model, tokenizer, task.prefix,
                                      task.max_new_tokens)
    greedy_full = task.prefix + greedy
    try:
        greedy_pass = checks.all_passed(
            checks.run_checks(greedy_full, task.checks, args.hmm_dir))
    except checks.CheckError as e:
        _print(f"  [{task.id}] check error on greedy: {e}")
        greedy_pass = False
    sample_passes: list[bool] = []
    samples: list[str] = []
    if not args.greedy_only:
        samples = generate.generate_samples(
            model, tokenizer, task.prefix, args.n, task.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, seed=args.seed)
        for s in samples:
            full = task.prefix + s
            try:
                sample_passes.append(checks.all_passed(
                    checks.run_checks(full, task.checks, args.hmm_dir)))
            except checks.CheckError as e:
                _print(f"  [{task.id}] check error on sample: {e}")
                sample_passes.append(False)
    return {
        "task_id": task.id,
        "family": task.family,
        "greedy_completion": greedy,
        "greedy_pass": greedy_pass,
        "samples": samples,
        "sample_passes": sample_passes,
        "time_s": round(time.time() - t0, 1),
    }


def cmd_run(args) -> int:
    loaded = tasks.load_tasks(args.task_dir)
    if args.limit:
        loaded = loaded[:args.limit]
    _print(f"ProtEval v{__version__}: {len(loaded)} tasks, "
           f"model {args.model}, dtype {args.dtype}")
    model, tokenizer, info = generate.load_model(
        args.model, dtype=args.dtype,
        trust_remote_code=args.trust_remote_code)
    _print(f"model loaded: {info['params'] / 1e6:.0f}M params "
           f"in {info['load_time_s']}s ({info['dtype']})")
    results = []
    t0 = time.time()
    for i, t in enumerate(loaded, 1):
        r = _run_one_task(model, tokenizer, t, args)
        results.append(r)
        _print(f"  [{i}/{len(loaded)}] {t.id}: greedy="
              f"{'PASS' if r['greedy_pass'] else 'fail'} "
              f"samples={sum(r['sample_passes'])}/{len(r['sample_passes'])} "
              f"({r['time_s']}s)")
    scores = scoring.score_task_results(results, k=args.n)
    _print(f"scores: {json.dumps(scores)}")
    _print(f"ProtEval score: {scores['proteval_score']} / 100 "
           f"(overall pass@1 {scores['proteval_score']:.1f}%, "
           f"{scores['overall']['n_tasks']} tasks)")
    _print(f"total time: {time.time() - t0:.1f}s")
    out = {
        "proteval_version": __version__,
        "model": args.model,
        "model_info": info,
        "config": {"n": args.n, "temperature": args.temperature,
                   "top_p": args.top_p, "top_k": args.top_k,
                   "seed": args.seed, "dtype": args.dtype,
                   "greedy_only": args.greedy_only},
        "scores": scores,
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2),
                                  encoding="utf-8")
        _print(f"wrote {args.out}")
    return 0


def cmd_score(args) -> int:
    loaded = tasks.load_tasks(args.task_dir)
    by_id = {t.id: t for t in loaded}
    with open(args.completions, encoding="utf-8") as f:
        data = json.load(f)
    rows = data["results"] if isinstance(data, dict) else data
    task_results = []
    for r in rows:
        t = by_id.get(r["task_id"])
        if t is None:
            _print(f"  unknown task {r['task_id']}, skipped")
            continue
        greedy_full = t.prefix + r.get("greedy_completion", "")
        greedy_pass = checks.all_passed(
            checks.run_checks(greedy_full, t.checks, args.hmm_dir))
        sample_passes = []
        for s in r.get("samples", []):
            full = t.prefix + s
            sample_passes.append(checks.all_passed(
                checks.run_checks(full, t.checks, args.hmm_dir)))
        task_results.append({"task_id": t.id, "family": t.family,
                             "greedy_pass": greedy_pass,
                             "sample_passes": sample_passes})
    scores = scoring.score_task_results(task_results,
                                        k=(len(task_results[0]["sample_passes"]) or 10)
                                        if task_results else 10)
    _print(json.dumps(scores, indent=2))
    _print(f"ProtEval score: {scores['proteval_score']} / 100 "
           f"(overall pass@1 {scores['proteval_score']:.1f}%, "
           f"{scores['overall']['n_tasks']} tasks)")
    return 0


def cmd_dist(args) -> int:
    model, tokenizer, info = generate.load_model(
        args.model, dtype=args.dtype,
        trust_remote_code=args.trust_remote_code)
    _print(f"model loaded: {info['params'] / 1e6:.0f}M params "
           f"in {info['load_time_s']}s")
    seqs = generate.generate_samples(model, tokenizer, "", args.n, 200,
                                     temperature=0.8, top_p=0.95, top_k=50,
                                     seed=args.seed)
    # Unconditional sampling starts from the model's BOS; an empty prefix
    # yields free-running sequences.
    valid = 0
    charges, pis, gravies, lengths = [], [], [], []
    for s in seqs:
        ok, _ = checks.check_valid_aa(s)
        if ok and s:
            valid += 1
            charges.append(checks.charge_at_ph(s))
            pis.append(checks.isoelectric_point(s))
            gravies.append(checks.gravy(s))
            lengths.append(len(s))
    import statistics
    def _stats(xs):
        if not xs:
            return None
        return {"mean": round(statistics.mean(xs), 2),
                "min": round(min(xs), 2), "max": round(max(xs), 2)}
    report = {
        "model": args.model,
        "n": args.n,
        "valid_aa_fraction": round(valid / len(seqs), 3) if seqs else 0,
        "charge": _stats(charges),
        "pi": _stats(pis),
        "gravy": _stats(gravies),
        "length": _stats(lengths),
    }
    _print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="proteval",
                                description="ProtEval: pass@k for "
                                            "protein generators")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("validate", help="audit task files")
    pv.add_argument("task_dir")
    pv.add_argument("--n-random", type=int, default=100)
    pv.add_argument("--seed", type=int, default=0)
    pv.add_argument("--hmm-dir", default=None)
    pv.set_defaults(func=cmd_validate)

    pr = sub.add_parser("run", help="run a model on a task set")
    pr.add_argument("--tasks", dest="task_dir", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--out", default=None)
    pr.add_argument("--n", type=int, default=10)
    pr.add_argument("--temperature", type=float, default=0.8)
    pr.add_argument("--top-p", type=float, default=0.95)
    pr.add_argument("--top-k", type=int, default=50)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--dtype", default="float32",
                    choices=("float32", "float16"))
    pr.add_argument("--greedy-only", action="store_true")
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--hmm-dir", default=None)
    pr.add_argument("--trust-remote-code", action="store_true")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("score", help="score a completions file")
    ps.add_argument("--tasks", dest="task_dir", required=True)
    ps.add_argument("--completions", required=True)
    ps.add_argument("--hmm-dir", default=None)
    ps.set_defaults(func=cmd_score)

    pd = sub.add_parser("dist", help="distribution suite (unconditional)")
    pd.add_argument("--model", required=True)
    pd.add_argument("--n", type=int, default=100)
    pd.add_argument("--seed", type=int, default=0)
    pd.add_argument("--dtype", default="float32",
                    choices=("float32", "float16"))
    pd.add_argument("--trust-remote-code", action="store_true")
    pd.set_defaults(func=cmd_dist)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
