# ProtEval OSC

**The benchmark for protein-generating models.**

ProtEval asks a causal protein language model to complete an amino-acid
sequence and hidden checks decide if it passed. Prompts are sequences, not
English: the model receives a prefix and completes it. The headline metric
is **pass@k** (pass@1 greedy, pass@10 with n=10 samples at temperature 0.8).

Every run ends with a single headline number, the **ProtEval Score**
(0-100): overall pass@1 × 100. It is the number a model reports in
benchmark tables — one number per model per track. The per-family
pass@1/pass@10 scores are reported alongside it, never replaced by it.

Status: v1.0 (December 8, 2026). 48 tasks and harness built and validated
(48/48 canonical pass, 0/100 random pass per task).
See [proteval-design-v1.md](proteval-design-v1.md) for the full design.

## Two versions

- **ProtEval:** the held-back verification set (same format, same families,
  same difficulty as OSC, different tasks). Only Inserloft Research runs
  it. A lab that wants to demonstrate real efficacy contacts Inserloft or
  Inserloft Research for verification; the score is published on the
  official leaderboard. This is the test set. "ProtEval" with no qualifier
  means this one.
- **ProtEval OSC (Open Source):** the 48 tasks of v1.0, open. Code MIT,
  task data CC-BY-4.0. Anyone can run it and report a score. This is the
  dev set.

OSC and ProtEval scores are different numbers — compare within a track,
never across tracks.

## Verification

To get a verified ProtEval score, contact Inserloft or Inserloft Research.
The lab exposes its model behind an API endpoint; Inserloft Research runs
the held-back set and publishes the score on the official leaderboard.
First verification per model is free; later verifications are paid.
Submitting weights instead of an API endpoint costs much more.

## Layout

```
ProtEval-OSC/
  tasks/v1.0/        # the 48 tasks (JSON) + manifest — CC BY 4.0
  proteval/          # harness: loader, generation, checks, scoring — MIT
  pfam/              # Pfam 39.0 HMMs for the 16 family tasks
  scripts/           # task curation and HMM extraction
  proteval-design-v1.md
  LICENSE            # MIT (code)
  LICENSE-DATA       # CC BY 4.0 (task data)
```

## License

- Code: MIT License — see `LICENSE`.
- Task data: CC BY 4.0 — see `LICENSE-DATA`. Attribution: "ProtEval v1.0
  task set, by Inserloft Research, licensed under CC BY 4.0."

## Baselines (launch)

Reference baselines are measured under the same protocol, same task set, same seeds, and published on the official leaderboard as models are verified. This repository ships no model-specific results.
