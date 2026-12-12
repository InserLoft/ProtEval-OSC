# ProtEval OSC

**The benchmark for protein-generating models.**

ProtEval OSC evaluates causal protein language models on amino-acid sequence
completion. A model receives a protein prefix and generates a continuation;
the public task checks are applied to the complete sequence.

The headline **ProtEval Score** is greedy pass@1 multiplied by 100. Sampled
pass@k and per-family results are reported separately.

## Status

The public v1.0 task set remains frozen at 48 tasks. The 1.1 development
series improves the evaluation harness, task validation, error handling, and
reproducibility without silently changing those task definitions.

The v1.0 manifest records 48/48 canonical solutions passing and 0/100 random
sequences passing per task. These are curation checks, not evidence that every
passing completion is biologically functional or resistant to contamination.

## Tracks

- **ProtEval:** the held-back verification set, administered by Inserloft
  Research. It is not included in this repository.
- **ProtEval OSC:** the public development set in this repository. Its tasks
  and checks are inspectable, so its scores are self-reported development
  results, not private-set verification claims.

Scores from the two tracks are distinct and should not be compared directly.

## Installation

The pinned runtime dependencies are listed in requirements.txt. The reference
environment is Python 3.12.

~~~bash
python -m pip install -e .
python -m pip install -r requirements-dev.txt
~~~

For CPU-only installations, install the matching CPU build of PyTorch before
installing the remaining requirements. CUDA builds should be installed using
the PyTorch instructions for the target system.

## Usage

Validate the public task set:

~~~bash
python -m proteval validate tasks/v1.0 --n-random 100 --seed 0
~~~

Run a model on the full task set:

~~~bash
python -m proteval run --tasks tasks/v1.0 --model MODEL_ID --device auto --dtype float32 --n 10 --seed 0 --out results.json
~~~

Run greedy-only evaluation:

~~~bash
python -m proteval run --tasks tasks/v1.0 --model MODEL_ID --greedy-only --device auto --out greedy-results.json
~~~

Re-score saved completions:

~~~bash
python -m proteval score --tasks tasks/v1.0 --completions results.json
~~~

Inspect unconditional sequence distributions:

~~~bash
python -m proteval dist --model MODEL_ID --device auto --n 100
~~~

Audit task provenance and deterministic sequence controls:

~~~bash
python scripts/audit_tasks.py --tasks tasks/v1.0 --out audit-report.json
~~~

To compare canonical fragments with current UniProt records, add
--verify-uniprot. This requires network access and reports source-sequence
drift rather than changing any task.

Build a pilot panel of real-sequence criterion controls from reviewed UniProt
entries (requires network access and, for family tasks, the matching Pfam HMM):

~~~bash
python scripts/build_real_sequence_controls.py --task-id osc-family-001 --count 5 --out audit/real-controls-family-001.json
~~~

These are not experimentally validated biological negatives. Review the
selection rules and limitations in
[docs/real-sequence-controls.md](docs/real-sequence-controls.md).

Use --trust-remote-code only when the model repository's Python code has
been reviewed and is trusted. The default does not import custom model code.

## Result interpretation

Each check has a model outcome of pass or fail only when it could be
executed. A missing HMM, unavailable HMMER backend, or other checker failure
is an evaluation error, not a model failure. Runs with evaluation errors
withhold the score.

A run using --limit is partial and is marked as ineligible for an official
full-set score. Greedy-only runs report no sampled pass@k value.

The deterministic controls in the curation audit are synthetic stress tests,
not biologically annotated negative examples. See
docs/curation-audit-v1.0.md for scope and limitations.

See docs/protocol-v1.1.md for the operational rules and
proteval-design-v1.md for the original benchmark rationale.

## Repository layout

~~~
ProtEval-OSC/
  tasks/v1.0/        # 48 public tasks and their manifest
  proteval/          # loader, generation, checks, scoring, CLI
  pfam/              # Pfam 39.0 HMMs for family tasks
  scripts/           # task curation and HMM extraction
  tests/             # automated tests
  docs/              # protocol and development notes
~~~

## License

- Code: MIT License, see LICENSE.
- Task data: CC BY 4.0, see LICENSE-DATA.

Attribution: ProtEval OSC v1.0 task set, by Inserloft Research, licensed
under CC BY 4.0.

## Baselines

This repository does not currently publish model-specific baseline results.
A baseline should include its model revision, generation configuration,
hardware, environment, and full task-level completions.
