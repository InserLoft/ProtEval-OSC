# Evaluation protocol, v1.1

This document describes the operational rules introduced for the ProtEval OSC
1.1 development series. The v1.0 task set remains frozen and is not silently
changed by harness updates.

## Evaluation states

Every completion has one of two model outcomes when all required checks run:

- passed: all configured checks ran and passed.
- failed: all configured checks ran and at least one did not pass.

If a required checker cannot run because its executable, library, or HMM data
is unavailable, the result is error. An evaluation error is not a model
failure and must not be included in a score.

## Scores

- ProtEval Score is greedy pass@1 multiplied by 100.
- Sampled pass@k is reported separately.
- A greedy-only run has no sampled pass@k value.
- A run using --limit is a partial evaluation and is not eligible for an
  official full-set score.
- A complete score requires one result for every task in the selected set.
- A score is withheld if any required check returned an evaluation error.

The unbiased estimator is pass@k = 1 - C(n-c, k) / C(n, k), where n is the
number of generated samples and c is the number that pass.

## Generation

The harness supports --device auto, cpu, cuda, or a specific CUDA device such
as cuda:1. CPU runs currently use float32. CUDA runs support float32, float16,
and bfloat16 when the selected device supports it.

Custom model Python code is not imported unless --trust-remote-code is
provided. Only enable this option for model repositories whose code has been
reviewed and is trusted.

The run output records the resolved device, dtype, Python version, PyTorch
version, platform, generation settings, per-task results, and whether the
selected task set was evaluated in full.

## Task validation

Task files are validated before evaluation. Lengths must be integer bounds,
numeric property ranges must be finite and ordered, family E-values must be
positive, check names must be unique, and provenance must include a non-empty
UniProt accession. Canonical solutions must fit within the generation token budget.
Biopython ProtParam is the single normative implementation for charge, pI, and
GRAVY; missing Biopython is an evaluation error, not a reason to use a fallback.

When a sequence contains non-standard amino-acid characters, the valid-AA
check fails and the remaining checks are marked as not evaluated. Invalid
characters are never silently removed to improve a model's score.
