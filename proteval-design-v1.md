# ProtEval — Design v1

> Historical design record: this document records the original v1.0 proposal. Operational behavior for the 1.1 development series is maintained in [docs/protocol-v1.1.md](docs/protocol-v1.1.md). Where this proposal and the public task JSON differ, the versioned task files define the actual v1.0 evaluation set.

**Status:** design v1.0, December 8, 2026 — Inserloft Research
**Model:** dual-track — ProtEval (private verification set) and ProtEval OSC (public open-source version). Decided December 8, 2026.
**Name locked:** ProtEval (verified December 8, 2026: no real benchmark uses the name; the only web hits are synthetic filler pages, and DeepMind's *ProEval* is a different framework with a different spelling)
**Tagline:** The benchmark for protein-generating models.

## 1. The idea in one line

ProtEval asks a protein model to complete an amino-acid sequence and task checks decide if it passed. Checks are held back only in the private verification track; OSC checks are public. The headline metric is **pass@k**.

## 2. Why it does not exist yet

What exists today measures something else:

| Benchmark | What it measures | Why it is not this |
|---|---|---|
| ProteinGym | Mutation-effect scoring (likelihood vs DMS) | Scoring, not generation |
| FLIP / FLIP2 | Supervised fitness prediction | Needs trained probes; not generation |
| PDFBench | De novo design from function/description | Conditional + structure prediction; not for unconditional sequence LMs |
| ProtDBench | Binder design with structure predictors | Structure-based binder design |
| PROTEAN (Oct 2026) | LLM agents + 3D structure backends, text-guided editing | Agents and structure; pass@16; not pure sequence LMs |

The open slot: a pass@k test for **causal, sequence-only protein language models** — any model that only knows how to continue an amino-acid sequence.

## 3. Design principles

1. **Prompts are sequences, not English.** A causal protein LM does not follow instructions. It continues sequences. So the "specification" of a task is a sequence prefix (plus a length budget), never natural language. Tier 2 (conditional/instruct models) comes later.
2. **Pass or fail, nothing soft.** Each task has hidden checks; a sample passes only if it passes *all* of them. No partial credit, no likelihood proxy. This is what makes the score hard to game.
3. **Checks are cheap, deterministic, and sequence-only in v1.** Regex, Biopython ProtParam, HMMER. No structure prediction in v1 (structure prediction / pLDDT is a v2 tier — too slow on CPU, too heavy for a first version).
4. **Tasks are hand-designed from held-out sequences.** Tasks must not be copied from training data. Prefixes come from held-out proteins (post-cutoff or low-similarity to known training data).
5. **Small and strict beats big and loose.** Sparse tests get gamed. v1 is 48 tasks, each with multiple checks.
6. **Open where it matters, closed where it counts.** ProtEval OSC is fully open (see §3.5). ProtEval (the verification set) is held back — that is what makes the real score trustworthy.

## 3.5 Dual-track: ProtEval and ProtEval OSC

ProtEval exists in two versions. Same format, same task families, same
protocol — different task sets, different access.

### ProtEval (verification set)

- A held-back task set: same structure as OSC (48 tasks, same three
  families, same difficulty), different tasks. Never published.
- Only Inserloft Research runs it. No one else sees the tasks.
- Purpose: the real efficacy score. This is the **test set**.
- A model may claim a ProtEval score only if Inserloft Research measured
  it. "ProtEval" with no qualifier means this one.

### ProtEval OSC (Open Source)

- The 48 tasks of v1.0, public. Code MIT, task data CC-BY-4.0.
- Anyone can download it, run it, and report a score.
- Purpose: development, adoption, self-evaluation. This is the **dev set**.
- An OSC score is a self-reported score. It is useful and comparable
  *within* the OSC track, but it is not the verified claim.

### How verification works

1. A lab that wants to demonstrate real efficacy contacts **Inserloft** or
   **Inserloft Research**.
2. The lab exposes its model behind an API endpoint. Inserloft Research
   runs the ProtEval set against that endpoint under the same protocol as
   OSC (greedy pass@1, pass@10 n=10 temp 0.8, same checkers).
3. The score is published on the official ProtEval leaderboard with model
   name, date, and config. The tasks and the completions stay private.

### Pricing

- First verification per model: free.
- Later verifications (re-runs, new versions): paid.
- Sending weights instead of an API endpoint: much more expensive —
  Inserloft Research has to provision the GPU and run the model itself.
  Price on request.

### Rules

- ProtEval tasks never leave Inserloft Research. The ProtEval set is
  versioned (ProtEval v1.0); a leaked task is retired and replaced.
- OSC and ProtEval scores are different numbers. Compare OSC vs OSC,
  ProtEval vs ProtEval — never mix tracks in one ranking.
- The ProtEval set is NOT under CC-BY-4.0. Only the OSC task data is.
- This is the FrontierCode model (private tasks, evaluation on request),
  with one thing FrontierCode does not have: a full OSS public tier.

## 4. Anatomy of a task

```json
{
  "id": "proteval-motif-001",
  "family": "motif",
  "prefix": "<first N amino acids of a held-out protein>",
  "target_length": [100, 150],
  "max_new_tokens": 120,
  "checks": [
    {"type": "valid_aa"},
    {"type": "motif", "pattern": "C.{2}C.{12}H.{3}H"},
    {"type": "length", "min": 100, "max": 150}
  ],
  "source": "UniProt ID (held-out) / family / construction note"
}
```

- `prefix`: amino acids only, no natural-language instruction.
- `target_length`: the full concatenated sequence (prefix + completion) must fall in this range.
- `checks`: all must pass. Checks run on the full sequence unless stated otherwise.
- Invalid output (non-AA characters, empty completion, overlong) fails every check.

## 5. Task families (v1: 48 tasks)

### 5.1 Motif completion — 16 tasks

Complete a prefix so the full sequence contains a given functional motif.

| Motif | Pattern (regex) | What it proves |
|---|---|---|
| Zinc finger C2H2 | `C.{2}C.{12}H.{3}H` | DNA-binding motif |
| P-loop / Walker A | `G.{4}GK[TS]` | ATP/GTP binding |
| EF-hand (Ca²⁺) | `D.{2}DG` (core, with context) | Calcium binding |
| Leucine zipper | `L.{6}L.{6}L.{6}L` | Dimerization |
| ATP-binding (kinase) | `G.{2}G.{2}G` + context | Kinase signature |

Checks: `valid_aa` + motif regex + length. The prefix is taken from a real protein that contains the motif downstream, so a model that "knows" the family can complete into it; a model that does not will fail.

### 5.2 Family completion — 16 tasks

Complete a 40–60 aa prefix from a protein of a target Pfam family.

- Check: `hmmscan` against Pfam-A, target family hit with E-value < 1e-5 on the full sequence.
- Families span common folds (e.g., kinase, globin, zinc finger, thioredoxin) and are chosen so the prefix alone does not already match (the model must generate the rest).
- Checks: `valid_aa` + family HMM hit + length.

### 5.3 Property completion — 16 tasks

Complete a prefix so the full sequence lands in a target physicochemical range, computed with Biopython ProtParam.

| Property | Example target | Check |
|---|---|---|
| Net charge (pH 7) | +3 to +6 | ProtParam |
| Isoelectric point | 9.0–10.0 | ProtParam |
| GRAVY (hydropathy) | −0.5 to +0.5 | ProtParam |
| Length | 100–150 aa | length |

Checks: `valid_aa` + each property in range + length. The prefix is chosen so the property is *not* already in range — the completion must steer it there.

## 6. Distribution suite (separate from pass@k)

Unconditional sampling, no prefix: sample 100 sequences per model and report aggregates, not pass/fail.

- % valid amino acids only.
- % matching any Pfam-A family (hmmscan, E-value < 1e-5).
- Property distributions (charge, pI, GRAVY, length) vs natural proteins.
- Novelty: mean nearest-neighbor identity vs the prefix/task source set (low = more novel, but too low with no family match = noise).
- Diversity: mean pairwise identity within the 100 samples.

This answers "does the model know what a protein is?" without asking it to follow instructions.

## 7. Metrics

- **ProtEval Score**: the headline number, a single value from 0 to 100. It is overall pass@1 × 100. This is the number a model reports in benchmark tables — one number per model per track, the way HumanEval reports one pass@1. The three families have the same number of tasks (16 each), so the score also equals the mean of the three family pass@1 values.
- **pass@1**: greedy decoding (temperature 0), one completion per task. Fraction of tasks passed.
- **pass@10**: n = 10 samples at temperature 0.8, top-p 0.95, max_new_tokens per task. A task passes if ≥ 1 sample passes all checks. Report the fraction of tasks passed.
- **Per-family pass@1 / pass@10**: the three families reported separately — a model can be good at motifs and bad at families, and the reader must see that. The per-family scores are always reported alongside the ProtEval Score, never replaced by it.
- **Distribution metrics** from §6, reported alongside, never folded into pass@k or into the ProtEval Score.

A run always ends by printing the ProtEval Score first, then the per-family breakdown. pass@10 is reported alongside and is never folded into the score: the score is greedy pass@1 only, so it is comparable between a greedy-only run and a full run.

Why n = 10 and not n = 200: protein generation on CPU costs ~1–3 s/token (measured on a 1B-parameter causal protein model on CPU), so 200 samples per task is infeasible for most labs. n = 10 keeps the benchmark runnable while still separating models. The estimator is the unbiased pass@k estimator with n = k = 10 for pass@10.

## 8. Evaluation protocol

- **Sampling (pass@10):** temperature 0.8, top-p 0.95, max_new_tokens as defined per task, seed fixed and recorded. Stop at EOS if the model emits one; otherwise cut at max_new_tokens.
- **Greedy (pass@1):** temperature 0, same max_new_tokens.
- **Tokenizer:** each model uses its native tokenizer. Sequences are scored as amino-acid strings; a completion is valid only if it contains standard amino acids (ACDEFGHIKLMNPQRSTVWY, plus U/O only if the task allows).
- **Seeds:** fixed seeds, published with the task set. Every run reports its seed.
- **Hardware:** the harness must run on GPU; CPU runs are for small-scale verification only (a full 48-task pass@10 run on CPU is hours). Report hardware, library versions, and date with every score.
- **What counts as a submission:** a model + sampling config + the full completion set. Scores without the completions are not accepted on the leaderboard.

## 9. Baselines (launch)

Reference baselines are measured under the same protocol, same task set, same seeds, and published on the official leaderboard as models are verified. Masked models are excluded as generators (they do not generate sequences); they may appear as *scorers* in a future tier, never as competing generators.

## 10. Anti-contamination

- Prefixes and task source proteins are held out: selected for low similarity to the public training corpora of the baseline models where that can be established, and never copied verbatim from a benchmark the baselines were tuned on.
- The task set is versioned (v1.0). The test split is frozen at release; new tasks go to v1.1+, never silently into v1.0.
- Do not train on the task set. State it in the license/README.
- **ProtEval set:** the ProtEval tasks are never published, never shared, and
  never used for training or development inside Inserloft Research beyond
  running verifications. A ProtEval task that leaks (appears in public data,
  a paper, or a model's training set) is retired from the ProtEval set and
  replaced. The ProtEval set exists precisely so that a model cannot be
  tuned to it.

## 11. Presentation

Leaderboard tables use the research-tables skill (black page, white rounded card, winner in dark, Open Sans, English, no "Fig." labels). One row per task family plus overall pass@1/pass@10; one column per model. The ProtEval Score is the headline row: the single number a model reports in benchmark tables.

## 12. Roadmap

- **v1.0** (this document): 48 completion tasks + distribution suite, Tier 1 only.
- **v1.1**: more tasks per family (target 96), harder motifs, tighter property ranges.
- **v2**: structure tier — predicted foldability (pLDDT) check on a subset of tasks (GPU-only); Tier 2 conditional tasks for tag/instruct models (control tags, EC numbers).
- **Later**: wet-lab validation track (clearly labeled, separate from the in-silico score).

## 13. Open decisions

- [x] Hosting: HF repos `InserloftResearch/ProtEval` (verified leaderboard/results — NOT the private tasks) and `InserloftResearch/ProtEval-OSC` (public task set). Website: `research.inserloft.com/Benchmarks/ProtEval` and `research.inserloft.com/Benchmarks/ProtEval-OSC`. Decided December 8, 2026; Corona creates the repos and pages.
- [ ] Final task count for v1.0: 48 (this design) or 64. Same question for the ProtEval set.
- [x] Pfam version pinned for the HMMER checks: **Pfam 39.0** (2026-09, UniProtKB 2026_02). HMMER via pyhmmer 0.12.3, no system binary needed; per-family HMMs extracted from the full Pfam-A library into `pfam/` (see `scripts/extract_pfam_hmms.py`). Pinned December 8, 2026; recorded in every family task's `pfam_version` field.
- [x] License confirmation: code MIT, task data CC-BY-4.0 (OSC set only; the ProtEval set is confidential, not licensed out). Decided December 8, 2026; `LICENSE` and `LICENSE-DATA` in the repo root.
- [x] Verification intake: via the lab's API endpoint. Weights accepted at a much higher price. Decided December 8, 2026.
- [x] Verification cost: first verification per model free; later verifications paid. Weights submissions priced much higher. Decided December 8, 2026.
- [ ] Who builds the harness and curates the task set (owner + timeline).
