# ProtEval OSC v1.0 curation audit

## Scope and invariants

This audit layer is read-only with respect to tasks/v1.0. It does not rewrite
task JSON, canonical sequences, thresholds, the manifest, or the 48-task
composition. Harness and audit improvements must not be presented as a new
task-set release.

Passing a sequence-level check is not evidence of experimentally demonstrated
biological function.

## What the existing records establish

The v1.0 task files contain a UniProt accession, selected descriptive fields,
a canonical fragment, and a human-readable construction note. The manifest
contains the original canonical-check and random-sequence audit records.
Family tasks identify a Pfam accession and version, and some contain a short
HMM evidence string.

The original manifest records canonical solutions passing and 0/100 random
sequences passing for each task. This is an initial sanity check, not a
biological-negative validation or a contamination audit.

## Provenance gaps

The v1.0 task records do not consistently preserve:

- the exact UniProt query that selected each source record;
- the retrieval timestamp and API response snapshot;
- UniProt entry and sequence version identifiers at curation time;
- a full-source-sequence checksum;
- explicit zero-based, half-open fragment coordinates as structured fields;
- the precise HMMER/PyHMMER version, command parameters, and complete hit/domain
  table for each family task;
- the random-audit seed and generator details for each task in a structured,
  independently reproducible record.

These are historical gaps. The audit reports them as missing; it does not
infer or fabricate the original query, retrieval date, or tool run.

## Audit command

Run from the repository root:

~~~bash
python scripts/audit_tasks.py --tasks tasks/v1.0 --out audit-report.json
~~~

The default run validates task files, checks manifest correspondence,
re-evaluates canonical solutions, records SHA-256 checksums, fingerprints the
bundled Pfam HMM files, and evaluates deterministic synthetic stress controls.

To compare canonical fragments with current UniProt sequence records:

~~~bash
python scripts/audit_tasks.py --tasks tasks/v1.0 --verify-uniprot --out audit-uniprot.json
~~~

This option requires network access. It records the current retrieval time,
current sequence/entry version metadata, source-sequence SHA-256, and all
positions where the canonical fragment occurs. A missing fragment can mean
that the source sequence has changed since curation; it is reported as
sequence drift and is not silently rewritten.

## Synthetic controls versus biological negatives

The script creates four deterministic control classes while keeping the
original task prefix fixed:

- composition-preserving suffix shuffle;
- five-residue block shuffle;
- reversed suffix;
- random amino-acid completion with the same length.

Each candidate is evaluated by the task's actual checks. The report records
pass, fail, or checker error and a sequence checksum. These controls probe
sequence-order sensitivity and easy ways a task might be satisfied. They are
not biological negatives: they are not independently sourced proteins and
have no experimental annotation. A control passing a family HMM is not proof
of biological function; a control failing a motif or property check is not
proof of non-function.

A future biological hard-negative panel must be built separately from
independent UniProt reviewed entries, matched on relevant nuisance variables
(length, composition, taxonomy or domain architecture), and screened against
the target Pfam HMM and motif definition. Each negative needs accession,
database release, sequence version, retrieval date, sequence checksum,
exclusion rationale, and target/non-target evidence. Experimental labels must
be distinguished from computationally inferred annotations. Such a panel is
not created by this change.

## Interpretation

The report is an audit artifact, not a benchmark score. A clean integrity
result means the files and recorded checks are internally consistent under
the installed checker environment. It does not establish that task sources
were absent from model pretraining corpora, that all source annotations are
correct, or that generated sequences are functional.

Do not publish model rankings, claim contamination resistance, or call
synthetic controls biological hard negatives based on this audit alone.
