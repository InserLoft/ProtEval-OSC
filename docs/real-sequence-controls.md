# Reviewed-UniProt real-sequence criterion controls

## Purpose and terminology

This tooling retrieves independent UniProtKB/Swiss-Prot reviewed protein
sequences and selects real-sequence controls that do not satisfy a task's
target criterion. The precise label is **real-sequence criterion control**.
It is not a claim that a protein is biologically unrelated, lacks a function,
or is an experimentally validated negative.

The tool is additive and read-only with respect to `tasks/v1.0`. It does not
change any task, source accession, canonical sequence, threshold, or manifest.

## Selection rules

For each task, the script:

1. Resolves the task source's current NCBI taxonomy ID from its UniProt entry,
   then queries reviewed UniProtKB entries from that same species and within
   the task's target-length interval. The task's own source accession is
   excluded in the API query, and every source accession used by the frozen
   benchmark is excluded again locally.
2. Rejects sequences containing non-standard amino-acid symbols.
3. Requires the candidate to pass the task's validity and length checks.
4. Requires every task-specific target check to fail: target Pfam HMM check
   for family tasks, every motif check for motif tasks, or the target
   physicochemical interval for property tasks.
5. Ranks accepted records by normalized L1 distance between amino-acid
   frequency profiles and selects the closest candidates within the configured
   maximum distance.
6. Fetches each selected accession's full UniProt entry separately and
   verifies that its sequence checksum matches the search result. Records
   entry and sequence versions, sequence and annotation update dates,
   protein-existence evidence, organism, taxonomy ID and lineage, annotated
   domain features, family/domain/function comments, GO cross-references,
   annotation score, both retrieval timestamps and release headers, query,
   sequence checksum, the selected amino-acid sequence, length, composition
   distance, and per-check evidence.
   Candidates with a sequence mismatch are not accepted.

The default maximum composition distance is 0.25. This is a transparent
screening parameter, not a universal biological equivalence threshold.
Taxonomy is matched at the source species' NCBI taxon ID, and the lineage is
recorded. This does not match tissue, subcellular localization, or biological
role. A finite search page may not contain enough candidates, which is
reported rather than silently relaxing the species constraint.

For family tasks, a candidate is retained only when the target Pfam profile
does not pass the task's frozen E-value threshold under the configured
PyHMMER/HMMER checker. This is a target-profile non-hit, not proof that the
protein lacks the family or a related domain. The report should be interpreted
alongside the exact HMM file/version and checker runtime recorded by the
curation audit.

For motif tasks, absence of every literal task regex is only a motif-criterion
negative. It does not imply absence of the associated biological function.
For property tasks, being outside the task's numeric window is only a
property-criterion negative. Composition matching may be less stringent for
properties that are themselves derived from amino-acid composition; the
distance and threshold are always recorded.

## Run

Start with one task to inspect candidate quality and API behavior:

~~~bash
python scripts/build_real_sequence_controls.py \
  --task-id osc-family-001 --count 5 \
  --out audit/real-controls-family-001.json
~~~

Run all tasks only after reviewing the pilot:

~~~bash
python scripts/build_real_sequence_controls.py \
  --count 5 --out audit/real-sequence-controls.json
~~~

The script requires network access to UniProt and the repository's normal
checker dependencies. Family tasks require the matching Pfam HMM and a working
PyHMMER or HMMER backend. Exit code 2 indicates one or more tasks did not
yield the requested number of controls; it is not a model score.

## Interpretation and release gate

These controls are real protein sequences with documented database
provenance, selected for failure of the benchmark's task-specific criterion.
They are useful for testing whether the scoring harness distinguishes
criterion-satisfying completions from nearby real-sequence examples. They do
not establish biological non-function, experimental negative status,
contamination resistance, or absence of homology.

Before using the panel in public model comparisons, manually review taxonomy,
protein annotations, domain architecture, possible remote homology, and
candidate/source independence. Preserve the exact report and the relevant
Pfam profile checksums. Do not merge these records into the frozen v1.0 task
set or relabel them as experimental negatives.
