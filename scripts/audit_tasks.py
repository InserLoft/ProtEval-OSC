"""Read-only audit for a frozen ProtEval task set."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proteval import checks  # noqa: E402
from proteval.tasks import load_task_dir  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{}.json"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def find_occurrences(sequence: str, fragment: str) -> list[int]:
    if not fragment:
        return []
    positions: list[int] = []
    start = 0
    while True:
        index = sequence.find(fragment, start)
        if index < 0:
            return positions
        positions.append(index)
        start = index + 1


def make_synthetic_controls(prefix: str, canonical: str, seed: int) -> dict[str, str]:
    """Deterministic sequence stress controls; these are not biological negatives."""
    suffix = canonical[len(prefix):]
    rng = random.Random(seed)
    shuffled = list(suffix)
    rng.shuffle(shuffled)
    blocks = [suffix[i:i + 5] for i in range(0, len(suffix), 5)]
    rng.shuffle(blocks)
    random_tail = "".join(rng.choice(AA) for _ in suffix)
    return {
        "composition_shuffle": prefix + "".join(shuffled),
        "block_shuffle_5aa": prefix + "".join(blocks),
        "reverse_suffix": prefix + suffix[::-1],
        "random_tail": prefix + random_tail,
    }


def evaluate_sequence(sequence: str, task_checks: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        results = checks.run_checks(sequence, task_checks)
    except checks.CheckError as error:
        return {"status": "error", "error": str(error), "checks": {}}
    return {
        "status": "pass" if checks.all_passed(results) else "fail",
        "checks": {
            name: {"passed": bool(result["passed"]), "type": result["type"],
                   "detail": result["detail"]}
            for name, result in results.items()
        },
    }


def fetch_uniprot(accession: str) -> dict[str, Any]:
    request = urllib.request.Request(
        UNIPROT_ENTRY.format(accession),
        headers={"User-Agent": "ProtEval-OSC-audit/1.1 (Inserloft Research)"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def audit_uniprot_source(task: Any) -> dict[str, Any]:
    accession = task.source["uniprot"]
    try:
        entry = fetch_uniprot(accession)
    except Exception as error:
        return {"status": "unavailable", "accession": accession,
                "error": f"{type(error).__name__}: {error}"}
    sequence = entry.get("sequence", {}).get("value", "")
    positions = find_occurrences(sequence, task.canonical_solution)
    seq_meta = entry.get("sequence", {})
    audit_meta = entry.get("entryAudit", {})
    return {
        "status": "match" if positions else "sequence_drift_or_fragment_missing",
        "accession": accession,
        "source_sequence_length": len(sequence),
        "source_sequence_sha256": sha256_text(sequence) if sequence else None,
        "canonical_sha256": sha256_text(task.canonical_solution),
        "prefix_sha256": sha256_text(task.prefix),
        "canonical_start_positions_0_based": positions,
        "canonical_end_positions_0_based_exclusive": [
            position + len(task.canonical_solution) for position in positions
        ],
        "sequence_version": seq_meta.get("version"),
        "sequence_modified": seq_meta.get("modified"),
        "entry_version": entry.get("entryVersion"),
        "first_public_date": audit_meta.get("firstPublicDate"),
        "last_sequence_update_date": audit_meta.get("lastSequenceUpdateDate"),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def audit_hmm(task: Any, repo_root: Path) -> dict[str, Any] | None:
    family_checks = [item for item in task.checks if item["type"] == "family"]
    if not family_checks:
        return None
    records = []
    for item in family_checks:
        path = repo_root / "pfam" / f'{item["pfam"]}.hmm'
        if not path.is_file():
            records.append({"pfam": item["pfam"], "status": "missing",
                            "path": str(path.relative_to(repo_root))})
            continue
        raw = path.read_bytes()
        text = raw.decode("ascii", errors="replace")
        header = {}
        for line in text.splitlines():
            if line.startswith(("NAME", "ACC", "DESC", "DATE", "COM")):
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    header[parts[0]] = parts[1]
            if line == "//":
                break
        records.append({
            "pfam": item["pfam"], "task_pfam_version": item.get("pfam_version"),
            "file": str(path.relative_to(repo_root)),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "header": header, "status": "present",
        })
    return {"records": records}




def runtime_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "random_generator": "random.Random (MT19937)",
    }
    try:
        import Bio
        metadata["biopython"] = getattr(Bio, "__version__", "unknown")
    except ImportError:
        metadata["biopython"] = None
    try:
        import pyhmmer
        metadata["family_backend"] = "pyhmmer"
        metadata["pyhmmer"] = getattr(pyhmmer, "__version__", "unknown")
    except ImportError:
        executable = shutil.which("hmmscan")
        metadata["family_backend"] = "hmmscan" if executable else None
        metadata["hmmscan_path"] = executable
        if executable:
            try:
                result = subprocess.run(
                    [executable, "-h"], capture_output=True, text=True,
                    timeout=10, check=False,
                )
                first_line = next(
                    (line.strip() for line in result.stdout.splitlines()
                     if "HMMER" in line),
                    None,
                )
                metadata["hmmscan_version"] = first_line
            except (OSError, subprocess.SubprocessError):
                metadata["hmmscan_version"] = None
    return metadata


def audit_task_set(task_dir: Path, repo_root: Path, negative_samples: int = 5,
                   seed: int = 0, verify_uniprot: bool = False) -> dict[str, Any]:
    tasks = load_task_dir(task_dir)
    manifest = json.loads((task_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_by_id: dict[str, dict[str, Any]] = {}
    manifest_duplicates: list[str] = []
    for item in manifest:
        task_id = item.get("id")
        if task_id in manifest_by_id:
            manifest_duplicates.append(task_id)
        manifest_by_id[task_id] = item

    task_ids = {task.id for task in tasks}
    manifest_ids = set(manifest_by_id)
    accession_to_ids: dict[str, list[str]] = {}
    task_reports = []

    for task in tasks:
        accession = task.source["uniprot"]
        accession_to_ids.setdefault(accession, []).append(task.id)
        raw_task = (task_dir / f"{task.id}.json").read_bytes()
        canonical = evaluate_sequence(task.canonical_solution, task.checks)
        controls: dict[str, list[dict[str, Any]]] = {}
        task_seed = seed + sum(
            (index + 1) * ord(char) for index, char in enumerate(task.id)
        )
        for category in ("composition_shuffle", "block_shuffle_5aa",
                         "reverse_suffix", "random_tail"):
            controls[category] = []
            for sample_index in range(negative_samples):
                control_seed = task_seed + sample_index
                candidate = make_synthetic_controls(
                    task.prefix, task.canonical_solution, control_seed
                )[category]
                controls[category].append({
                    "sample": sample_index,
                    "sequence_sha256": sha256_text(candidate),
                    **evaluate_sequence(candidate, task.checks),
                })

        manifest_item = manifest_by_id.get(task.id)
        report = {
            "id": task.id, "family": task.family, "source_accession": accession,
            "task_json_sha256": hashlib.sha256(raw_task).hexdigest(),
            "prefix_sha256": sha256_text(task.prefix),
            "canonical_sha256": sha256_text(task.canonical_solution),
            "canonical_length": len(task.canonical_solution),
            "prefix_length": len(task.prefix),
            "canonical_check": canonical,
            "manifest": {
                "present": manifest_item is not None,
                "accession_matches": manifest_item is not None
                    and manifest_item.get("accession") == accession,
                "audit_record_present": manifest_item is not None
                    and isinstance(manifest_item.get("audit"), dict),
            },
            "synthetic_controls": controls,
            "hmm_provenance": audit_hmm(task, repo_root),
        }
        if verify_uniprot:
            report["uniprot_live_check"] = audit_uniprot_source(task)
        task_reports.append(report)

    duplicate_accessions = {
        accession: ids for accession, ids in accession_to_ids.items()
        if len(ids) > 1
    }
    canonical_statuses = Counter(
        report["canonical_check"]["status"] for report in task_reports
    )
    control_summary = {}
    for category in ("composition_shuffle", "block_shuffle_5aa",
                     "reverse_suffix", "random_tail"):
        values = [sample for report in task_reports
                  for sample in report["synthetic_controls"][category]]
        control_summary[category] = dict(Counter(
            sample["status"] for sample in values
        ))

    return {
        "schema_version": "1.0", "benchmark": "ProtEval OSC",
        "task_set": str(task_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": runtime_metadata(),
        "settings": {"seed": seed, "synthetic_negative_samples_per_category_per_task":
                     negative_samples, "verify_uniprot": verify_uniprot},
        "integrity": {
            "task_count": len(tasks), "manifest_count": len(manifest),
            "task_ids_missing_from_manifest": sorted(task_ids - manifest_ids),
            "orphan_manifest_ids": sorted(manifest_ids - task_ids),
            "duplicate_manifest_ids": sorted(set(manifest_duplicates)),
            "manifest_accession_mismatches": sorted(
                report["id"] for report in task_reports
                if not report["manifest"]["accession_matches"]
            ),
            "manifest_audit_missing": sorted(
                report["id"] for report in task_reports
                if not report["manifest"]["audit_record_present"]
            ),
            "duplicate_source_accessions": duplicate_accessions,
            "canonical_status_counts": dict(canonical_statuses),
            "historical_query_provenance": "not recorded in the v1.0 task files",
        },
        "synthetic_control_summary": control_summary,
        "interpretation": {
            "synthetic_controls_are_biological_negatives": False,
            "synthetic_controls_note": (
                "These are sequence-level stress controls. A pass does not "
                "establish biological plausibility; a fail does not establish "
                "biological non-function. They are not substitutes for "
                "independently sourced, experimentally annotated negatives."
            ),
        },
        "tasks": task_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a frozen ProtEval task set")
    parser.add_argument("--tasks", default="tasks/v1.0")
    parser.add_argument("--out", default="audit-report.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--negative-samples", type=int, default=5)
    parser.add_argument("--verify-uniprot", action="store_true",
                        help="query current UniProt records; requires network access")
    args = parser.parse_args()
    if args.negative_samples < 0:
        parser.error("--negative-samples must be >= 0")
    report = audit_task_set(Path(args.tasks), ROOT, args.negative_samples,
                             args.seed, args.verify_uniprot)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    integrity = report["integrity"]
    print(f"Tasks: {integrity['task_count']}")
    print(f"Canonical checks: {integrity['canonical_status_counts']}")
    print(f"Missing manifest entries: {len(integrity['task_ids_missing_from_manifest'])}")
    print(f"Duplicate source accessions: {len(integrity['duplicate_source_accessions'])}")
    print(f"Report: {output}")
    clean = (
        integrity["task_count"] == integrity["manifest_count"]
        and not integrity["task_ids_missing_from_manifest"]
        and not integrity["orphan_manifest_ids"]
        and not integrity["duplicate_manifest_ids"]
        and not integrity["manifest_accession_mismatches"]
        and not integrity["manifest_audit_missing"]
        and not integrity["duplicate_source_accessions"]
        and integrity["canonical_status_counts"].get("fail", 0) == 0
        and integrity["canonical_status_counts"].get("error", 0) == 0
    )
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
