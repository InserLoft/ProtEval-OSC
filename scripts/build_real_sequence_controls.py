"""Build provenance-rich real-sequence criterion controls from reviewed UniProt entries.

These records are benchmark-check controls, not experimentally validated
biological negatives. The script never modifies tasks/v1.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from proteval import checks  # noqa: E402
from proteval.tasks import load_task_dir  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{}"
USER_AGENT = "ProtEval-OSC-real-sequence-controls/1.0 (Inserloft Research)"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def composition(sequence: str) -> dict[str, float]:
    if not sequence:
        raise ValueError("sequence must not be empty")
    return {aa: sequence.count(aa) / len(sequence) for aa in AA}


def composition_distance(left: str, right: str) -> float:
    """Normalized L1 distance between amino-acid frequency profiles [0, 1]."""
    a, b = composition(left), composition(right)
    return sum(abs(a[aa] - b[aa]) for aa in AA) / 2.0


def task_target_checks(task: Any) -> list[dict[str, Any]]:
    return [item for item in task.checks
            if item["type"] in ("family", "motif", "property")]


def classify_candidate(sequence: str, task: Any, hmm_dir: str) -> dict[str, Any]:
    """Accept only candidates passing validity/length and missing every target criterion."""
    try:
        result = checks.run_checks(sequence, task.checks, hmm_dir=hmm_dir)
    except checks.CheckError as error:
        return {"accepted": False, "status": "checker_error",
                "error": f"{type(error).__name__}: {error}"}

    target = task_target_checks(task)
    target_names = {
        item.get("name", f'{item["type"]}-{index}'): item
        for index, item in enumerate(task.checks)
        if item["type"] in ("family", "motif", "property")
    }
    target_results = {
        name: {"type": value["type"], "passed": bool(value["passed"]),
               "detail": value["detail"]}
        for name, value in result.items() if name in target_names
    }
    guard_results = {
        name: {"type": value["type"], "passed": bool(value["passed"]),
               "detail": value["detail"]}
        for name, value in result.items() if name not in target_names
    }
    accepted = (
        bool(target)
        and all(not value["passed"] for value in target_results.values())
        and all(value["passed"] for value in guard_results.values())
    )
    return {
        "accepted": accepted,
        "status": "criterion_negative" if accepted else "criterion_not_met",
        "target_checks": target_results,
        "guard_checks": guard_results,
    }


def fetch_source_taxonomy(accession: str) -> dict[str, Any]:
    """Resolve the frozen task source to its current NCBI taxonomy identifier."""
    request = urllib.request.Request(
        ENTRY_URL.format(urllib.parse.quote(accession, safe="")),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        item = json.loads(response.read().decode("utf-8"))
        headers = {key.lower(): value for key, value in response.headers.items()}
    organism = item.get("organism", {})
    taxon_id = organism.get("taxonId")
    if not taxon_id:
        raise ValueError(f"UniProt source {accession} has no NCBI taxonomy ID")
    return {
        "source_accession": accession,
        "source_organism": organism.get("scientificName"),
        "source_taxon_id": taxon_id,
        "source_taxonomy_lineage": organism.get("lineage", []),
        "source_entry_uniprot_release": headers.get("x-uniprot-release", ""),
        "source_entry_uniprot_release_date": headers.get("x-uniprot-release-date", ""),
    }


def uniprot_query(task: Any, source_taxon_id: int) -> str:
    lo, hi = task.target_length
    excluded = task.source["uniprot"]
    return (
        f"reviewed:true AND organism_id:{source_taxon_id} "
        f"AND length:[{lo} TO {hi}] AND NOT accession:{excluded}"
    )


def fetch_reviewed_candidates(task: Any, source_taxon_id: int,
                              size: int = 500) -> tuple[list[dict[str, Any]], dict[str, str]]:
    query = uniprot_query(task, source_taxon_id)
    params = urllib.parse.urlencode({
        "query": query,
        "format": "json",
        "size": min(max(size, 1), 500),
        "fields": "accession,sequence,protein_name,organism_name,organism_id,annotation_score,protein_existence,ft_domain,go,lineage",
    })
    request = urllib.request.Request(
        f"{SEARCH_URL}?{params}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
        headers = {key.lower(): value for key, value in response.headers.items()}
    records = []
    for item in payload.get("results", []):
        sequence = item.get("sequence", {}).get("value", "")
        if not sequence or set(sequence) - set(AA):
            continue
        records.append({
            "accession": item.get("primaryAccession"),
            "sequence": sequence,
            "sequence_version": item.get("sequence", {}).get("version"),
            "sequence_modified": item.get("sequence", {}).get("modified"),
            "entry_version": item.get("entryAudit", {}).get("entryVersion"),
            "entry_last_annotation_update": item.get("entryAudit", {}).get("lastAnnotationUpdateDate"),
            "protein_existence": item.get("proteinExistence"),
            "domain_features": [
                {
                    "type": feature.get("type"),
                    "description": feature.get("description"),
                    "begin": feature.get("begin"),
                    "end": feature.get("end"),
                }
                for feature in item.get("features", [])
                if feature.get("type") == "Domain"
            ],
            "go_annotations": [
                {
                    "id": ref.get("id"),
                    "properties": ref.get("properties", []),
                }
                for ref in item.get("uniProtKBCrossReferences", [])
                if ref.get("database") == "GO"
            ],
            "protein_name": (
                item.get("proteinDescription", {})
                .get("recommendedName", {}).get("fullName", {}).get("value")
            ),
            "organism": item.get("organism", {}).get("scientificName"),
            "organism_id": item.get("organism", {}).get("taxonId"),
            "taxonomy_lineage": item.get("organism", {}).get("lineage", []),
            "annotation_score": item.get("annotationScore"),
        })
    release = {
        "uniprot_release": headers.get("x-uniprot-release", ""),
        "uniprot_release_date": headers.get("x-uniprot-release-date", ""),
    }
    return records, {"query": query, **release}


def fetch_entry_provenance(accession: str) -> dict[str, Any]:
    """Fetch the full UniProt entry for versioned audit metadata."""
    request = urllib.request.Request(
        ENTRY_URL.format(urllib.parse.quote(accession, safe="")),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        item = json.loads(response.read().decode("utf-8"))
        headers = {key.lower(): value for key, value in response.headers.items()}
    audit = item.get("entryAudit", {})
    sequence = item.get("sequence", {}).get("value", "")
    return {
        "entry_version": audit.get("entryVersion"),
        "entry_created": audit.get("entryCreated"),
        "entry_last_annotation_update": audit.get("lastAnnotationUpdateDate"),
        "sequence_version": item.get("sequence", {}).get("version", audit.get("sequenceVersion")),
        "sequence_modified": item.get("sequence", {}).get("modified", audit.get("lastSequenceUpdateDate")),
        "detail_sequence_sha256": sha256_text(sequence) if sequence else None,
        "detail_sequence_matches_search": bool(sequence),
        "protein_existence": item.get("proteinExistence"),
        "domain_features": [
            {
                "type": feature.get("type"),
                "description": feature.get("description"),
                "begin": feature.get("begin"),
                "end": feature.get("end"),
            }
            for feature in item.get("features", [])
            if feature.get("type") == "Domain"
        ],
        "family_and_domain_comments": [
            {
                "comment_type": comment.get("commentType"),
                "texts": [
                    entry.get("value")
                    for entry in comment.get("texts", [])
                    if entry.get("value")
                ],
            }
            for comment in item.get("comments", [])
            if comment.get("commentType") in ("DOMAIN", "SIMILARITY", "FUNCTION")
        ],
        "go_annotations": [
            {
                "id": ref.get("id"),
                "properties": ref.get("properties", []),
            }
            for ref in item.get("uniProtKBCrossReferences", [])
            if ref.get("database") == "GO"
        ],
        "taxonomy_lineage": item.get("organism", {}).get("lineage", []),
        "entry_retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "entry_uniprot_release": headers.get("x-uniprot-release", ""),
        "entry_uniprot_release_date": headers.get("x-uniprot-release-date", ""),
    }


def build_task_controls(task: Any, count: int, size: int,
                        max_composition_distance: float,
                        hmm_dir: str,
                        excluded_accessions: set[str]) -> dict[str, Any]:
    source_taxonomy = fetch_source_taxonomy(task.source["uniprot"])
    retrieved, query_meta = fetch_reviewed_candidates(
        task, source_taxonomy["source_taxon_id"], size
    )
    candidates = []
    seen = set()
    for record in retrieved:
        accession = record.get("accession")
        sequence = record["sequence"]
        if not accession or accession in excluded_accessions or accession in seen:
            continue
        seen.add(accession)
        if not task.target_length[0] <= len(sequence) <= task.target_length[1]:
            continue
        distance = composition_distance(task.canonical_solution, sequence)
        if distance > max_composition_distance:
            continue
        evaluation = classify_candidate(sequence, task, hmm_dir)
        if evaluation["accepted"]:
            candidates.append({
                **{key: value for key, value in record.items() if key != "sequence"},
                "sequence_length": len(sequence),
                "sequence_sha256": sha256_text(sequence),
                "sequence": sequence,
                "composition_l1_distance": round(distance, 6),
                "evaluation": evaluation,
            })

    candidates.sort(key=lambda item: (
        item["composition_l1_distance"], item["accession"]
    ))
    selected = []
    provenance_errors = []
    for candidate in candidates:
        if len(selected) >= count:
            break
        try:
            details = fetch_entry_provenance(candidate["accession"])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as error:
            provenance_errors.append({
                "accession": candidate["accession"],
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        if details["detail_sequence_sha256"] != candidate["sequence_sha256"]:
            provenance_errors.append({
                "accession": candidate["accession"],
                "error": "sequence changed between search and full-entry retrieval",
            })
            continue
        selected.append({**candidate, **details})

    status = (
        "complete" if len(selected) >= count
        else "provenance_incomplete" if provenance_errors
        else "insufficient_candidates"
    )
    return {
        "task_id": task.id,
        "status": status,
        "requested_controls": count,
        "retrieved_reviewed_records": len(retrieved),
        "criterion_negative_controls_found": len(candidates),
        "provenance_detail_errors": provenance_errors,
        "selected_controls": selected,
        "retrieval": {
            **query_meta,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_accessions_excluded": sorted(excluded_accessions),
            "source_taxonomy": source_taxonomy,
            "database_scope": "UniProtKB/Swiss-Prot reviewed entries",
            "result_cap": min(max(size, 1), 500),
        },
        "matching": {
            "length": "within the task target_length interval",
            "composition_metric": "normalized amino-acid-frequency L1 distance",
            "maximum_composition_distance": max_composition_distance,
            "taxonomy": "same NCBI species taxon ID as the task source; lineage recorded",
        },
        "interpretation": (
            "Real-sequence controls that fail all task-specific target checks "
            "while passing validity and length guards. They are not proven "
            "biological non-targets or experimentally validated negatives."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build reviewed-UniProt criterion controls")
    parser.add_argument("--tasks", default="tasks/v1.0")
    parser.add_argument("--task-id", action="append", dest="task_ids")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--query-size", type=int, default=500)
    parser.add_argument("--max-composition-distance", type=float, default=0.25)
    parser.add_argument("--out", default="real-sequence-controls.json")
    args = parser.parse_args()
    if args.count < 1 or args.query_size < 1:
        parser.error("--count and --query-size must be positive")
    if not 0 <= args.max_composition_distance <= 1:
        parser.error("--max-composition-distance must be between 0 and 1")

    tasks = load_task_dir(Path(args.tasks))
    if args.task_ids:
        wanted = set(args.task_ids)
        tasks = [task for task in tasks if task.id in wanted]
        missing = wanted - {task.id for task in tasks}
        if missing:
            parser.error(f"unknown task IDs: {sorted(missing)}")

    excluded_accessions = {
        task.source["uniprot"] for task in load_task_dir(Path(args.tasks))
    }
    reports = []
    for task in tasks:
        try:
            reports.append(build_task_controls(
                task, args.count, args.query_size,
                args.max_composition_distance, str(ROOT / "pfam"),
                excluded_accessions
            ))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
            reports.append({
                "task_id": task.id,
                "status": "retrieval_error",
                "error": f"{type(error).__name__}: {error}",
                "requested_controls": args.count,
            })
    report = {
        "schema_version": "1.0",
        "benchmark": "ProtEval OSC",
        "control_type": "reviewed_uniprot_real_sequence_criterion_controls",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "requested_per_task": args.count,
            "query_size": min(args.query_size, 500),
            "max_composition_distance": args.max_composition_distance,
        },
        "summary": dict(Counter(item["status"] for item in reports)),
        "biological_negative_labels": False,
        "tasks": reports,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(f"Tasks processed: {len(reports)}")
    print(f"Task status: {report['summary']}")
    print(f"Report: {output}")
    return 0 if reports and all(item["status"] == "complete" for item in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
