from scripts.audit_tasks import find_occurrences, make_synthetic_controls


def test_find_occurrences_returns_overlapping_positions():
    assert find_occurrences("AAAAA", "AAA") == [0, 1, 2]


def test_find_occurrences_handles_empty_and_missing_fragments():
    assert find_occurrences("ACDE", "") == []
    assert find_occurrences("ACDE", "XYZ") == []


def test_synthetic_controls_are_deterministic_and_preserve_prefix():
    prefix = "ACDEFG"
    canonical = prefix + "HIKLMNPQRSTVWY"
    first = make_synthetic_controls(prefix, canonical, 17)
    second = make_synthetic_controls(prefix, canonical, 17)
    assert first == second
    assert set(first) == {
        "composition_shuffle", "block_shuffle_5aa",
        "reverse_suffix", "random_tail",
    }
    for sequence in first.values():
        assert sequence.startswith(prefix)
        assert len(sequence) == len(canonical)


def test_composition_shuffle_preserves_suffix_composition():
    prefix = "ACDEFG"
    canonical = prefix + "HHIIKKLLMMNN"
    controls = make_synthetic_controls(prefix, canonical, 3)
    assert sorted(controls["composition_shuffle"][len(prefix):]) == sorted(
        canonical[len(prefix):]
    )


def test_random_tail_uses_only_standard_amino_acids():
    prefix = "ACDEFG"
    canonical = prefix + "HIKLMNPQRSTVWY"
    controls = make_synthetic_controls(prefix, canonical, 9)
    assert set(controls["random_tail"]) <= set("ACDEFGHIKLMNPQRSTVWY")


import json

from scripts.audit_tasks import audit_task_set


def test_audit_task_set_checks_manifest_and_canonical(tmp_path):
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    task = {
        "id": "osc-motif-001",
        "track": "osc",
        "family": "motif",
        "prefix": "ACDEFGHIKL",
        "target_length": [20, 30],
        "max_new_tokens": 20,
        "checks": [
            {"type": "valid_aa"},
            {"type": "motif", "pattern": "MNPQ", "name": "target"},
            {"type": "length", "min": 20, "max": 30},
        ],
        "source": {"uniprot": "P12345", "note": "test fixture"},
        "canonical_solution": "ACDEFGHIKLMNPQRSTVWY",
        "version": "1.0",
    }
    (task_dir / "osc-motif-001.json").write_text(
        json.dumps(task), encoding="utf-8"
    )
    (task_dir / "manifest.json").write_text(
        json.dumps([{
            "id": "osc-motif-001",
            "accession": "P12345",
            "audit": {"canonical_pass": True},
        }]),
        encoding="utf-8",
    )

    report = audit_task_set(task_dir, tmp_path, negative_samples=1, seed=11)

    assert report["integrity"]["task_count"] == 1
    assert report["integrity"]["task_ids_missing_from_manifest"] == []
    assert report["integrity"]["orphan_manifest_ids"] == []
    assert report["integrity"]["manifest_accession_mismatches"] == []
    assert report["integrity"]["manifest_audit_missing"] == []
    assert report["integrity"]["duplicate_source_accessions"] == {}
    assert report["integrity"]["canonical_status_counts"] == {"pass": 1}
    assert report["tasks"][0]["canonical_check"]["status"] == "pass"
    assert report["interpretation"]["synthetic_controls_are_biological_negatives"] is False
