from types import SimpleNamespace

from scripts.build_real_sequence_controls import (
    classify_candidate,
    composition,
    composition_distance,
    uniprot_query,
)


def test_composition_is_normalized():
    profile = composition("AAAC")
    assert profile["A"] == 0.75
    assert profile["C"] == 0.25
    assert sum(profile.values()) == 1.0


def test_composition_distance_is_symmetric_and_bounded():
    left, right = "AAAAAC", "CCCCAA"
    assert composition_distance(left, right) == composition_distance(right, left)
    assert 0.0 <= composition_distance(left, right) <= 1.0
    assert composition_distance(left, left) == 0.0


def test_motif_control_requires_target_absent_and_guards_pass(tmp_path):
    task = SimpleNamespace(
        checks=[
            {"type": "valid_aa"},
            {"type": "motif", "pattern": "C.{2}C", "name": "target"},
            {"type": "length", "min": 8, "max": 12},
        ]
    )
    accepted = classify_candidate("AAAAAAAAAA", task, str(tmp_path))
    rejected = classify_candidate("AACAACAAAA", task, str(tmp_path))
    assert accepted["accepted"] is True
    assert accepted["status"] == "criterion_negative"
    assert rejected["accepted"] is False


def test_property_control_requires_property_outside_target_window(tmp_path):
    task = SimpleNamespace(
        checks=[
            {"type": "valid_aa"},
            {"type": "property", "property": "charge", "min": 2.0,
             "max": 5.0, "name": "target"},
            {"type": "length", "min": 8, "max": 20},
        ]
    )
    result = classify_candidate("AAAAAAAAAA", task, str(tmp_path))
    assert result["accepted"] is True



def test_uniprot_query_matches_source_species_and_length():
    task = SimpleNamespace(
        target_length=[183, 233],
        source={"uniprot": "Q9SEU6"},
    )
    query = uniprot_query(task, 3702)
    assert "reviewed:true" in query
    assert "organism_id:3702" in query
    assert "length:[183 TO 233]" in query
    assert "NOT accession:Q9SEU6" in query
