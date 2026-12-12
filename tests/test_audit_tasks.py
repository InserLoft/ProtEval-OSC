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
