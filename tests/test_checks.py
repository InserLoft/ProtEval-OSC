from proteval.checks import all_passed, run_checks


def test_invalid_residue_fails_without_running_other_checks():
    result = run_checks(
        "ACD?EFG",
        [{"type": "valid_aa"}, {"type": "property", "property": "pi",
                                "min": 0, "max": 14}],
    )
    assert not all_passed(result)
    assert result["valid_aa-0"]["passed"] is False
    assert result["property-1"]["passed"] is False
    assert "not evaluated" in result["property-1"]["detail"]


def test_missing_biopython_is_an_evaluation_error(monkeypatch):
    import builtins
    import pytest

    from proteval.checks import CheckError, charge_at_ph

    original_import = builtins.__import__

    def without_biopython(name, *args, **kwargs):
        if name.startswith("Bio."):
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_biopython)
    with pytest.raises(CheckError, match="Biopython is required"):
        charge_at_ph("ACDEFG")
