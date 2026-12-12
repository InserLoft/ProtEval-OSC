import copy
import json
from pathlib import Path

import pytest

from proteval.tasks import validate_task_dict


TASK = {
    "id": "osc-motif-001",
    "track": "osc",
    "family": "motif",
    "prefix": "ACDEFG",
    "target_length": [10, 20],
    "max_new_tokens": 14,
    "checks": [
        {"type": "valid_aa"},
        {"type": "motif", "pattern": "C.{2}C"},
        {"type": "length", "min": 10, "max": 20},
    ],
    "source": {"uniprot": "P00001"},
    "canonical_solution": "ACDEFGHIKL",
    "version": "1.0",
}


def test_existing_public_tasks_validate():
    task_dir = Path(__file__).parents[1] / "tasks" / "v1.0"
    files = sorted(task_dir.glob("osc-*.json"))
    assert len(files) == 48
    for path in files:
        validate_task_dict(json.loads(path.read_text()), str(path))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(target_length=[True, 20]), "target_length"),
        (lambda d: d.update(max_new_tokens=True), "max_new_tokens"),
        (lambda d: d["checks"][0].update(name=0), "check names"),
        (
            lambda d: (
                d["checks"][0].update(name="same"),
                d["checks"][1].update(name="same"),
            ),
            "check names",
        ),
    ],
)
def test_invalid_task_fields_are_rejected(mutate, message):
    task = copy.deepcopy(TASK)
    mutate(task)
    with pytest.raises(ValueError, match=message):
        validate_task_dict(task)


def test_generation_budget_must_cover_canonical_solution():
    task = copy.deepcopy(TASK)
    task["canonical_solution"] = "ACDEFGHIKLMN"
    task["max_new_tokens"] = 5
    with pytest.raises(ValueError, match="canonical_solution"):
        validate_task_dict(task)
