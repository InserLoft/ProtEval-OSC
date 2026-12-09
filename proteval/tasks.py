"""Task loading and schema validation for ProtEval.

One task per JSON file, stored under tasks/v1.0/ (OSC) or the private
directory (ProtEval). Schema follows design doc section 4, extended with
provenance metadata and the canonical (known-passing) solution.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
FAMILIES = ("motif", "family", "property")
TRACKS = ("osc", "proteval")
CHECK_TYPES = ("valid_aa", "motif", "length", "property", "family")

_ID_RE = re.compile(r"^(osc|proteval)-(motif|family|property)-(\d{3})$")


@dataclass
class Task:
    id: str
    track: str
    family: str
    prefix: str
    target_length: list
    max_new_tokens: int
    checks: list
    source: dict
    canonical_solution: str
    version: str = "1.0"

    @property
    def check_summary(self) -> str:
        return ",".join(c["type"] for c in self.checks)


def _fail(msg: str) -> ValueError:
    return ValueError(msg)


def validate_task_dict(d: dict, path: str = "<dict>") -> Task:
    """Validate a raw task dict against the schema. Raises ValueError."""
    for key in ("id", "track", "family", "prefix", "target_length",
                "max_new_tokens", "checks", "source", "canonical_solution"):
        if key not in d:
            raise _fail(f"{path}: missing required field '{key}'")

    m = _ID_RE.match(d["id"])
    if not m:
        raise _fail(f"{path}: id '{d['id']}' does not match "
                    f"<track>-<family>-NNN")
    if m.group(1) != d["track"]:
        raise _fail(f"{path}: id track '{m.group(1)}' != track '{d['track']}'")
    if m.group(2) != d["family"]:
        raise _fail(f"{path}: id family '{m.group(2)}' != family '{d['family']}'")
    if d["track"] not in TRACKS:
        raise _fail(f"{path}: unknown track '{d['track']}'")
    if d["family"] not in FAMILIES:
        raise _fail(f"{path}: unknown family '{d['family']}'")

    prefix = d["prefix"]
    if not isinstance(prefix, str) or not prefix:
        raise _fail(f"{path}: prefix must be a non-empty string")
    if set(prefix) - VALID_AA:
        raise _fail(f"{path}: prefix contains non-standard amino acids: "
                    f"{sorted(set(prefix) - VALID_AA)}")

    tl = d["target_length"]
    if (not isinstance(tl, list) or len(tl) != 2
            or not all(isinstance(x, int) for x in tl) or tl[0] > tl[1]):
        raise _fail(f"{path}: target_length must be [min, max] ints, min <= max")
    if tl[0] <= len(prefix):
        raise _fail(f"{path}: target_length min must exceed prefix length "
                    f"({len(prefix)})")

    if not isinstance(d["max_new_tokens"], int) or d["max_new_tokens"] <= 0:
        raise _fail(f"{path}: max_new_tokens must be a positive int")

    canon = d["canonical_solution"]
    if not isinstance(canon, str) or not canon.startswith(prefix):
        raise _fail(f"{path}: canonical_solution must start with the prefix")
    if set(canon) - VALID_AA:
        raise _fail(f"{path}: canonical_solution contains non-standard "
                    f"amino acids")
    if not (tl[0] <= len(canon) <= tl[1]):
        raise _fail(f"{path}: canonical_solution length {len(canon)} outside "
                    f"target_length {tl}")

    checks = d["checks"]
    if not isinstance(checks, list) or not checks:
        raise _fail(f"{path}: checks must be a non-empty list")
    types = [c.get("type") for c in checks]
    if "valid_aa" not in types:
        raise _fail(f"{path}: checks must include a valid_aa check")
    if "length" not in types:
        raise _fail(f"{path}: checks must include a length check")
    for c in checks:
        ctype = c.get("type")
        if ctype not in CHECK_TYPES:
            raise _fail(f"{path}: unknown check type '{ctype}'")
        if ctype == "motif" and "pattern" not in c:
            raise _fail(f"{path}: motif check needs 'pattern'")
        if ctype == "motif":
            try:
                re.compile(c["pattern"])
            except re.error as e:
                raise _fail(f"{path}: motif pattern invalid: {e}")
        if ctype == "length" and ("min" not in c or "max" not in c):
            raise _fail(f"{path}: length check needs 'min' and 'max'")
        if ctype == "property":
            if c.get("property") not in ("charge", "pi", "gravy"):
                raise _fail(f"{path}: property check needs property in "
                            f"charge/pi/gravy")
            if "min" not in c or "max" not in c:
                raise _fail(f"{path}: property check needs 'min' and 'max'")
        if ctype == "family":
            if "pfam" not in c or "evalue" not in c:
                raise _fail(f"{path}: family check needs 'pfam' and 'evalue'")
            if "pfam_version" not in c:
                raise _fail(f"{path}: family check needs 'pfam_version' "
                            f"(Pfam release must be pinned)")

    src = d["source"]
    if not isinstance(src, dict) or "uniprot" not in src:
        raise _fail(f"{path}: source must be a dict with 'uniprot' accession")

    return Task(
        id=d["id"],
        track=d["track"],
        family=d["family"],
        prefix=prefix,
        target_length=tl,
        max_new_tokens=d["max_new_tokens"],
        checks=checks,
        source=src,
        canonical_solution=canon,
        version=d.get("version", "1.0"),
    )


def load_task_file(path: str | Path) -> Task:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return validate_task_dict(d, str(path))


def load_task_dir(path: str | Path) -> list[Task]:
    """Load every *.json task file in a directory, sorted by id."""
    path = Path(path)
    files = sorted(p for p in path.glob("*.json")
                   if p.name != "manifest.json")
    if not files:
        raise FileNotFoundError(f"no task JSON files in {path}")
    tasks = [load_task_file(f) for f in files]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate task ids in {path}")
    return sorted(tasks, key=lambda t: t.id)


def load_tasks(path: str | Path) -> list[Task]:
    """Load tasks from a directory of JSON files or a single .json/.jsonl file."""
    path = Path(path)
    if path.is_dir():
        return load_task_dir(path)
    if path.suffix == ".jsonl":
        tasks = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    tasks.append(validate_task_dict(json.loads(line),
                                                    f"{path}:{i}"))
        return sorted(tasks, key=lambda t: t.id)
    return [load_task_file(path)]


def task_to_dict(task: Task) -> dict:
    return {
        "id": task.id,
        "track": task.track,
        "family": task.family,
        "prefix": task.prefix,
        "target_length": task.target_length,
        "max_new_tokens": task.max_new_tokens,
        "checks": task.checks,
        "source": task.source,
        "canonical_solution": task.canonical_solution,
        "version": task.version,
    }
