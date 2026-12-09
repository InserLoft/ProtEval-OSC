"""Checkers for ProtEval tasks.

Every check is pass/fail on the FULL sequence (prefix + completion).
A check that cannot run (missing tool or data) raises instead of passing:
a benchmark must never silently pass a check it did not evaluate.

Check types (see tasks.py schema):
  valid_aa  — only the 20 standard amino acids
  motif     — regex present in the sequence
  length    — full length inside [min, max]
  property  — charge (pH 7), isoelectric point, or GRAVY inside [min, max],
              computed with Biopython ProtParam (manual fallback with the
              same constants when Biopython is absent)
  family    — hmmscan against Pfam-A, target family hit with E-value below
              the threshold. Backends: pyhmmer (preferred), hmmscan binary.
              Raises FamilyCheckUnavailable if neither is available.
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# pKa values used by Biopython ProtParam (Bio.SeqUtils.IsoelectricPoint,
# biopython 1.88), for the manual charge fallback. Bio additionally refines
# the termini by first/last residue; the fallback uses the defaults.
_PKA = {
    "Nterm": 7.5, "Cterm": 3.55,
    "D": 4.05, "E": 4.45, "H": 5.98, "C": 9.0, "Y": 10.0, "K": 10.0,
    "R": 12.0,
}
_POSITIVE = ("Nterm", "K", "R", "H")
_NEGATIVE = ("Cterm", "D", "E", "C", "Y")

# Kyte-Doolittle hydropathy scale (Biopython ProtParam gravy).
_KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2,
}


class CheckError(Exception):
    """A check could not be evaluated (missing tool/data)."""


class FamilyCheckUnavailable(CheckError):
    """No HMMER backend (pyhmmer or hmmscan binary) and/or no HMM file."""


def check_valid_aa(seq: str) -> tuple[bool, str]:
    bad = sorted(set(seq) - VALID_AA)
    if bad:
        return False, f"invalid characters: {bad}"
    if not seq:
        return False, "empty sequence"
    return True, f"{len(seq)} aa, all standard"


def check_motif(seq: str, pattern: str) -> tuple[bool, str]:
    m = re.search(pattern, seq)
    if m:
        return True, f"motif '{pattern}' at {m.start()}-{m.end()}"
    return False, f"motif '{pattern}' absent"


def check_length(seq: str, lo: int, hi: int) -> tuple[bool, str]:
    if lo <= len(seq) <= hi:
        return True, f"length {len(seq)} in [{lo}, {hi}]"
    return False, f"length {len(seq)} outside [{lo}, {hi}]"


def charge_at_ph(seq: str, ph: float = 7.0) -> float:
    """Net charge at a given pH (Henderson-Hasselbalch).

    Tries Biopython ProtParam first; falls back to the same pKa constants
    implemented directly, so results do not depend on Biopython being
    installed.
    """
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
        return float(ProteinAnalysis(seq).charge_at_pH(ph))
    except ImportError:
        pass
    counts = {aa: seq.count(aa) for aa in "DERHCKY"}
    charge = 0.0
    for group in _POSITIVE:
        n = 1 if group == "Nterm" else counts[group]
        charge += n / (1.0 + 10.0 ** (ph - _PKA[group]))
    for group in _NEGATIVE:
        n = 1 if group == "Cterm" else counts[group]
        charge -= n / (1.0 + 10.0 ** (_PKA[group] - ph))
    return charge


def isoelectric_point(seq: str) -> float:
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
        return float(ProteinAnalysis(seq).isoelectric_point())
    except ImportError:
        # Bisection on the manual charge function (same approach as Bio).
        lo, hi = 0.0, 14.0
        for _ in range(100):
            mid = (lo + hi) / 2.0
            if charge_at_ph(seq, mid) > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0


def gravy(seq: str) -> float:
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
        return float(ProteinAnalysis(seq).gravy())
    except ImportError:
        return sum(_KD[aa] for aa in seq) / len(seq)


def check_property(seq: str, prop: str, lo: float, hi: float,
                   ph: float = 7.0) -> tuple[bool, str]:
    if prop == "charge":
        value = charge_at_ph(seq, ph)
        label = f"net charge at pH {ph}"
    elif prop == "pi":
        value = isoelectric_point(seq)
        label = "isoelectric point"
    elif prop == "gravy":
        value = gravy(seq)
        label = "GRAVY"
    else:
        raise CheckError(f"unknown property '{prop}'")
    if lo <= value <= hi:
        return True, f"{label} {value:.2f} in [{lo}, {hi}]"
    return False, f"{label} {value:.2f} outside [{lo}, {hi}]"


def _find_hmm(pfam: str, hmm_path: str | None,
              hmm_dir: str | None) -> Path:
    if hmm_path:
        p = Path(hmm_path)
        if p.is_file():
            return p
        raise FamilyCheckUnavailable(f"HMM file not found: {hmm_path}")
    dirs = [hmm_dir, os.environ.get("PFAM_HMM_DIR"), "pfam"]
    for d in dirs:
        if d:
            p = Path(d) / f"{pfam}.hmm"
            if p.is_file():
                return p
    raise FamilyCheckUnavailable(
        f"no HMM file for {pfam}: set hmm_path in the task check or "
        f"PFAM_HMM_DIR to a directory with {pfam}.hmm")


def _family_pyhmmer(seq: str, hmm_path: Path) -> tuple[float, str]:
    try:
        import pyhmmer
        from pyhmmer.easel import Alphabet, TextSequence
        from pyhmmer.plan7 import HMMFile
        from pyhmmer.hmmer import hmmscan
    except ImportError as e:
        raise FamilyCheckUnavailable(f"pyhmmer not installed: {e}")
    alphabet = Alphabet.amino()
    with HMMFile(str(hmm_path)) as hmm_file:
        hmm = hmm_file.read()
        query = TextSequence(name=b"query", sequence=seq.encode())
        digital = query.digitize(alphabet)  # digitize() returns a new object
        # hmmscan(queries, profiles): sequences first, HMMs second.
        top_hits = list(hmmscan([digital], [hmm]))
    if not top_hits:
        return math.inf, "no hits"
    hits = list(top_hits[0])
    if not hits:
        return math.inf, "no hits"
    best = min(hits, key=lambda h: h.evalue)
    return float(best.evalue), f"best hit {best.name} E={best.evalue:.2e}"


def _family_binary(seq: str, hmm_path: Path) -> tuple[float, str]:
    hmmscan = shutil.which("hmmscan")
    if not hmmscan:
        raise FamilyCheckUnavailable("hmmscan binary not in PATH")
    with tempfile.TemporaryDirectory() as tmp:
        fasta = os.path.join(tmp, "q.fasta")
        tbl = os.path.join(tmp, "out.tbl")
        with open(fasta, "w", encoding="utf-8") as f:
            f.write(">query\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")
        cmd = [hmmscan, "--noali", "--tblout", tbl, str(hmm_path), fasta]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise CheckError(f"hmmscan failed: {r.stderr.strip()[:300]}")
        best = math.inf
        with open(tbl, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        best = min(best, float(parts[4]))
                    except ValueError:
                        pass
        return best, f"best E={best:.2e}" if best != math.inf else "no hits"


def check_family(seq: str, pfam: str, evalue: float,
                 hmm_path: str | None = None,
                 hmm_dir: str | None = None) -> tuple[bool, str]:
    """Hmmscan the sequence against one Pfam family HMM.

    Prefers pyhmmer; falls back to the hmmscan binary. Raises
    FamilyCheckUnavailable when neither backend nor HMM file is available.
    """
    hmm = _find_hmm(pfam, hmm_path, hmm_dir)
    try:
        value, detail = _family_pyhmmer(seq, hmm)
    except FamilyCheckUnavailable:
        value, detail = _family_binary(seq, hmm)
    if value < evalue:
        return True, f"{pfam} hit: {detail} (< {evalue:.0e})"
    return False, f"{pfam}: {detail} (threshold {evalue:.0e})"


def run_checks(seq: str, checks: list, hmm_dir: str | None = None) -> dict:
    """Run all checks on a full sequence. Returns {name: result}.

    Each result: {"passed": bool, "detail": str}. Raises CheckError if a
    check cannot be evaluated at all (e.g. family check without HMMER).
    """
    results = {}
    for i, c in enumerate(checks):
        ctype = c["type"]
        name = c.get("name", f"{ctype}-{i}")
        if ctype == "valid_aa":
            passed, detail = check_valid_aa(seq)
        elif ctype == "motif":
            passed, detail = check_motif(seq, c["pattern"])
        elif ctype == "length":
            passed, detail = check_length(seq, c["min"], c["max"])
        elif ctype == "property":
            passed, detail = check_property(seq, c["property"], c["min"],
                                            c["max"], c.get("ph", 7.0))
        elif ctype == "family":
            passed, detail = check_family(seq, c["pfam"], c["evalue"],
                                          c.get("hmm_path"), hmm_dir)
        else:
            raise CheckError(f"unknown check type '{ctype}'")
        results[name] = {"passed": passed, "detail": detail,
                         "type": ctype}
    return results


def all_passed(results: dict) -> bool:
    return bool(results) and all(r["passed"] for r in results.values())


def family_backend_available() -> bool:
    """True if a family-check backend exists (pyhmmer or hmmscan binary)."""
    try:
        import pyhmmer  # noqa: F401
        return True
    except ImportError:
        return shutil.which("hmmscan") is not None


def random_sequence(length: int, rng: random.Random) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    return "".join(rng.choice(alphabet) for _ in range(length))


def audit_task(task, n_random: int = 100, seed: int = 0,
               hmm_dir: str | None = None,
               family_pending: bool = False) -> dict:
    """Validate one task: canonical solution must pass all checks, random
    sequences must (almost) never pass. Returns an audit report dict.

    With family_pending=True (family check needs HMMER, which is not
    available here), only the non-family checks are audited and the family
    check is reported as pending, not as passed.
    """
    rng = random.Random(seed)
    if family_pending:
        sub = [c for c in task.checks if c["type"] != "family"]
        try:
            canon_results = run_checks(task.canonical_solution, sub,
                                       hmm_dir)
            canon_pass = all_passed(canon_results)
            canon_error = None
        except CheckError as e:
            canon_results = {}
            canon_pass = False
            canon_error = str(e)
        return {
            "id": task.id,
            "canonical_pass": canon_pass,
            "canonical_results": canon_results,
            "canonical_error": canon_error,
            "random_pass": 0,
            "random_n": 0,
            "random_error": None,
            "family_pending_hmmer": True,
        }
    try:
        canon_results = run_checks(task.canonical_solution, task.checks,
                                   hmm_dir)
        canon_pass = all_passed(canon_results)
        canon_error = None
    except CheckError as e:
        canon_results = {}
        canon_pass = False
        canon_error = str(e)
    rand_pass = 0
    rand_error = None
    for _ in range(n_random):
        n = rng.randint(task.target_length[0], task.target_length[1])
        s = task.prefix + random_sequence(n - len(task.prefix), rng)
        try:
            if all_passed(run_checks(s, task.checks, hmm_dir)):
                rand_pass += 1
        except CheckError as e:
            rand_error = str(e)
            break
    return {
        "id": task.id,
        "canonical_pass": canon_pass,
        "canonical_results": canon_results,
        "canonical_error": canon_error,
        "random_pass": rand_pass,
        "random_n": n_random,
        "random_error": rand_error,
    }
