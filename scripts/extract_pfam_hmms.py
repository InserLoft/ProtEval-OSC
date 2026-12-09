"""Extract per-family HMM files from the full Pfam-A library.

Source: https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz
(Pfam 39.0, 2026-09, based on UniProtKB 2026_02). The full library is
cached at ~/.cache/pfam/Pfam-A.hmm.gz (628 MB); this script streams it
once and writes only the families ProtEval needs, so the repo stays small.

Usage:
  python scripts/extract_pfam_hmms.py [--library PATH] [--out-dir pfam]
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

WANTED = [
    "PF00069",  # Pkinase
    "PF00313",  # CSD
    "PF00085",  # Thioredoxin
    "PF00072",  # Response_reg
    "PF00106",  # adh_short
    "PF00005",  # ABC_tran
    "PF00009",  # GTP_EFTU
    "PF00018",  # SH3_1
    "PF00017",  # SH2
    "PF00254",  # FKBP
    "PF00026",  # Asp
    "PF00004",  # AAA
    "PF00010",  # HLH
    "PF00015",  # MCPsignal
    "PF00076",  # RRM_1
    "PF00096",  # zf-C2H2
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract Pfam family HMMs")
    ap.add_argument("--library",
                    default=str(Path.home() / ".cache/pfam/Pfam-A.hmm.gz"))
    ap.add_argument("--out-dir", default="pfam")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(WANTED)
    found: dict[str, list[str]] = {}
    block: list[str] = []
    current: str | None = None
    with gzip.open(args.library, "rt", encoding="ascii",
                   errors="replace") as gz:
        for line in gz:
            if line.startswith("HMMER3/f"):
                # Start of a new HMM block (header line included).
                block = [line]
                current = None
                continue
            block.append(line)
            if line.startswith("ACC"):
                acc = line.split()[1].split(".")[0]
                current = acc if acc in wanted else None
            if line.startswith("//") and current is not None:
                found[current] = block
                print(f"  {current}: {len(block)} lines")
                current = None
                if len(found) == len(wanted):
                    break
    missing = wanted - set(found)
    for acc, lines in found.items():
        (out_dir / f"{acc}.hmm").write_text("".join(lines),
                                            encoding="ascii")
    print(f"extracted {len(found)}/{len(wanted)} HMMs to {out_dir}")
    if missing:
        print(f"MISSING: {sorted(missing)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
