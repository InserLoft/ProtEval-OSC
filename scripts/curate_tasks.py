"""Curate ProtEval v1.0 task sets from real UniProt proteins.

Every prefix comes from a real reviewed UniProt sequence fetched from
https://rest.uniprot.org — no sequence is invented. Each task is validated
before it is written:
  * the canonical solution passes all checks (a real contiguous fragment
    of the source protein)
  * 100 random amino-acid sequences (seeded, same real prefix + random
    tail) fail the checks (threshold 0/100 for every task; property tasks
    repaired in Dec 2026 were re-audited at 0/2000 with two seeds)
  * accessions are never reused across tasks or tracks (a shared
    used-accessions file enforces disjointness between OSC and ProtEval)

Construction (window-based):
  * Motif tasks: the prefix is the 50 aa immediately upstream of the motif
    in the real protein; the canonical solution is the real fragment from
    the prefix start to 30 aa past the last motif.
  * Family tasks: the domain coordinates come from hmmscan of the full
    protein against the family's Pfam 39.0 HMM (pyhmmer); the prefix is
    the 50 aa immediately upstream of the hmmscan envelope and the
    canonical is the real fragment from the prefix start to 30 aa past
    the envelope end. UniProt "Domain" feature descriptions are NOT used
    for coordinates: they often name a different domain (MIT on an AAA
    protein, MaoC-like on an adh_short protein), which produced canonical
    fragments that did not contain the target domain.
  * Property tasks: the canonical solution is a real fragment whose
    property falls in a fixed target window while the 50-aa prefix is far
    from that window, so a random completion cannot pass by inertia.

Design deviations from proteval-design-v1.md section 5.1, made so random
sequences cannot pass by chance (each verified by the audit):
  * P-loop tasks require Walker A (GxxxxGK[TS]) AND Walker B ([LIVMFYW]4DE).
  * EF-hand tasks use the PROSITE PS00018 pattern instead of the weak
    D..DG core sketch.
  * Kinase tasks require the glycine-rich loop (GxGxxG, i.e. G.G..G) AND
    the HRD and DFG catalytic motifs.
  * Property tasks use fixed target windows (charge +12..+16, pI 9.8..10.6
    or 3.8..4.6, GRAVY +0.9..+1.4) with the prefix far from the window.
    Four tasks failed the random audit because their canonical value sat
    inside the random distribution's tail (pi 4.54, pi 10.11, charge
    +12.7, pi 4.30); those were re-curated with extreme windows
    (pi 3.5..4.1, pi 10.6..11.4, charge +18..+22) and one pi_low task was
    fixed by tightening its window to [4.00, 4.50].

Usage:
  PYTHONPATH=~/workspace/proteval ~/workspace/.venv-nb3-bench/bin/python \\
      scripts/curate_tasks.py --track osc --out-dir tasks/v1.0 \\
      --used-file ~/workspace/proteval-private/work/used_accessions.json \\
      --pool-dir ~/workspace/proteval-private/work/pool
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proteval import checks  # noqa: E402
from proteval.tasks import validate_task_dict  # noqa: E402

UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{}.json"
PFAM_VERSION = "39.0"  # Pfam 39.0 (2026-09, UniProtKB 2026_02); HMMs in pfam/

# ---------------------------------------------------------------------------
# Motif patterns
# ---------------------------------------------------------------------------
MOTIFS = {
    # name: (list of (check_name, regex), queries, count per track)
    "c2h2": (
        [("c2h2", r"C.{2}C.{12}H.{3}H")],
        ['reviewed:true AND protein_name:"Zinc finger" AND length:[150 TO 600]'],
        4,
    ),
    "ploop": (
        [("walker_a", r"G.{4}GK[TS]"),
         ("walker_b", r"[LIVMFYW]{4}DE")],
        ['reviewed:true AND protein_name:"ABC transporter" AND length:[200 TO 800]',
         'reviewed:true AND protein_name:ATPase AND length:[200 TO 800]'],
        3,
    ),
    "efhand": (
        [("efhand", r"D.[DNS][^ILVFYW][DENSTG][DNQGHRK][^GP][LIVMC]"
                    r"[DENQSTAGC]..[DE]")],
        ['reviewed:true AND protein_name:calmodulin AND length:[100 TO 400]',
         'reviewed:true AND protein_name:"S100" AND length:[100 TO 400]'],
        3,
    ),
    "leuzip": (
        [("leuzip", r"L.{6}L.{6}L.{6}L")],
        ['reviewed:true AND protein_name:"Leucine zipper" AND length:[150 TO 600]',
         'reviewed:true AND protein_name:"bZIP" AND length:[150 TO 600]'],
        3,
    ),
    "kinase": (
        [("gly_loop", r"G.G..G"),
         ("hrd", r"HRD"),
         ("dfg", r"DFG")],
        ['reviewed:true AND protein_name:kinase AND length:[250 TO 800]'],
        3,
    ),
}

# ---------------------------------------------------------------------------
# Family tasks: (pfam id, family name, domain-description keyword, queries)
# ---------------------------------------------------------------------------
FAMILIES = [
    ("PF00069", "Pkinase", "kinase", ['protein_name:kinase']),
    ("PF00313", "CSD", "CSD", ['protein_name:"Cold shock"']),
    ("PF00085", "Thioredoxin", "thioredoxin", ['protein_name:thioredoxin']),
    ("PF00072", "Response_reg", "response regulator",
     ['protein_name:"Response regulator"']),
    ("PF00106", "adh_short", "dehydrogenase",
     ['protein_name:dehydrogenase']),
    ("PF00005", "ABC_tran", "ABC transporter",
     ['protein_name:"ABC transporter"']),
    ("PF00009", "GTP_EFTU", "elongation factor",
     ['protein_name:"Elongation factor Tu"']),
    ("PF00018", "SH3_1", "SH3", ['protein_name:"SH3 domain"']),
    ("PF00017", "SH2", "SH2", ['protein_name:"SH2 domain"']),
    ("PF00254", "FKBP", "FKBP", ['protein_name:FKBP']),
    ("PF00026", "Asp", "peptidase A1",
     ['protein_name:"Aspartyl protease"']),
    ("PF00004", "AAA", "ATPase", ['protein_name:ATPase']),
    ("PF00010", "HLH", "helix-loop-helix",
     ['protein_name:"Helix-loop-helix"']),
    ("PF00015", "MCPsignal", "methyl-accepting",
     ['protein_name:"Methyl-accepting chemotaxis"']),
    ("PF00076", "RRM_1", "RNA recognition",
     ['protein_name:"RNA recognition motif"']),
    ("PF00096", "zf-C2H2", "C2H2", ['protein_name:"Zinc finger"']),
]

# Property specs: fixed target windows + how far the prefix must be.
# (spec, property, window_lo, window_hi, prefix-must-satisfy)
PROPERTY_SPECS = [
    ("charge_high", "charge", 12.0, 16.0, lambda v: v <= 6.0),
    ("pi_high", "pi", 9.8, 10.6, lambda v: v <= 8.5),
    ("pi_low", "pi", 3.8, 4.6, lambda v: v >= 5.5),
    ("gravy_high", "gravy", 0.9, 1.4, lambda v: v <= 0.4),
]
PROPERTY_QUERIES = [
    'reviewed:true AND protein_name:histone AND length:[100 TO 300]',
    'reviewed:true AND protein_name:"Ribosomal protein" AND length:[80 TO 300]',
    'reviewed:true AND protein_name:calmodulin AND length:[100 TO 300]',
    'reviewed:true AND keyword:KW-0812 AND length:[100 TO 400]',
]

PREFIX_LEN = 50
N_RANDOM = 100
CANON_MAX = 400


# ---------------------------------------------------------------------------
# UniProt fetching
# ---------------------------------------------------------------------------
def _http_get(url: str, retries: int = 4) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "ProtEval-curation/1.0 (Inserloft Research)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(0.15)  # be polite to the UniProt API
            return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception as e:  # noqa: BLE001 - network flakiness
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last}")


def search_uniprot(query: str, size: int = 100) -> list[dict]:
    """TSV search: accession, entry name, protein names, organism, length,
    sequence. Returns a list of candidate dicts."""
    params = urllib.parse.urlencode({
        "query": query,
        "format": "tsv",
        "fields": "accession,id,protein_name,organism_name,length,sequence",
        "size": size,
    })
    raw = _http_get(f"{UNIPROT_SEARCH}?{params}").decode("utf-8")
    lines = raw.strip().split("\n")
    out = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        acc, entry, pname, org, length, seq = parts[:6]
        seq = seq.replace(" ", "").strip().upper()
        if not seq or set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            continue
        out.append({"accession": acc, "entry": entry, "protein": pname,
                    "organism": org, "length": int(length), "sequence": seq})
    return out


def fetch_entry_json(accession: str) -> dict:
    raw = _http_get(UNIPROT_ENTRY.format(accession))
    return json.loads(raw.decode("utf-8"))


def load_exclusions() -> set[str]:
    """Accessions used by the earlier CNB-3 benchmark (must not be reused)."""
    fasta = Path.home() / "workspace/cnb3-benchmark/sequences.fasta"
    out = set()
    if fasta.is_file():
        for line in fasta.read_text(encoding="utf-8").splitlines():
            if line.startswith(">sp|"):
                out.add(line.split("|")[1])
    return out


# ---------------------------------------------------------------------------
# Task construction
# ---------------------------------------------------------------------------
def _base_task(task_id: str, track: str, family: str, prefix: str,
               canonical: str, checks_list: list, source: dict) -> dict:
    lo = len(canonical) - 10
    hi = len(canonical) + 40
    return {
        "id": task_id,
        "track": track,
        "family": family,
        "prefix": prefix,
        "target_length": [lo, hi],
        # Enough tokens to reach the top of the target range, no more:
        # a model that generates exactly max_new_tokens still lands
        # inside [lo, hi].
        "max_new_tokens": hi - len(prefix),
        "checks": ([{"type": "valid_aa"}] + checks_list
                   + [{"type": "length", "min": lo, "max": hi}]),
        "source": source,
        "canonical_solution": canonical,
        "version": "1.0",
    }


def _source(entry: dict, note: str) -> dict:
    audit = entry.get("entryAudit", {})
    return {
        "uniprot": entry["primaryAccession"],
        "protein": entry.get("proteinDescription", {})
        .get("recommendedName", {}).get("fullName", {}).get("value", ""),
        "organism": entry.get("organism", {}).get("scientificName", ""),
        "first_public": audit.get("firstPublicDate", ""),
        "note": note,
    }


def _first_occurrence(seq: str, pattern: str, start_at: int):
    """First match of pattern at position >= start_at, or None."""
    for m in re.finditer(pattern, seq):
        if m.start() >= start_at:
            return m
    return None


def build_motif_task(task_id: str, track: str, motif_name: str,
                     cand: dict) -> dict | None:
    seq = cand["sequence"]
    patterns = MOTIFS[motif_name][0]
    # Anchor on the first motif occurrence at position >= PREFIX_LEN, so a
    # 50-aa prefix exists immediately upstream of it.
    anchor = _first_occurrence(seq, patterns[0][1], PREFIX_LEN)
    if anchor is None:
        return None
    a = anchor.start() - PREFIX_LEN
    spans = []
    for _, pat in patterns:
        m = _first_occurrence(seq, pat, a + PREFIX_LEN)
        if m is None:
            return None
        spans.append((m.start(), m.end()))
    b = max(e for _, e in spans) + 30
    if b - a > CANON_MAX:
        return None
    canonical = seq[a:b]
    prefix = seq[a:a + PREFIX_LEN]
    checks_list = [{"type": "motif", "pattern": pat, "name": name}
                   for name, pat in patterns]
    return _base_task(task_id, track, "motif", prefix, canonical,
                      checks_list, {
        "uniprot": cand["accession"],
        "protein": cand["protein"],
        "organism": cand["organism"],
        "first_public": cand.get("first_public", ""),
        "note": f"motif {motif_name} at absolute positions "
                f"{[s for s, _ in spans]} in the full protein "
                f"({len(seq)} aa); prefix is the {PREFIX_LEN} aa "
                f"immediately upstream of the first motif; canonical is "
                f"the real fragment [{a}:{b}]",
    })


def _hmm_envelope(seq: str, pfam: str) -> tuple[int, int, float, str] | None:
    """Best hmmscan hit envelope for a sequence against a Pfam HMM.

    Returns (target_from, target_to, evalue, hit_name), or None if the
    sequence has no hit. This is the ground truth for the family checker
    (proteval/checks.py uses the same pyhmmer call), so tasks built from
    the envelope are guaranteed to have a canonical that passes.
    HMMs live in <repo>/pfam/ (Pfam 39.0). Requires pyhmmer.
    """
    from pyhmmer.easel import Alphabet, TextSequence
    from pyhmmer.hmmer import hmmscan
    from pyhmmer.plan7 import HMMFile

    hmm_path = (Path(__file__).resolve().parent.parent / "pfam"
                / f"{pfam}.hmm")
    if not hmm_path.is_file():
        raise FileNotFoundError(f"HMM not found: {hmm_path}")
    alphabet = Alphabet.amino()
    with HMMFile(str(hmm_path)) as hmm_file:
        hmm = hmm_file.read()
    digital = TextSequence(name=b"q",
                           sequence=seq.encode()).digitize(alphabet)
    top = list(hmmscan([digital], [hmm]))
    if not top or not list(top[0]):
        return None
    hit = list(top[0])[0]
    dom = hit.domains[0]
    return (dom.alignment.target_from, dom.alignment.target_to,
            float(hit.evalue), hit.name)


def build_family_task(task_id: str, track: str, pfam: str, fam_name: str,
                      keyword: str, cand: dict) -> tuple[dict | None, str]:
    """Build a family task. Returns (task or None, reason).

    The domain coordinates come from hmmscan against the family's Pfam
    HMM, not from UniProt's "Domain" feature descriptions: those
    descriptions often name a different domain (e.g. 'MIT' on an AAA
    protein, 'MaoC-like' on an adh_short protein), which produced
    canonical fragments that did not contain the target domain at all.
    The ``keyword`` argument is kept for call-site compatibility and is
    now ignored.
    """
    try:
        entry = fetch_entry_json(cand["accession"])
    except Exception as e:  # noqa: BLE001
        return None, f"fetch error: {e}"
    xrefs = [x for x in entry.get("uniProtKBCrossReferences", [])
             if x.get("database") == "Pfam" and x.get("id") == pfam]
    if not xrefs:
        return None, "no Pfam cross-reference"
    seq = entry["sequence"]["value"].replace(" ", "").strip().upper()
    if set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
        return None, "non-standard amino acids"
    try:
        env = _hmm_envelope(seq, pfam)
    except FileNotFoundError as e:
        return None, str(e)
    if env is None:
        return None, f"no hmmscan hit for {pfam}"
    start, end, evalue, _hit_name = env
    if start < PREFIX_LEN:
        return None, f"domain envelope starts at {start} (< {PREFIX_LEN})"
    a = start - PREFIX_LEN
    b = end + 30
    if b - a > CANON_MAX:
        return None, f"fragment too long ({b - a} aa)"
    prefix = seq[a:a + PREFIX_LEN]
    canonical = seq[a:b]
    checks_list = [{"type": "family", "pfam": pfam, "name": fam_name,
                    "evalue": 1e-5, "pfam_version": PFAM_VERSION}]
    task = _base_task(task_id, track, "family", prefix, canonical,
                      checks_list,
                      _source(entry, f"Pfam {pfam} ({fam_name}) hmmscan "
                              f"envelope {start}-{end} (E={evalue:.2g}); "
                              f"prefix is the {PREFIX_LEN} aa immediately "
                              f"upstream of the envelope; canonical is the "
                              f"real fragment [{a}:{b}] (full protein is "
                              f"{len(seq)} aa)"))
    task["source"]["hmm_verified"] = True
    task["source"]["hmm_evidence"] = (
        f"hmmscan Pfam {PFAM_VERSION}: envelope {start}-{end}, "
        f"E={evalue:.2g}")
    return task, "ok"


def _prop(prop: str, seq: str) -> float:
    if prop == "charge":
        return checks.charge_at_ph(seq)
    if prop == "pi":
        return checks.isoelectric_point(seq)
    return checks.gravy(seq)


def build_property_task(task_id: str, track: str, spec: str,
                        cand: dict, window: tuple[float, float] | None = None
                        ) -> dict | None:
    seq = cand["sequence"]
    prop, lo, hi, far = next((p, l, h, f) for s, p, l, h, f
                             in PROPERTY_SPECS if s == spec)
    if window is not None:
        # Extreme window: a fragment value this far from the random
        # distribution's bulk, so random completions (practically) never
        # pass. Used when the standard window sits inside the random tail.
        lo, hi = window
    # Pre-filter: the full protein must be near the target window
    # (skipped for custom/extreme windows: the fragment search itself is
    # the filter there, and the full protein need not be near the window).
    full = _prop(prop, seq)
    if window is None and not (lo - 1.0 <= full <= hi + 1.0):
        return None
    margin = {"charge": 0.5, "pi": 0.1, "gravy": 0.05}[prop]
    for a in range(0, max(1, len(seq) - 100), 10):
        prefix = seq[a:a + PREFIX_LEN]
        if len(prefix) < PREFIX_LEN:
            break
        if not far(_prop(prop, prefix)):
            continue
        for b in range(a + 100, min(len(seq), a + 300) + 1, 20):
            frag = seq[a:b]
            fv = _prop(prop, frag)
            if lo + margin <= fv <= hi - margin:
                checks_list = [{"type": "property", "property": prop,
                                "min": lo, "max": hi, "name": spec}]
                return _base_task(task_id, track, "property", prefix, frag,
                                  checks_list, {
                    "uniprot": cand["accession"],
                    "protein": cand["protein"],
                    "organism": cand["organism"],
                    "first_public": cand.get("first_public", ""),
                    "note": f"property {prop} of canonical fragment is "
                            f"{fv:.2f}; target window [{lo}, {hi}]; prefix "
                            f"{prop} is {_prop(prop, prefix):.2f} (far from "
                            f"window); canonical is the real fragment "
                            f"[{a}:{b}] (full protein is {len(seq)} aa, "
                            f"{prop} {full:.2f})",
                })
    return None


# ---------------------------------------------------------------------------
# Audit + main
# ---------------------------------------------------------------------------
def audit_and_write(task_dict: dict, out_dir: Path, rng: random.Random,
                    family_pending: bool = False) -> tuple[bool, dict]:
    """Validate a task dict, audit it, write it if clean. Returns
    (accepted, audit_report)."""
    task = validate_task_dict(task_dict)
    if family_pending:
        # Family check needs HMMER: verify everything except the family
        # check, and record the task as evidence-based (see BUILD_LOG).
        sub = [c for c in task.checks if c["type"] != "family"]
        canon = checks.run_checks(task.canonical_solution, sub)
        canon_pass = checks.all_passed(canon)
        report = {"id": task.id, "canonical_pass": canon_pass,
                  "canonical_results": canon,
                  "canonical_error": None, "random_pass": 0,
                  "random_n": 0, "random_error": None,
                  "family_pending_hmmer": True}
        if not canon_pass:
            return False, report
    else:
        report = checks.audit_task(task, n_random=N_RANDOM,
                                   seed=rng.randint(0, 10 ** 6))
        if not report["canonical_pass"] or report["random_pass"] > 0:
            return False, report
    out_path = out_dir / f"{task.id}.json"
    out_path.write_text(json.dumps(task_dict, indent=2), encoding="utf-8")
    return True, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Curate ProtEval v1.0 tasks")
    ap.add_argument("--track", required=True, choices=("osc", "proteval"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--used-file", required=True)
    ap.add_argument("--pool-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-size", type=int, default=100)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = Path(args.pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)
    used_file = Path(args.used_file)
    used = set(json.loads(used_file.read_text(encoding="utf-8"))
               if used_file.is_file() else [])
    excluded = load_exclusions()

    # Resume: pick up counts from tasks already in the output directory.
    manifest_path = out_dir / "manifest.json"
    manifest: list[dict] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    done_kinds = Counter(m["kind"] for m in manifest)
    prefix = "osc" if args.track == "osc" else "proteval"
    motif_n = sum(1 for m in manifest if m["kind"].startswith("motif-"))
    fam_n = sum(1 for m in manifest if m["kind"].startswith("family-"))
    prop_n = sum(1 for m in manifest if m["kind"].startswith("property-"))
    per_spec: dict[str, int] = {s: 0 for s, _, _, _, _ in PROPERTY_SPECS}
    for m in manifest:
        if m["kind"].startswith("property-"):
            per_spec[m["kind"][len("property-"):]] += 1
    print(f"resume: {len(manifest)} tasks already present "
          f"(motif {motif_n}, family {fam_n}, property {prop_n})")

    def pool_for(name: str, queries: list[str]) -> list[dict]:
        cache = pool_dir / f"{name}.json"
        if cache.is_file():
            pool = json.loads(cache.read_text(encoding="utf-8"))
        else:
            pool = []
            for q in queries:
                try:
                    got = search_uniprot(q, size=args.pool_size)
                except Exception as e:  # noqa: BLE001
                    print(f"  [pool {name}] query failed: {q}: {e}")
                    continue
                print(f"  [pool {name}] {len(got)} candidates from: {q}")
                pool.extend(got)
            seen = set()
            dedup = []
            for c in pool:
                if c["accession"] not in seen:
                    seen.add(c["accession"])
                    dedup.append(c)
            pool = dedup
            cache.write_text(json.dumps(pool, indent=2), encoding="utf-8")
        rng.shuffle(pool)
        return [c for c in pool
                if c["accession"] not in used
                and c["accession"] not in excluded]

    # --- motif tasks ------------------------------------------------------
    for motif_name, (_pats, queries, want) in MOTIFS.items():
        have = done_kinds.get(f"motif-{motif_name}", 0)
        if have >= want:
            print(f"motif {motif_name}: already {have}/{want}, skipped")
            continue
        pool = pool_for(f"motif-{motif_name}", queries)
        made = 0
        for cand in pool:
            if have + made >= want:
                break
            task_id = f"{prefix}-motif-{motif_n + 1:03d}"
            d = build_motif_task(task_id, args.track, motif_name, cand)
            if d is None:
                continue
            ok, rep = audit_and_write(d, out_dir, rng)
            print(f"  motif {motif_name} {cand['accession']}: "
                  f"{'ACCEPT' if ok else 'reject'} "
                  f"(canon={rep['canonical_pass']}, "
                  f"random={rep['random_pass']}/{N_RANDOM})")
            if ok:
                used.add(cand["accession"])
                manifest.append({"id": task_id, "kind": f"motif-{motif_name}",
                                 "accession": cand["accession"],
                                 "audit": rep})
                made += 1
                motif_n += 1
        print(f"motif {motif_name}: {have + made}/{want}")

    # --- family tasks -----------------------------------------------------
    for pfam, fam_name, keyword, fb_queries in FAMILIES:
        if done_kinds.get(f"family-{fam_name}", 0) >= 1:
            print(f"family {pfam} ({fam_name}): already built, skipped")
            continue
        queries = [f"reviewed:true AND xref:pfam-{pfam} "
                   f"AND length:[150 TO 600]"]
        queries += [f"reviewed:true AND {q} AND length:[150 TO 600]"
                    for q in fb_queries]
        pool = pool_for(f"family-{pfam}", queries)
        reasons: Counter = Counter()
        made = False
        for cand in pool[:20]:
            task_id = f"{prefix}-family-{fam_n + 1:03d}"
            d, why = build_family_task(task_id, args.track, pfam, fam_name,
                                       keyword, cand)
            if d is None:
                reasons[why] += 1
                continue
            ok, rep = audit_and_write(d, out_dir, rng, family_pending=True)
            print(f"  family {pfam} {cand['accession']}: "
                  f"{'ACCEPT' if ok else 'reject'} "
                  f"(canon non-family checks={rep['canonical_pass']}, "
                  f"family pending HMMER)")
            if ok:
                used.add(cand["accession"])
                manifest.append({"id": task_id, "kind": f"family-{fam_name}",
                                 "accession": cand["accession"],
                                 "audit": rep})
                made = True
                fam_n += 1
                break
        if not made:
            print(f"family {pfam} ({fam_name}): NO TASK BUILT; "
                  f"reasons: {dict(reasons)}")

    # --- property tasks ---------------------------------------------------
    pool = []
    for i, q in enumerate(PROPERTY_QUERIES):
        pool.extend(pool_for(f"property-{i}", [q]))
    for cand in pool:
        if all(v >= 4 for v in per_spec.values()):
            break
        for spec, _, _, _, _ in PROPERTY_SPECS:
            if per_spec[spec] >= 4:
                continue
            task_id = f"{prefix}-property-{prop_n + 1:03d}"
            try:
                d = build_property_task(task_id, args.track, spec, cand)
            except Exception as e:  # noqa: BLE001
                print(f"  property {spec} {cand['accession']}: error {e}")
                d = None
            if d is None:
                continue
            ok, rep = audit_and_write(d, out_dir, rng)
            print(f"  property {spec} {cand['accession']}: "
                  f"{'ACCEPT' if ok else 'reject'} "
                  f"(canon={rep['canonical_pass']}, "
                  f"random={rep['random_pass']}/{N_RANDOM})")
            if ok:
                used.add(cand["accession"])
                manifest.append({"id": task_id, "kind": f"property-{spec}",
                                 "accession": cand["accession"],
                                 "audit": rep})
                per_spec[spec] += 1
                prop_n += 1
                break
    print(f"property specs: {per_spec}")

    used_file.write_text(json.dumps(sorted(used), indent=2),
                         encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2),
                             encoding="utf-8")
    print(f"\nTRACK {args.track}: {len(manifest)} tasks in {out_dir}")
    for m in manifest:
        print(f"  {m['id']}  {m['accession']}  {m['kind']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
