"""Read and audit the locked NHANES release without editing it."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SPEC = Path("docs/phase2/spec")
LOCK_PATH = SPEC / "BASELINE_LOCK.json"
PROCESSED = Path("data/processed/local_20261103T142809_850028Z")
ADULT = PROCESSED / "nhanes_prepared_adult18.csv.gz"
MASTER = PROCESSED / "nhanes_prepared_all.csv.gz"
ITEMS = tuple(f"DPQ{i:03d}" for i in range(10, 100, 10))
REQUIRED = set(ITEMS) | {
    "SEQN", "sample_main", "adult18", "phq9_n_valid", "phq9", "midpoint_diff_abs_h",
    "midpoint_antipodal", "duration_diff_clock_h", "WTMEC2YR", "RIDSTATR",
    "SDMVSTRA", "SDMVPSU", "RIDAGEYR", "RIAGENDR", "clock_complete", "clock_unambiguous",
}


def require(condition: bool, message: str) -> None:
    """Raise a validation error even when Python is invoked with optimization."""
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def baseline_integrity(root: Path) -> dict:
    """Check every packaged baseline item, including legacy run pointers."""
    lock = json.loads((root / LOCK_PATH).read_text(encoding="utf-8"))
    entries = lock["files"]
    paths = [entry["path"] for entry in entries]
    require(len(paths) == len(set(paths)), "Duplicate file in baseline lock")
    groups = {
        "legacy_python": sum(p.startswith(("src/", "scripts/", "tests/")) and p.endswith(".py") for p in paths),
        "raw_xpt": sum(p.startswith("data/raw/") and p.endswith(".xpt") for p in paths),
        "prepared_gzip": sum(p.startswith("data/processed/") and p.endswith(".csv.gz") for p in paths),
        "legacy_docs": sum(p.startswith("docs/part2/") and not p.endswith("/amarpr.pdf") for p in paths),
        "phase1_latest": sum(p.startswith("reports/phase1/") and p.endswith("/latest.json") for p in paths),
    }
    require(groups == dict(legacy_python=46, raw_xpt=5, prepared_gzip=2, legacy_docs=13, phase1_latest=2),
            f"Unexpected baseline lock inventory: {groups}")
    mismatches = []
    for entry in entries:
        path = root / entry["path"]
        if (not path.is_file() or path.stat().st_size != entry["bytes"]
                or sha256(path) != entry["sha256"]):
            mismatches.append(entry["path"])
    require(not mismatches, "Baseline checksum/size failure: " + ", ".join(mismatches))
    raw_sums = root / "data/SHA256SUMS.txt"
                                                                                      
                                                                             
    if "data/SHA256SUMS.txt" in paths:
        expected_raw = {entry["path"]: entry["sha256"] for entry in entries
                        if entry["path"].startswith("data/raw/")}
        legacy_raw = {f"data/raw/{name}": digest for digest, name in
                      (line.split() for line in raw_sums.read_text(encoding="utf-8-sig").splitlines() if line.strip())}
        require(legacy_raw == expected_raw, "Phase 1 raw checksum index differs from the handoff")
    return {"status": "PASS", "files_checked": len(entries), **groups,
            "lock_sha256": sha256(root / LOCK_PATH), "mismatches": mismatches}


def parse_bool(value: str, field: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"{field}: expected True or False, got {value!r}")


def finite(value: str, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: missing or invalid number {value!r}") from exc
    require(math.isfinite(number), f"{field}: nonfinite number {value!r}")
    return number


def integer(value: str, field: str) -> int:
    number = finite(value, field)
    require(number.is_integer(), f"{field}: expected an integer, got {value!r}")
    return int(number)


def id_fingerprint(ids: list[int]) -> str:
    """SHA-256 of ascending decimal IDs, each terminated with LF."""
    return hashlib.sha256("".join(f"{i}\n" for i in sorted(ids)).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Person:
    seqn: int
    phq9: int
    midpoint: float
    duration_signed: float
    antipodal: bool
    weight: float
    stratum: int
    psu: int
    age_group: str
    sex: int

    @property
    def a(self) -> bool:
        return self.phq9 >= 10


def read_table(path: Path) -> tuple[list[str], dict[int, dict[str, str]]]:
    """Reject malformed headers, nonrectangular records and duplicate IDs."""
    with gzip.open(path, mode="rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        require(REQUIRED <= set(header) and len(header) == len(set(header)),
                f"{path.name}: missing required fields or duplicate column")
        rows = {}
        for row in reader:
            require(None not in row and None not in row.values(), f"{path.name}: nonrectangular CSV row")
            key = integer(row["SEQN"], "SEQN")
            require(key > 0 and key not in rows, f"{path.name}: invalid or duplicate SEQN {key}")
            rows[key] = row
    return header, rows


def age_group(age: int) -> str:
    require(18 <= age <= 80, f"Invalid adult age code {age}")
    if age < 40:
        return "18-39"
    if age < 60:
        return "40-59"
    return "60-79" if age < 80 else "80+"


def parse_person(seqn: int, row: dict[str, str]) -> Person:
    """Validate a row already selected by the baseline sample_main flag."""
    values = [integer(row[c], c) for c in ITEMS]
    score = integer(row["phq9"], "phq9")
    require(integer(row["phq9_n_valid"], "phq9_n_valid") == 9
            and all(0 <= i <= 3 for i in values), f"SEQN {seqn}: invalid PHQ items")
    require(0 <= score <= 27 and sum(values) == score, f"SEQN {seqn}: invalid PHQ score")
    midpoint = finite(row["midpoint_diff_abs_h"], "midpoint_diff_abs_h")
    duration = finite(row["duration_diff_clock_h"], "duration_diff_clock_h")
    antipodal = parse_bool(row["midpoint_antipodal"], "midpoint_antipodal")
    require(0 <= midpoint <= 12 and abs(duration) < 24, f"SEQN {seqn}: invalid clock difference")
    require(antipodal == math.isclose(midpoint, 12, abs_tol=1e-10, rel_tol=0),
            f"SEQN {seqn}: inconsistent midpoint tie")
    weight = finite(row["WTMEC2YR"], "WTMEC2YR")
    require(weight > 0 and integer(row["RIDSTATR"], "RIDSTATR") == 2,
            f"SEQN {seqn}: invalid MEC weight or participation")
    stratum, psu, sex = (integer(row[c], c) for c in ("SDMVSTRA", "SDMVPSU", "RIAGENDR"))
    require(stratum > 0 and psu in (1, 2) and sex in (1, 2),
            f"SEQN {seqn}: invalid survey or sex code")
    return Person(seqn, score, midpoint, duration, antipodal, weight, stratum, psu,
                  age_group(integer(row["RIDAGEYR"], "RIDAGEYR")), sex)


def sample_flow(adults: dict[int, dict[str, str]], master_n: int) -> tuple[list[dict], set[int]]:
    """Audit exclusions in the sequence used by the original preparation."""
    def positive_weight(row):
        value = row["WTMEC2YR"]
        return value not in ("", "NA") and finite(value, "WTMEC2YR") > 0

    flow = [{"step": "DEMO base", "enter_n": master_n, "excluded_n": 0, "remaining_n": master_n},
            {"step": "age 18+", "enter_n": master_n, "excluded_n": master_n - len(adults),
             "remaining_n": len(adults)}]
    current = adults
    steps = [
        ("valid age and recorded sex", lambda r: float(r["RIDAGEYR"]) in range(18, 81)
         and float(r["RIAGENDR"]) in (1, 2)),
        ("positive MEC weight", positive_weight),
        ("valid survey design", lambda r: float(r["SDMVSTRA"]).is_integer()
         and float(r["SDMVSTRA"]) > 0 and float(r["SDMVPSU"]) in (1, 2)),
        ("nine valid PHQ items", lambda r: r["phq9"] not in ("NA", "")),
        ("four valid clocks", lambda r: parse_bool(r["clock_complete"], "clock_complete")),
        ("distinct sleep/wake endpoints", lambda r: parse_bool(r["clock_unambiguous"], "clock_unambiguous")),
    ]
    for step, eligible in steps:
        previous_n = len(current)
        current = {key: r for key, r in current.items() if eligible(r)}
        flow.append(dict(step=step, enter_n=previous_n, excluded_n=previous_n - len(current),
                         remaining_n=len(current)))
    return flow, set(current)


def select_main(adults: dict[int, dict[str, str]]) -> list[Person]:
    return [parse_person(key, row) for key, row in sorted(adults.items())
            if parse_bool(row["sample_main"], "sample_main")]


def load_cohort(root: Path) -> tuple[list[Person], dict]:
    """Read both prepared tables after the baseline lock check in the runner."""
    header, adults = read_table(root / ADULT)
    master_header, master = read_table(root / MASTER)
    require(header == master_header and len(header) == 154
            and len(adults) == 8153 and len(master) == 11933, "Invalid prepared table dimensions")
    require(all(r == master.get(key) for key, r in adults.items()), "Adult file rows differ from master")
    master_adults = {i for i, r in master.items() if parse_bool(r["adult18"], "adult18")}
    people = select_main(adults)
    ids = [p.seqn for p in people]
    master_main = {i for i, r in master.items() if parse_bool(r["sample_main"], "sample_main")}
    flow, flow_ids = sample_flow(adults, len(master))
    require(len(ids) == 5340 and set(adults) == master_adults and set(ids) == master_main == flow_ids,
            "Main cohort differs from size, master membership or exclusion-flow contract")
    design = Counter((p.stratum, p.psu) for p in people)
    audit = {
        "data_cycle": "August 2021–August 2023",
        "adult_input": {"path": ADULT.as_posix(), "sha256": sha256(root / ADULT),
                        "rows": len(adults), "columns": len(header)},
        "master_input": {"path": MASTER.as_posix(), "sha256": sha256(root / MASTER),
                         "rows": len(master), "columns": len(master_header)},
        "sample_main_n": len(ids), "sample_main_unique_seqn_n": len(set(ids)),
        "sample_main_id_sha256": id_fingerprint(ids),
        "identical_pairs_and_weight_perspectives": True,
        "adult_rows_match_master": True, "sample_flow": flow,
        "positive_finite_mec_weights_n": len(people),
        "weight_sum": math.fsum(p.weight for p in people),
        "weight_min": min(p.weight for p in people), "weight_max": max(p.weight for p in people),
        "strata_n": len({p.stratum for p in people}), "stratum_psu_n": len(design),
        "stratum_psu_counts": [{"SDMVSTRA": s, "SDMVPSU": u, "n": n}
                               for (s, u), n in sorted(design.items())],
    }
    return people, audit
