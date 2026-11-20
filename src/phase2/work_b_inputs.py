"""Locked input verification and explicit cohort validation for Work B."""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

from .inputs import ADULT, finite, id_fingerprint, integer, parse_bool, parse_person, read_table, require, sha256

SPEC = Path("docs/phase2/work_b/spec")
def _active_work_a_run():
                                                                                      
    parent = Path(__file__).resolve().parents[2]
    pointer = json.loads((parent / "reports/phase2/work_a/latest.json").read_text(encoding="utf-8"))
    run_id = pointer["run_id"]
    require(run_id.startswith("work_a_") and (parent / "reports/phase2/work_a" / run_id / "RUN_STATUS.json").is_file(),
            "Invalid current Work A run")
    return run_id

A_ID = _active_work_a_run()
A_DIR = Path("reports/phase2/work_a") / A_ID
B_ROOT = Path("reports/phase2/work_b")
F_ROOT = Path("figures/phase2/work_b")
R_ROOT = Path("docs/phase2/report")
BMI = "BMXBMI"
WEIGHT = "WTMEC2YR"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_baseline(root: Path) -> dict:
    """Compare the bytes of all members, including Work A's internal manifest."""
    contract = read_json(root / SPEC / "WORK_A_ARCHIVE_LOCK.json")
    lock_path = root / SPEC / "WORK_A_MEMBER_LOCK.json"
    lock = read_json(lock_path)
    records = {r["path"]: r for r in lock["files"]}
    require(lock["source_sha256"] == contract["sha256"] and len(records) == len(lock["files"]) == 232,
            "Invalid Work A member lock")
    supplied = read_json(root / "FULL_ARCHIVE_MANIFEST.json")
    require(len(supplied["files"]) == 231
            and all(records.get(entry["path"]) == entry for entry in supplied["files"]),
            "Feedback mismatch between the original Work A manifest and member lock")
    changed, missing = [], []
    for relative, entry in records.items():
        path = root / relative
        if not path.is_file():
            missing.append(relative)
        elif path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            changed.append(relative)
                                                                                      
                                                                                        
    latest = "reports/phase2/work_a/latest.json"
    changed = [c for c in changed if c != latest]
    require(not changed and not missing, f"Protected members changed={changed} missing={missing}")
    active = read_json(root / "reports/phase2/work_a/latest.json")
    require(active["run_id"] == A_ID, "Unexpected Work A integration run")
    arun = root / A_DIR
    require(read_json(arun / "RUN_STATUS.json")["status"] == "SUCCESS"
            and read_json(arun / "independent_oracle.json")["status"] == "PASS"
            and read_json(arun / "TEST_RESULTS.json")["independent_real_data_check"]["status"] == "PASS",
            "Current Work A is not independently verified")
    return dict(status="PASS", files_checked=len(records), modified=changed, deleted=missing,
                intentionally_updated_pointer=latest if A_ID != contract.get("work_a_run_id") else None,
                member_lock_sha256=sha256(lock_path), work_a_zip_sha256=lock["source_sha256"],
                work_a_run_id=A_ID)


def optional_float(value: str, field: str) -> float | None:
    return None if value in ("NA", "") else finite(value, field)


def validate_bmi_member(row: dict[str, str], eligible: bool) -> tuple[float, float] | None:
    selected = parse_bool(row["sample_auxiliary_bmi_adult"], "sample_auxiliary_bmi_adult")
    require(selected == eligible, f"Wrong BMI sample flag for SEQN {row['SEQN']}")
    if selected:
        value, weight = finite(row[BMI], BMI), finite(row[WEIGHT], WEIGHT)
        require(value > 0 and weight > 0, f"Nonpositive BMI or weight for {row['SEQN']}")
        return value, weight
    return None


def audit_events(root: Path, people) -> dict:
    """Join Work A immutable person-level event output to the selected cohort."""
    rows = csv_rows(root / A_DIR / "derived_events.csv.gz")
    events = {integer(r["SEQN"], "SEQN"): r for r in rows}
    require(len(rows) == len(events) == len(people)
            and set(events) == {p.seqn for p in people}, "Work A event cohort mismatch")
    for p in people:
        row = events[p.seqn]
        require(integer(row["phq9"], "phq9") == p.phq9
                and parse_bool(row["A"], "A") == p.a
                and parse_bool(row["B"], "B") == (p.midpoint >= 1)
                and parse_bool(row["C"], "C") == (abs(p.duration_signed) >= 1),
                f"Work A event/score mismatch at SEQN {p.seqn}")
    return {"run": A_ID, "file": (A_DIR / "derived_events.csv.gz").as_posix(),
            "matched": len(events), "sha256": sha256(root / A_DIR / "derived_events.csv.gz")}


def read_samples(root: Path) -> tuple[list, list[tuple[int, float, float]], dict]:
    path = root / ADULT
    header, rows = read_table(path)
    extra = {BMI, "in_BMX_L", "sample_auxiliary_bmi_adult", "mec_weight_positive", "design_valid"}
    require(extra <= set(header) and len(header) == 154 and len(rows) == 8153, "Prepared table shape/schema")
    people, bmi = [], []
    bmi_flow = dict(adults=len(rows), positive_mec=0, survey_design=0, bmx_record=0, positive_bmi=0)
    exclusions = dict(no_positive_weight=0, invalid_design=0, no_bmx_record=0, missing_bmi=0, nonpositive_bmi=0)
    for seqn, r in sorted(rows.items()):
        require(parse_bool(r["adult18"], "adult18") and 18 <= integer(r["RIDAGEYR"], "RIDAGEYR") <= 80,
                f"Non-adult in adult table: {seqn}")
        if parse_bool(r["sample_main"], "sample_main"):
            people.append(parse_person(seqn, r))
        weight = optional_float(r[WEIGHT], WEIGHT)
        stratum = optional_float(r["SDMVSTRA"], "SDMVSTRA")
        psu = optional_float(r["SDMVPSU"], "SDMVPSU")
        positive = weight is not None and weight > 0
        design = stratum is not None and stratum > 0 and stratum.is_integer() and psu in (1, 2)
        require(positive == parse_bool(r["mec_weight_positive"], "mec_weight_positive")
                and design == parse_bool(r["design_valid"], "design_valid"), f"Weight/design flag mismatch {seqn}")
        in_bmx = parse_bool(r["in_BMX_L"], "in_BMX_L")
        val = optional_float(r[BMI], BMI)
        bmi_flow["positive_mec"] += int(positive)
        bmi_flow["survey_design"] += int(positive and design)
        bmi_flow["bmx_record"] += int(positive and design and in_bmx)
        eligible = positive and design and in_bmx and val is not None and val > 0
        selected = validate_bmi_member(r, eligible)
        if selected is not None:
            bmi.append((seqn, *selected))
            bmi_flow["positive_bmi"] += 1
        elif not positive:
            exclusions["no_positive_weight"] += 1
        elif not design:
            exclusions["invalid_design"] += 1
        elif not in_bmx:
            exclusions["no_bmx_record"] += 1
        elif val is None:
            exclusions["missing_bmi"] += 1
        else:
            exclusions["nonpositive_bmi"] += 1
    a_count = sum(p.a for p in people)
    overlap = len({p.seqn for p in people} & {i for i, _, _ in bmi})
    anchors = read_json(root / SPEC / "EXPECTED_ANCHORS.json")
    checks = dict(n_adults=len(rows), columns=len(header), n_main=len(people), n_bmi=len(bmi),
                  A_phq9_ge10=a_count, n_main_bmi_overlap=overlap)
    require(all(anchors[k] == val for k, val in checks.items()), f"Unexpected cohort counts {checks}")
    require(sum(exclusions.values()) + len(bmi) == len(rows), "BMI exclusions do not reconcile")
    match = audit_events(root, people)
    main_fp = id_fingerprint([p.seqn for p in people])
    a_sample = read_json(root / A_DIR / "sample_audit.json")
    require(main_fp == a_sample["sample_main_id_sha256"], "Work A cohort fingerprint mismatch")
    return people, bmi, dict(
        **checks, source=ADULT.as_posix(), source_sha256=sha256(path),
        sorted_main_seqn_sha256=main_fp, sorted_bmi_seqn_sha256=id_fingerprint([i for i, _, _ in bmi]),
        bmi_variable=BMI, bmi_unit="kg/m^2", bmi_inclusion_flow=bmi_flow, bmi_exclusions=exclusions,
        main_sleep_missing_n=0, main_phq_missing_n=0, bmi_missing_n=0, count_weight_variable=None,
        bmi_weight_variable=WEIGHT, valid_bmi_weights_n=len(bmi),
        bmi_only_n=len(bmi)-overlap, main_only_n=len(people)-overlap, work_a_match=match,
    )
