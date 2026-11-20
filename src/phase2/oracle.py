"""Independent real-data verification using original XPTs and Decimal set arithmetic.

Nothing imports the production reader, probability functions, or report generator.
Prepared differences are verified against whole/half minutes from original clocks.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import operator
import re
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

import pyreadstat

PREPARED = Path("data/processed/local_20261103T142809_850028Z/nhanes_prepared_adult18.csv.gz")
ITEMS = ("DPQ010", "DPQ020", "DPQ030", "DPQ040", "DPQ050",
         "DPQ060", "DPQ070", "DPQ080", "DPQ090")
CLOCKS = ("SLQ300", "SLQ310", "SLQ320", "SLQ330")


def verify(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(f"Independent oracle: {detail}")


def compare(got: str, expected: int | Decimal | None, field: str, mass: bool = False) -> None:
    """Probabilities use absolute error; weight sums use a relative tolerance."""
    if expected is None:
        verify(got == "NA", f"{field}: undefined expected, got {got!r}")
        return
    tolerance = abs(expected) * Decimal("1e-13") if mass else Decimal("1e-10")
    if isinstance(expected, int):
        tolerance = 0
    verify(abs(Decimal(got) - expected) <= tolerance, f"{field}: {got} != {expected}")


def csv_records(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def xpt_records(root: Path) -> tuple[dict, dict]:
    data = {}
    sizes = {}
    for component in ("DEMO", "DPQ", "SLQ", "OCQ", "BMX"):
        frame, _ = pyreadstat.read_xport(str(root / "data" / "raw" / f"{component}_L.xpt"),
                                        encoding="WINDOWS-1252")
        ids = frame["SEQN"]
        verify(ids.notna().all() and (ids > 0).all() and (ids % 1 == 0).all(),
               f"{component}_L invalid respondent identifier")
        frame["SEQN"] = ids.astype("int64")
        data[component] = frame.set_index("SEQN", verify_integrity=True).to_dict(orient="index")
        sizes[component] = list(frame.shape)
    return data, sizes


def clock_minutes(clock) -> int | None:
    if isinstance(clock, str) and re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", clock):
        return 60 * int(clock[:2]) + int(clock[3:])
    return None


def raw_domain(raw: dict) -> tuple[dict, list[int]]:
    """Reconstruct phase-one inclusion and score/timing units from source records."""
    adults = {int(i): d for i, d in raw["DEMO"].items() if 18 <= d["RIDAGEYR"] <= 80}
    demographics = {i: d for i, d in adults.items() if d["RIAGENDR"] in (1, 2)}
    mec = {i: d for i, d in demographics.items() if d["WTMEC2YR"] > 0}
    design = {i: d for i, d in mec.items() if d["SDMVSTRA"] > 0
              and d["SDMVSTRA"] % 1 == 0 and d["SDMVPSU"] in (1, 2)}
    scores = {}
    for i in design.keys() & raw["DPQ"].keys():
        items = [raw["DPQ"][i][name] for name in ITEMS]
        if all(v in (0, 1, 2, 3) for v in items):
            scores[i] = int(sum(items))
    complete_clocks = {}
    for i in scores.keys() & raw["SLQ"].keys():
        clocks = tuple(clock_minutes(raw["SLQ"][i][name]) for name in CLOCKS)
        if None not in clocks:
            complete_clocks[i] = clocks

    cohort = {}
    for i, (b1, w1, b2, w2) in complete_clocks.items():
        elapsed1, elapsed2 = (w1 - b1) % 1440, (w2 - b2) % 1440
        if not elapsed1 or not elapsed2:
            continue
        difference_half_minutes = abs((2 * b2 + elapsed2 - 2 * b1 - elapsed1) % 2880)
        midpoint = min(difference_half_minutes, 2880 - difference_half_minutes)
        cohort[i] = (scores[i], midpoint, elapsed2 - elapsed1, design[i])
    return cohort, list(map(len, (raw["DEMO"], adults, demographics, mec, design, scores,
                                  complete_clocks, cohort)))


def verified_weights(root: Path, cohort: dict) -> dict[int, Decimal]:
    weights = {}
    with gzip.open(root / PREPARED, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seqn = int(Decimal(row["SEQN"]))
            verify((row["sample_main"] == "True") == (seqn in cohort), f"SEQN {seqn} inclusion")
            if seqn not in cohort:
                continue
            score, midpoint, duration, demo = cohort[seqn]
            verify(Decimal(row["phq9"]) == score, f"SEQN {seqn} PHQ from DPQ_L")
            verify(abs(Decimal(row["midpoint_diff_abs_h"]) * 120 - midpoint) < Decimal("1e-8")
                   and abs(Decimal(row["duration_diff_clock_h"]) * 60 - duration) < Decimal("1e-8"),
                   f"SEQN {seqn} sleep differences from SLQ_L")
            verify((row["midpoint_antipodal"] == "True") == (midpoint == 1440),
                   f"SEQN {seqn} antipodal flag")
            verify(all(float(row[key]) == demo[key] for key in
                       ("SDMVSTRA", "SDMVPSU", "WTMEC2YR", "RIAGENDR", "RIDAGEYR", "RIDSTATR")),
                   f"SEQN {seqn} DEMO_L fields")
            weights[seqn] = Decimal(row["WTMEC2YR"])
    verify(set(weights) == set(cohort), "prepared membership")
    return weights


def evaluate(report: Path, root: Path) -> dict:
    """Check saved outputs against set intersections and independently reconstructed rows."""
    with localcontext() as ctx:
        ctx.prec = 42
        return _evaluate(report, root)


def _evaluate(report: Path, root: Path) -> dict:
    raw, sizes = xpt_records(root)
    cohort, flow = raw_domain(raw)
    domain = set(cohort)
    a = {i for i, record in cohort.items() if record[0] >= 10}
    b = {i for i, record in cohort.items() if record[1] >= 120}
    c = {i for i, record in cohort.items() if abs(record[2]) >= 60}
    tie = {i for i, record in cohort.items() if record[1] == 1440}
    weights = verified_weights(root, cohort)
    audit = json.loads((report / "sample_audit.json").read_text(encoding="utf-8"))
    id_hash = hashlib.sha256(b"".join(str(i).encode("ascii") + b"\n" for i in sorted(domain))).hexdigest()
    verify(id_hash == audit["sample_main_id_sha256"], "sample ID fingerprint")
    verify(flow == [r["remaining_n"] for r in audit["sample_flow"]], "exclusion flow from raw inputs")
    verify(audit["strata_n"] == len({r[3]["SDMVSTRA"] for r in cohort.values()}), "strata count")
    design_counts = Counter((r[3]["SDMVSTRA"], r[3]["SDMVPSU"]) for r in cohort.values())
    verify(design_counts == {(r["SDMVSTRA"], r["SDMVPSU"]): r["n"]
                             for r in audit["stratum_psu_counts"]}, "design cell counts")

    anchors = dict(sample_main_n=len(domain), A_phq9_ge10=len(a), B_abs_midpoint_ge1h=len(b),
                   C_abs_duration_ge1h=len(c), A_intersect_B=len(a & b), A_intersect_C=len(a & c),
                   B_exact_1h=sum(r[1] == 120 for r in cohort.values()),
                   C_exact_1h=sum(abs(r[2]) == 60 for r in cohort.values()),
                   midpoint_antipodal=len(tie), all_adult18_rows=flow[1],
                   all_adult18_columns=audit["adult_input"]["columns"],
                   processed_adult18_sha256=audit["adult_input"]["sha256"],
                   main_sex_codes={str(s): sum(r[3]["RIAGENDR"] == s for r in cohort.values())
                                   for s in (1, 2)})
    expected = json.loads((root / "docs/phase2/spec/EXPECTED_BASELINE_ANCHORS.json").read_text(encoding="utf-8"))
    verify(all(expected[k] == v for k, v in anchors.items()), f"baseline anchors {anchors}")

    def mass(ids, perspective):
        return sum((weights[i] for i in ids), Decimal(0)) if perspective == "weighted" else len(ids)

    compare(str(audit["weight_sum"]), mass(domain, "weighted"), "cohort weight total", mass=True)

    def p(event, condition, perspective):
        denom = mass(condition, perspective)
        return Decimal(mass(event & condition, perspective)) / denom if denom else None

    pair_sets = {"A-B": b, "A-C": c}
    symbols = {"A-B": "B", "A-C": "C"}

    def sets(pair):
        d, sym = pair_sets[pair], symbols[pair]
        return {"A": a, "!A": domain - a, sym: d, "!" + sym: domain - d}

    tables = csv_records(report / "contingency_tables.csv")
    verify(len({(r["pair"], r["A"], r["sleep_event"]) for r in tables}) == len(tables) == 18,
           "contingency inventory")
    for row in tables:
        d = pair_sets[row["pair"]]
        in_a = {"1": a, "0": domain - a, "all": domain}[row["A"]]
        in_d = {"1": d, "0": domain - d, "all": domain}[row["sleep_event"]]
        compare(row["raw_count"], len(in_a & in_d), "contingency count")
        compare(row["weighted_mass"], mass(in_a & in_d, "weighted"), "contingency weight", mass=True)
        verify(row["cohort_seqn_sha256"] == id_hash and int(row["sample_n"]) == len(domain),
               "contingency membership")

    probabilities = csv_records(report / "probabilities.csv")
    verify(len({(r["pair"], r["perspective"], r["definition"]) for r in probabilities})
           == len(probabilities) == 68, "probabilities inventory")
    for row in probabilities:
        notation, perspective = row["definition"][2:-1], row["perspective"]
        events, condition = sets(row["pair"]), domain
        if "|" in notation:
            event, condition_name = notation.split("|")
            numerator_set, condition = events[event], events[condition_name]
            verify(row["conditioning_event"] == condition_name, "conditional metadata")
        elif notation.startswith("!("):
            numerator_set = domain - (a & pair_sets[row["pair"]])
        elif "&" in notation:
            left, right = notation.split("&")
            numerator_set = events[left] & events[right]
        else:
            numerator_set = events[notation]
        probability = p(numerator_set, condition, perspective)
        for key, value in (("numerator", mass(numerator_set & condition, perspective)),
                           ("denominator", mass(condition, perspective)), ("probability", probability)):
            compare(row[key], value, f"{row['definition']} {key}", mass=key != "probability")
        verify(row["status"] == ("defined" if probability is not None else "undefined")
               and row["cohort_seqn_sha256"] == id_hash and int(row["sample_n"]) == len(domain),
               "probability metadata")

    for filename in ("bayes_verification.csv", "independence_diagnostics.csv"):
        diagnostics = csv_records(report / filename)
        verify(len({(r["pair"], r["perspective"]) for r in diagnostics}) == len(diagnostics) == 4,
               filename + " inventory")
        for row in diagnostics:
            d, perspective = pair_sets[row["pair"]], row["perspective"]
            pa, pd, pj, pad = (p(a, domain, perspective), p(d, domain, perspective),
                              p(a & d, domain, perspective), p(a, d, perspective))
            values = dict(p_A=pa, p_sleep=pd)
            if filename.startswith("bayes"):
                pda, pdna = p(d, a, perspective), p(d, domain - a, perspective)
                values.update(p_sleep_given_A=pda, p_sleep_given_not_A=pdna, direct=pad,
                              reconstructed=pad, difference=0, p_sleep_total_probability=pd,
                              sleep_total_error=0, p_A_total_probability=pa, a_total_error=0)
                verify(row["status"] == "defined", "Bayes status")
            else:
                values.update(p_joint=pj, p_product=pa * pd, joint_minus_product=pj - pa * pd,
                              p_A_given_sleep=pad, conditional_minus_marginal=pad - pa)
            for key, value in values.items():
                compare(row[key], Decimal(value), f"{filename} {key}")

    subgroups = csv_records(report / "subgroup_probabilities.csv")
    ranges = {"18-39": range(18, 40), "40-59": range(40, 60), "60-79": range(60, 80), "80+": range(80, 81)}
    observed_groups = {(r["group_variable"], r["level"]) for r in subgroups}
    verify(observed_groups == {("RIAGENDR", "1"), ("RIAGENDR", "2")}
           | {("RIDAGEYR", group) for group in ranges} and len(subgroups) == 6, "subgroup coverage")
    for row in subgroups:
        level = row["level"]
        members = {
            i for i, r in cohort.items()
            if (r[3]["RIAGENDR"] == int(level) if row["group_variable"] == "RIAGENDR"
                else r[3]["RIDAGEYR"] in ranges[level])
        }
        for key, value in dict(n=len(members), a_n=len(a & members), p_raw=p(a, members, "raw"),
                               p_weighted=p(a, members, "weighted"), weight_sum=mass(members, "weighted"),
                               a_weight=mass(a & members, "weighted")).items():
            compare(row[key], value, f"subgroup {level} {key}", mass=key.endswith("weight") or key == "weight_sum")

    sensitivity = []
    for name in ("threshold_sensitivity.csv", "antipodal_sensitivity.csv"):
        rows = csv_records(report / name)
        sensitivity.extend(rows)
        members = domain if name.startswith("threshold") else domain - tie
        excluded = len(domain - members)
        expected_scope = "main" if name.startswith("threshold") else "omit_antipodal"
        scenario_hash = hashlib.sha256(b"".join(f"{i}\n".encode("ascii") for i in sorted(members))).hexdigest()
        verify(len({(r["pair"], r["op"], r["threshold_h"], r["perspective"]) for r in rows})
               == len(rows) == 16, f"{name} inventory")
        for row in rows:
            verify(row["cohort_seqn_sha256"] == scenario_hash and row["scope"] == expected_scope,
                   f"{name} cohort metadata")
            timing = row["pair"] == "A-B"
            ticks = 120 if timing else 60
            cutoff = Decimal(row["threshold_h"]) * ticks
            op, perspective = row["op"], row["perspective"]
            test = {">=": operator.ge, ">": operator.gt}[op]
            verify((op, cutoff / ticks) in {(">=", Decimal("0.5")), (">=", 1), (">", 1), (">=", 2)},
                   "unexpected threshold")
            observed = {i: abs(cohort[i][1 if timing else 2]) for i in members}
            event = {i for i, v in observed.items() if test(v, cutoff)}
            edge = {i for i, v in observed.items() if v == cutoff}
            rest = members - event
            values = dict(sample_n=len(members), excluded_antipodal_n=excluded, event_n=len(event),
                          joint_n=len(event & a), exact_boundary_n=len(edge), exact_boundary_a_n=len(edge & a),
                          p_event=p(event, members, perspective), p_A_given_event=p(a, event, perspective),
                          p_A_given_complement=p(a, rest, perspective), denominator=mass(members, perspective),
                          event_mass=mass(event, perspective), joint_mass=mass(event & a, perspective),
                          complement_mass=mass(rest, perspective), a_in_complement_mass=mass(rest & a, perspective))
            for key, value in values.items():
                compare(row[key], value, f"{name} {row['pair']} {key}",
                        mass=key.endswith("mass") or key == "denominator")

    with gzip.open(report / "derived_events.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        derived = list(csv.DictReader(stream))
    verify(len(derived) == len(domain) and {int(r["SEQN"]) for r in derived} == domain,
           "derived records preserve unique membership")
    for row in derived:
        i = int(row["SEQN"])
        score, midpoint, duration, demo = cohort[i]
        verify([row[e] for e in ("A", "B", "C")] == [str(i in ids) for ids in (a, b, c)]
               and int(row["phq9"]) == score and row["midpoint_antipodal"] == str(i in tie),
               f"derived events for {i}")
        observed_age_group = next(g for g, ages in ranges.items() if demo["RIDAGEYR"] in ages)
        verify(row["sample_main"] == "True" and int(row["phq9_n_valid"]) == 9
               and row["age_group"] == observed_age_group and int(row["RIAGENDR"]) == demo["RIAGENDR"],
               f"derived sample and subgroup fields for {i}")
        verify(int(row["SDMVSTRA"]) == demo["SDMVSTRA"] and int(row["SDMVPSU"]) == demo["SDMVPSU"]
               and float(row["WTMEC2YR"]) == demo["WTMEC2YR"]
               and abs(Decimal(row["midpoint_diff_abs_h"]) * 120 - midpoint) < Decimal("1e-8")
               and abs(Decimal(row["duration_diff_clock_h"]) * 60 - duration) < Decimal("1e-8"),
               f"derived numeric provenance for {i}")

    return dict(status="PASS", anchors=anchors, source_xpt_shapes=sizes, sample_flow_remaining=flow,
                method="raw DEMO_L/DPQ_L/SLQ_L; integer-minute clocks and Decimal set arithmetic",
                sample_id_sha256=id_hash, cell_and_margin_rows=len(tables), probability_rows=len(probabilities),
                diagnostic_rows=8, subgroup_rows=len(subgroups), sensitivity_rows=len(sensitivity),
                derived_person_rows=len(derived))
