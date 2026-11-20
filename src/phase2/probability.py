"""Empirical measures for two binary events and prespecified sensitivities."""
from __future__ import annotations

import itertools
import math
import operator
from dataclasses import dataclass

from .inputs import Person, id_fingerprint, require

WEIGHT = "WTMEC2YR"
PERSPECTIVES = ("raw", "weighted")
PAIRS = ("B", "C")
THRESHOLDS = ((">=", 0.5), (">=", 1.0), (">", 1.0), (">=", 2.0))
TOLERANCE = 1e-10
CELLS = tuple(itertools.product((1, 0), repeat=2))
AGES = ("18-39", "40-59", "60-79", "80+")
Mass = int | float


def ratio(numerator: Mass, denominator: Mass) -> float | None:
    """An empty conditioning event has undefined probability."""
    return numerator / denominator if denominator else None


def state(value: float | None) -> str:
    return "undefined" if value is None else "defined"


def exposure(person: Person, event: str) -> float:
    if event == "B":
        return person.midpoint
    if event == "C":
        return abs(person.duration_signed)
    raise ValueError(f"Unknown sleep event {event}")


def threshold_hit(value: float, op: str, cutoff: float) -> bool:
    """Compare the stored phase-one difference, including exact serialized ties."""
    return {">=": operator.ge, ">": operator.gt}[op](value, cutoff)


@dataclass(frozen=True)
class Table:
    """Cell order is (A & D, A & !D, !A & D, !A & !D)."""

    event: str
    counts: tuple[int, ...]
    weights: tuple[float, ...]
    cohort_hash: str
    weight_total: float

    @property
    def n(self) -> int:
        return sum(self.counts)

    def mass(self, perspective: str, a: int | None = None, d: int | None = None) -> Mass:
        values = {"raw": self.counts, "weighted": self.weights}[perspective]
        if perspective == "weighted" and a is None and d is None:
            return self.weight_total
        selected = [v for (i, j), v in zip(CELLS, values)
                    if (a is None or a == i) and (d is None or d == j)]
        return sum(selected) if perspective == "raw" else math.fsum(selected)


def contingency(people: list[Person], event: str, op: str = ">=", cutoff: float = 1.0) -> Table:
    counts = dict.fromkeys(CELLS, 0)
    weights = {cell: [] for cell in CELLS}
    for person in people:
        key = (int(person.a), int(threshold_hit(exposure(person, event), op, cutoff)))
        counts[key] += 1
        weights[key].append(person.weight)
    return Table(event, tuple(counts.values()), tuple(map(math.fsum, weights.values())),
                 id_fingerprint([p.seqn for p in people]), math.fsum(p.weight for p in people))


def table_rows(table: Table) -> list[dict]:
    return [{"pair": f"A-{table.event}", "row_kind": kind,
             "A": "all" if a is None else a, "sleep_event": "all" if d is None else d,
             "raw_count": table.mass("raw", a, d), "weighted_mass": table.mass("weighted", a, d),
             "sample_n": table.n, "cohort_seqn_sha256": table.cohort_hash,
             "weight_variable": WEIGHT}
            for kind, cells in (("cell", CELLS), ("margin", ((1, None), (0, None), (None, 1), (None, 0))),
                                ("total", ((None, None),))) for a, d in cells]


def probabilities(table: Table, perspective: str) -> list[dict]:
    event = table.event
    rows = []

    def add(kind, label, numerator, denominator, condition=""):
        p = ratio(numerator, denominator)
        rows.append(dict(pair=f"A-{event}", perspective=perspective, kind=kind,
                         definition=label, conditioning_event=condition, numerator=numerator,
                         denominator=denominator, probability=p, status=state(p),
                         weight_variable=WEIGHT if perspective == "weighted" else "",
                         sample_n=table.n, cohort_seqn_sha256=table.cohort_hash))

    def mass(a=None, d=None):
        return table.mass(perspective, a, d)

    total = mass()
    for a, a_name in ((1, "A"), (0, "!A")):
        add("marginal" if a else "complement", f"P({a_name})", mass(a=a), total)
    for d, d_name in ((1, event), (0, f"!{event}")):
        add("marginal" if d else "complement", f"P({d_name})", mass(d=d), total)
    for a, d in CELLS:
        a_name, d_name = ("A" if a else "!A"), (event if d else f"!{event}")
        joint = mass(a, d)
        add("joint", f"P({a_name}&{d_name})", joint, total)
        add("conditional", f"P({a_name}|{d_name})", joint, mass(d=d), d_name)
        add("conditional", f"P({d_name}|{a_name})", joint, mass(a=a), a_name)
    complement = math.fsum(mass(a, d) for a, d in CELLS if (a, d) != (1, 1))
    add("complement", f"P(!(A&{event}))",
        int(complement) if perspective == "raw" else complement, total)
    return rows


def identity_rows(table: Table, perspective: str) -> tuple[dict, dict]:
    """Bayes and total probability with explicit zero-mass branch handling."""
    def m(a=None, d=None):
        return table.mass(perspective, a, d)

    total = m()
    p_a = ratio(m(a=1), total)
    p_d = ratio(m(d=1), total)
    joint = ratio(m(1, 1), total)
    a_given_d = ratio(m(1, 1), m(d=1))
    d_given_a = ratio(m(1, 1), m(a=1))
    d_given_not_a = ratio(m(0, 1), m(a=0))

    def mixture(axis: str) -> float | None:
        if not total:
            return None
        parts = []
        for k in (1, 0):
            marginal = m(a=k) if axis == "A" else m(d=k)
            joint_mass = m(a=k, d=1) if axis == "A" else m(a=1, d=k)
            if marginal:                                                                    
                parts.append((joint_mass / marginal) * (marginal / total))
        return math.fsum(parts)

    total_d, total_a = mixture("A"), mixture(table.event)
    bayes = d_given_a * p_a / p_d if d_given_a is not None and p_d else None
    product = p_a * p_d if total else None

    def difference(left, right):
        return left - right if left is not None and right is not None else None

    common = dict(pair=f"A-{table.event}", perspective=perspective, sample_n=table.n,
                  total_mass=total, weight_variable=WEIGHT if perspective == "weighted" else "")
    bayes_row = dict(**common, conditioning_event=table.event, a_mass=m(a=1), sleep_mass=m(d=1),
                     joint_mass=m(1, 1), p_A=p_a, p_sleep=p_d,
                     p_sleep_given_A=d_given_a, p_sleep_given_not_A=d_given_not_a,
                     direct=a_given_d, reconstructed=bayes,
                     difference=difference(a_given_d, bayes), status=state(bayes),
                     p_sleep_total_probability=total_d, sleep_total_error=difference(p_d, total_d),
                     p_A_total_probability=total_a, a_total_error=difference(p_a, total_a))
    independence = dict(**common, p_A=p_a, p_sleep=p_d, p_joint=joint, p_product=product,
                        joint_minus_product=difference(joint, product), p_A_given_sleep=a_given_d,
                        conditional_minus_marginal=difference(a_given_d, p_a),
                        scope="descriptive_empirical_identity")
    return bayes_row, independence


def group_rows(people: list[Person]) -> list[dict]:
    sex_groups = [(1, "Male"), (2, "Female")]
    groups = [("RIAGENDR", code, label, [p for p in people if p.sex == code])
              for code, label in sex_groups]
    groups += [("RIDAGEYR", label, label, [p for p in people if p.age_group == label])
               for label in AGES]
    rows = []
    for variable, level, label, members in groups:
        n = len(members)
        a_n = sum(p.a for p in members)
        weight = math.fsum(p.weight for p in members)
        a_weight = math.fsum(p.weight for p in members if p.a)
        rows.append(dict(group_variable=variable, level=level, label=label,
                         n=n, a_n=a_n, p_raw=ratio(a_n, n), weight_sum=weight, a_weight=a_weight,
                         p_weighted=ratio(a_weight, weight), status="defined" if n else "undefined",
                         weight_variable=WEIGHT, sample_scope="sample_main=True"))
    return rows


def sensitivity_rows(people: list[Person], exclude_antipodal: bool) -> list[dict]:
    chosen = [p for p in people if not p.antipodal] if exclude_antipodal else people
    rows = []
    for event, (op, cutoff) in itertools.product(PAIRS, THRESHOLDS):
        t = contingency(chosen, event, op, cutoff)
        on_boundary = [p for p in chosen if exposure(p, event) == cutoff]
        for perspective in PERSPECTIVES:
            total = t.mass(perspective)
            positive = t.mass(perspective, d=1)
            negative = t.mass(perspective, d=0)
            joint = t.mass(perspective, 1, 1)
            other = t.mass(perspective, 1, 0)
            has_event, no_event = ratio(joint, positive), ratio(other, negative)
            rows.append(dict(pair=f"A-{event}", scope="omit_antipodal" if exclude_antipodal else "main",
                             excluded_antipodal_n=len(people) - len(chosen), op=op, threshold_h=cutoff,
                             perspective=perspective, sample_n=t.n, denominator=total,
                             event_n=t.mass("raw", d=1), joint_n=t.mass("raw", 1, 1),
                             exact_boundary_n=len(on_boundary), exact_boundary_a_n=sum(p.a for p in on_boundary),
                             event_mass=positive, joint_mass=joint, complement_mass=negative,
                             a_in_complement_mass=other, p_event=ratio(positive, total),
                             p_A_given_event=has_event, p_A_given_complement=no_event,
                             event_condition_status=state(has_event), complement_condition_status=state(no_event),
                             weight_variable=WEIGHT if perspective == "weighted" else "",
                             cohort_seqn_sha256=t.cohort_hash))
    return rows


def check_tables(people: list[Person], tables: list[Table], probabilities_by_pair: list[dict],
                 bayes: list[dict], audit: dict) -> list[dict]:
    """Internal consistency. The cross-check from the raw releases is separate."""
    cohort = audit["sample_main_id_sha256"]
    require(all(t.cohort_hash == cohort and t.n == len(people) for t in tables),
            "Pair membership or denominator mismatch")
    require(len({t.mass("raw", a=1) for t in tables}) == 1
            and math.isclose(tables[0].mass("weighted", a=1), tables[1].mass("weighted", a=1),
                             rel_tol=1e-14), "Inconsistent A marginal")
    for t in tables:
        require(math.isclose(t.mass("weighted"), audit["weight_sum"], rel_tol=1e-14),
                f"Wrong weighted denominator for A-{t.event}")
        for perspective in PERSPECTIVES:
            subset = [p for p in probabilities_by_pair
                      if p["pair"] == f"A-{t.event}" and p["perspective"] == perspective]
            joints = [p["probability"] for p in subset if p["kind"] == "joint"]
            require(len(joints) == 4 and abs(math.fsum(joints) - 1) < TOLERANCE
                    and all(p["probability"] is None or 0 <= p["probability"] <= 1 for p in subset),
                    "Cell probabilities or range check failed")
    errors = [abs(r[key]) for r in bayes for key in ("difference", "sleep_total_error", "a_total_error")]
    require(max(errors) < TOLERANCE, "Bayes or law of total probability discrepancy")
    return [
        dict(id="G1-SHARED-DOMAIN", status="PASS", sample_n=len(people), cohort_seqn_sha256=cohort,
             evidence="contingency_tables.csv; sample_audit.json"),
        dict(id="G2-IDENTITIES", status="PASS", max_absolute_error=max(errors), tolerance=TOLERANCE,
             evidence="probabilities.csv; bayes_verification.csv"),
    ]
