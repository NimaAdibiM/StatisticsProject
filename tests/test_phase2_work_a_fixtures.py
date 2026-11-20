"""Small handwritten fixtures test parsing, exact boundaries and probabilities."""
from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase2.inputs import (ADULT, ITEMS, LOCK_PATH, REQUIRED, Person, parse_person,
                           read_table, select_main, sha256)
from phase2.probability import (contingency, group_rows, identity_rows, probabilities,
                                sensitivity_rows, table_rows, threshold_hit)
from phase2.work_a import REPORTS, atomic_latest, run, write_csv_rows


def row_fixture():
    return dict.fromkeys(REQUIRED, "False") | dict(
        SEQN="501", sample_main="True", adult18="True",
        **{name: "2" for name in ITEMS}, phq9="18.0", phq9_n_valid="9",
        midpoint_diff_abs_h="1.0", duration_diff_clock_h="-1.0",
        midpoint_antipodal="False", WTMEC2YR="2.5", RIDSTATR="2.0",
        SDMVSTRA="8", SDMVPSU="1", RIDAGEYR="80", RIAGENDR="2",
        clock_complete="True", clock_unambiguous="True",
    )


def write_fixture(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def people_fixture():
                                                                 
    values = [(1, 10, 1.0, -1.0, False, 2, 1, 1, "18-39", 1),
              (2, 27, 0.5, -2.0, False, 3, 1, 1, "40-59", 2),
              (3, 9, 12.0, 0.25, True, 5, 1, 2, "60-79", 1),
              (4, 0, 0.0, -0.5, False, 7, 1, 2, "80+", 2)]
    return [Person(*spec) for spec in values]


class InputTests(unittest.TestCase):
    def test_strict_bool_and_scope(self):
        accepted = row_fixture()
        outside = row_fixture() | {"sample_main": "False", "phq9": "NA"}
        self.assertEqual([p.seqn for p in select_main({501: accepted, 502: outside})], [501])
        for broken in ("TRUEISH", "", "0.5", "0", "true"):
            with self.subTest(broken=broken):
                with self.assertRaisesRegex(ValueError, "sample_main"):
                    select_main({501: row_fixture() | {"sample_main": broken}})

    def test_duplicate_seqn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv.gz"
            write_fixture(path, [row_fixture(), row_fixture() | {"SEQN": "501.0"}])
            with self.assertRaisesRegex(ValueError, "duplicate SEQN"):
                read_table(path)

    def test_missing_csv_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv.gz"
            row = row_fixture()
            del row["DPQ030"]
            write_fixture(path, [row])
            with self.assertRaisesRegex(ValueError, "missing required fields"):
                read_table(path)

    def test_weight_invalid(self):
        for weight in ("-1", "0", "inf", "-inf", "NaN", "NA"):
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(ValueError, "MEC"):
                    parse_person(501, row_fixture() | {"WTMEC2YR": weight})

    def test_phq_each_missing_and_invalid(self):
        for field in ITEMS:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    parse_person(501, row_fixture() | {field: "NA"})
        for field, value in (("phq9", "28"), ("phq9", "-1"), ("phq9", "10.5"), ("phq9", "19"),
                             ("phq9_n_valid", "8"), ("DPQ030", "7")):
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, "PHQ|phq9"):
                    parse_person(501, row_fixture() | {field: value})

    def test_event_missing_and_tie(self):
        for field in ("midpoint_diff_abs_h", "duration_diff_clock_h"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    parse_person(501, row_fixture() | {field: "NA"})
        with self.assertRaisesRegex(ValueError, "inconsistent midpoint tie"):
            parse_person(501, row_fixture() | {"midpoint_diff_abs_h": "12"})
        person = parse_person(501, row_fixture() | {"midpoint_diff_abs_h": "12",
                                                     "midpoint_antipodal": "True"})
        self.assertTrue(person.antipodal)
        self.assertEqual(person.age_group, "80+")

    def test_finite_weights_and_design_codes(self):
        for field, value in (("RIAGENDR", "3"), ("SDMVPSU", "0"), ("SDMVSTRA", "1.25"),
                             ("RIDSTATR", "1"), ("RIDAGEYR", "81")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    parse_person(501, row_fixture() | {field: value})


class ProbabilityTests(unittest.TestCase):
    def test_hand_probabilities(self):
        for event, expected in (("B", ((1, 1, 1, 1), (2, 3, 5, 7))),
                                ("C", ((2, 0, 0, 2), (5, 0, 0, 12)))):
            with self.subTest(event=event):
                t = contingency(people_fixture(), event)
                self.assertEqual((t.counts, t.weights), expected)
        t = contingency(people_fixture(), "B")
        raw = {p["definition"]: p for p in probabilities(t, "raw")}
        weighted = {p["definition"]: p for p in probabilities(t, "weighted")}
        self.assertEqual((raw["P(A&B)"]["numerator"], raw["P(A&B)"]["denominator"]), (1, 4))
        self.assertEqual((raw["P(!B|A)"]["probability"], raw["P(!(A&B))"]["probability"]), (0.5, 0.75))
        self.assertEqual(weighted["P(A|B)"]["denominator"], 7)
        self.assertEqual(weighted["P(A|B)"]["probability"], 2 / 7)
        self.assertEqual(weighted["P(B|A)"]["denominator"], 5)
        self.assertEqual(weighted["P(B|A)"]["probability"], 2 / 5)
        self.assertEqual(weighted["P(A|!B)"]["probability"], 3 / 10)
        self.assertEqual(weighted["P(A)"]["probability"], 5 / 17)
        self.assertEqual(sum(p["probability"] for p in weighted.values() if p["kind"] == "joint"), 1)
        total = next(r for r in table_rows(t) if r["row_kind"] == "total")
        self.assertEqual((total["raw_count"], total["weighted_mass"]), (4, 17))

    def test_independence_and_bayes(self):
        t = contingency(people_fixture(), "B")
        bayes, diagnostics = identity_rows(t, "raw")
        self.assertEqual(bayes["direct"], 0.5)
        self.assertEqual(bayes["reconstructed"], 0.5)
        self.assertEqual(diagnostics["joint_minus_product"], 0)
        bayes, diagnostics = identity_rows(t, "weighted")
        self.assertAlmostEqual(bayes["direct"], 2 / 7)
        self.assertAlmostEqual(bayes["reconstructed"], 2 / 7)
        self.assertAlmostEqual(bayes["p_A_total_probability"], 5 / 17)
        self.assertAlmostEqual(bayes["p_sleep_total_probability"], 7 / 17)
        self.assertAlmostEqual(diagnostics["joint_minus_product"], -1 / 289)

    def test_undefined_denom(self):
        t = contingency([people_fixture()[1]], "B")
        for mode in ("raw", "weighted"):
            with self.subTest(mode=mode):
                lookup = {r["definition"]: r for r in probabilities(t, mode)}
                absent = lookup["P(A|B)"]
                self.assertEqual((absent["probability"], absent["denominator"], absent["status"]),
                                 (None, 0, "undefined"))
                self.assertEqual(lookup["P(A|!B)"]["probability"], 1)
                buf = io.StringIO()
                write_csv_rows(buf, [absent])
                buf.seek(0)
                persisted = next(csv.DictReader(buf))
                self.assertEqual((persisted["probability"], persisted["status"]), ("NA", "undefined"))
                bayes, _ = identity_rows(t, mode)
                self.assertEqual((bayes["direct"], bayes["reconstructed"], bayes["status"]),
                                 (None, None, "undefined"))
                self.assertEqual((bayes["p_sleep_total_probability"], bayes["p_A_total_probability"]), (0, 1))

    def test_bayes_missing_a_branch(self):
        t = contingency([people_fixture()[2]], "B")
        b, _ = identity_rows(t, "raw")
        self.assertEqual((b["direct"], b["reconstructed"], b["p_sleep_total_probability"]), (0, None, 1))
        self.assertEqual(b["status"], "undefined")

    def test_threshold_boundary_and_antipodal(self):
        for cutoff in (0.5, 1.0, 2.0):
            self.assertTrue(threshold_hit(cutoff, ">=", cutoff))
            self.assertFalse(threshold_hit(cutoff, ">", cutoff))
            self.assertFalse(threshold_hit(cutoff - 1e-12, ">=", cutoff))
        results = sensitivity_rows(people_fixture(), False)
        no_tie = sensitivity_rows(people_fixture(), True)
        self.assertEqual(len(results), 16)
        main_b_ge, main_b_gt, main_c_ge = [results[i] for i in (2, 4, 10)]
        self.assertEqual((main_b_ge["event_n"], main_b_gt["event_n"], main_c_ge["event_n"]), (2, 1, 2))
        self.assertEqual((main_b_ge["exact_boundary_n"], main_b_gt["exact_boundary_n"]), (1, 1))
        self.assertEqual((no_tie[2]["sample_n"], no_tie[2]["event_n"], no_tie[10]["event_n"]), (3, 1, 2))
        self.assertEqual(no_tie[2]["excluded_antipodal_n"], 1)
        self.assertNotEqual(main_b_ge["cohort_seqn_sha256"], no_tie[2]["cohort_seqn_sha256"])

    def test_group_denominators(self):
        groups = group_rows(people_fixture())
        self.assertEqual([(g["level"], g["n"], g["a_n"]) for g in groups],
                         [(1, 2, 1), (2, 2, 1), ("18-39", 1, 1), ("40-59", 1, 1), ("60-79", 1, 0), ("80+", 1, 0)])
        self.assertEqual((groups[0]["a_weight"], groups[0]["weight_sum"], groups[0]["p_weighted"]),
                         (2, 7, 2 / 7))
        empty = group_rows(people_fixture()[:1])[1]
        self.assertEqual((empty["p_raw"], empty["p_weighted"], empty["status"]), (None, None, "undefined"))


class PublicationTests(unittest.TestCase):
    def test_hash_rejects_same_named_file_before_calculation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [ADULT.as_posix(), ADULT.with_name("other.csv.gz").as_posix()]
            paths += [f"src/fixture{i}.py" for i in range(46)]
            paths += [f"data/raw/fixture{i}.xpt" for i in range(5)]
            paths += [f"docs/part2/fixture{i}.md" for i in range(13)]
            paths += [f"reports/phase1/{i}/latest.json" for i in range(2)]
            entries = []
            for relative in paths:
                file = root / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"first")
                entries.append(dict(path=relative, bytes=5, sha256=sha256(file)))
            lock = root / LOCK_PATH
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_text(json.dumps({"files": entries}), encoding="utf-8")
            (root / ADULT).write_bytes(b"wrong")
            pointer = root / REPORTS / "latest.json"
            pointer.parent.mkdir(parents=True)
            pointer.write_text('{"previous": true}', encoding="utf-8")
            with patch("phase2.work_a.load_cohort") as compute:
                status, report = run(root, ["fixture-run"])
            compute.assert_not_called()
            self.assertEqual(status, 1)
            run_status = json.loads((report / "RUN_STATUS.json").read_text(encoding="utf-8"))
            self.assertEqual(run_status["status"], "FAIL")
            self.assertIn(ADULT.name, run_status["error"])
            self.assertEqual(pointer.read_text(encoding="utf-8"), '{"previous": true}')
            self.assertIn("BLOCKER", (report / "OPEN_QUESTIONS.md").read_text(encoding="utf-8"))
            self.assertFalse((report / "RUN_MANIFEST.json").exists())

    def test_atomic_pointer_preserves_previous_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.json"
            atomic_latest(path, {"run_id": "run1", "status": "SUCCESS"})
            with patch("phase2.work_a.os.replace", side_effect=OSError("fixture replace failure")):
                with self.assertRaises(OSError):
                    atomic_latest(path, {"run_id": "run2", "status": "SUCCESS"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["run_id"], "run1")
            self.assertEqual(list(path.parent.iterdir()), [path])
