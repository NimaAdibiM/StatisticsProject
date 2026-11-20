"""Work A CLI orchestration and run evidence."""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import platform
import shutil
import sys
import traceback
import unittest
import uuid
from datetime import datetime, timezone
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from . import oracle
from .inputs import ADULT, SPEC, baseline_integrity, load_cohort, require, sha256
from .presentation import DPI, FIGURES, make_figures, report_text, write_report
from .probability import (PAIRS, PERSPECTIVES, THRESHOLDS, check_tables, contingency,
                          group_rows, identity_rows, probabilities, sensitivity_rows, table_rows)

REPORTS = Path("reports/phase2/work_a")
FIGURES_DIR = Path("figures/phase2/work_a")
ANALYSIS_DOCS = ("METHODS_AND_DECISIONS_FA.md", "LIMITATIONS_FA.md", "OPEN_QUESTIONS.md")

OUTPUTS = {
    "event_definitions.json": "تعاریف A، B، C و X و دامنه",
    "sample_audit.json": "هش، عضویت، جریان حذف و طرح نمونه‌گیری",
    "derived_events.csv.gz": "دادهٔ رویداد در سطح فرد در ZIP کامل",
    "contingency_tables.csv": "خانه‌ها، حاشیه‌ها و جمع کل با شمارش و جرم وزن",
    "probabilities.csv": "احتمال‌های حاشیه‌ای، مشترک، مکمل و شرطی",
    "bayes_verification.csv": "طرفین اتحاد بیز و دو افراز قانون احتمال کل",
    "independence_diagnostics.csv": "اندازهٔ اختلاف هویت‌های استقلال",
    "subgroup_probabilities.csv": "احتمال A در گروه‌های سن و جنس ثبت‌شده",
    "threshold_sensitivity.csv": "چهار آستانه در دامنهٔ اصلی",
    "antipodal_sensitivity.csv": "چهار آستانه با حذف موارد فاصلهٔ ۱۲ ساعت",
    "COVERAGE_WORK_A.csv": "هفت الزام درس و مدرک هر الزام",
    "quality_checks.json": "وضعیت و مدرک دروازه‌های G0 تا G5",
    "independent_oracle.json": "بازشماری مستقل دادهٔ اصلی از XPT",
    "report_work_a.md": "گزارش فارسی قابل ویرایش",
    "report_work_a.html": "گزارش فارسی راست‌به‌چپ",
    "METHODS_AND_DECISIONS_FA.md": "روش‌ها و قراردادهای فنی",
    "LIMITATIONS_FA.md": "محدودیت‌های علمی و اجرایی",
    "OPEN_QUESTIONS.md": "موارد نیازمند بازبینی",
    "TEST_RESULTS.json": "نتایج آزمون اجراشده با شناسهٔ آزمون",
    "TEST_LOG.txt": "لاگ کامل آزمون‌های Work A و ممیز مستقل",
    "ENVIRONMENT.json": "نسخه‌ها و فرمان اجرا",
    "RUN_LOG.txt": "خط زمانی اجرا و هر خطا",
    "RUN_STATUS.json": "وضعیت اجرای Work A",
    "OUTPUT_INDEX.md": "این فهرست",
    "RUN_MANIFEST.json": "هش تمام خروجی‌های اجرا و شکل‌ها",
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def append_log(path: Path, message: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def write_csv_rows(stream, rows: list[dict]) -> None:
    require(bool(rows), "Cannot write an empty CSV without a schema")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "NA" if v is None else v for key, v in row.items()})


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        write_csv_rows(stream, rows)


def event_definitions(n: int, cohort_sha: str) -> dict:
    return {
        "cycle": "NHANES August 2021–August 2023", "unit": "one person",
        "scope": {"file": ADULT.as_posix(), "filter": "sample_main == True",
                  "n": n, "sorted_seqn_sha256": cohort_sha},
        "A": {"definition": "phq9_n_valid == 9 and phq9 >= 10",
              "status": "screening cutoff for symptoms, NCHS Data Brief 527"},
        "B": {"definition": "midpoint_diff_abs_h >= 1.0",
              "unit": "hour", "status": "operational; shortest circular distance, uncorrected for sleep debt"},
        "C": {"definition": "abs(duration_diff_clock_h) >= 1.0",
              "unit": "hour", "status": "operational; clock-based duration, free minus work before abs"},
        "X": {"definition": "raw PHQ-9 score of the selected individual",
              "type": "discrete quantitative", "possible_integer_values": list(range(28))},
        "pairs": ["A-B", "A-C"], "antipodal_policy": "included in main; omit separately for sensitivity",
        "sensitivity": [{"op": op, "threshold_h": value} for op, value in THRESHOLDS],
        "sampling_measures": {"raw": "1/n per person", "weighted": "WTMEC2YR / sum(WTMEC2YR)"},
    }


class RecordingResult(unittest.TextTestResult):
    """Collect the identifier and actual outcome for each fixture test."""

    def __init__(self, *args):
        super().__init__(*args)
        self.records = []

    def record(self, test, status):
        self.records.append({"id": test.id(), "status": status})

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, "ERROR")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.record(test, "SKIPPED")


def execute_tests(root: Path, report: Path) -> dict:
    suite = unittest.TestLoader().discover(str(root / "tests"), pattern="test_phase2_work_a*.py")
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2, resultclass=RecordingResult).run(suite)
    (report / "TEST_LOG.txt").write_text(output.getvalue(), encoding="utf-8")
    records = result.records
    test_summary = {
        "command_equivalent": "python -B -m unittest discover -s tests -p test_phase2_work_a*.py -v",
        "fixture_tests": {"executed": result.testsRun, "passed": sum(r["status"] == "PASS" for r in records),
                          "failed": len(result.failures), "errors": len(result.errors),
                          "skipped": len(result.skipped), "records": records},
        "independent_real_data_check": {"status": "NOT_RUN"},
    }
    write_json(report / "TEST_RESULTS.json", test_summary)
    require(result.testsRun > 0 and result.wasSuccessful() and not result.skipped
            and test_summary["fixture_tests"]["passed"] == result.testsRun,
            "At least one required Work A fixture test did not pass")
    return test_summary


def coverage_rows(root: Path, report: Path) -> list[dict]:
    records = {
        "P2-C01": ("event_definitions.json, sample_audit.json, derived_events.csv.gz", "G1-RAW-ORACLE",
                   "Wonnacott (1969) ch. 3–4; Stat Labs App. B, 259–261", "X defined on sample_main"),
        "P2-C02": ("contingency_tables.csv, probabilities.csv", "G1-RAW-ORACLE, G2-IDENTITIES",
                   "Wonnacott ch. 3, 31–36; ch. 5, 77–80", "Common complete-case domain"),
        "P2-C03": ("probabilities.csv, report_work_a.md", "test_hand_probabilities, test_undefined_denom, G1-RAW-ORACLE",
                   "Wonnacott ch. 3, 41–43", "Conditioning determines the denominator"),
        "P2-C04": ("independence_diagnostics.csv, report_work_a.md", "test_independence_and_bayes, G1-RAW-ORACLE",
                   "Wonnacott ch. 3, 45–46", "Empirical contrast within the observed domain"),
        "P2-C09": ("bayes_verification.csv, report_work_a.md", "test_independence_and_bayes, test_undefined_denom, G2-IDENTITIES",
                   "Wonnacott ch. 3, 43–45", "Empirical reversal of conditioning"),
        "P2-A01": ("subgroup_probabilities.csv, report_work_a.md", "test_group_denominators, G1-RAW-ORACLE",
                   "Wonnacott ch. 3, 41–43; CDC DEMO_L RIAGENDR/RIDAGEYR", "80+ top-coded; descriptive"),
        "P2-A04": ("probabilities.csv, sample_audit.json, report_work_a.md", "test_hand_probabilities, test_weight_invalid, G1-RAW-ORACLE",
                   "CDC Weighting Module; DPQ_L MEC setting", "Published MEC weight and a complete-case domain"),
    }
    with (root / SPEC / "WORK_A_REQUIREMENTS.csv").open(encoding="utf-8-sig", newline="") as stream:
        requirements = list(csv.DictReader(stream))
    require({r["id"] for r in requirements} == records.keys() and len(requirements) == 7,
            "Requirement matrix differs from approved scope")
    rows = []
    for requirement in requirements:
        k = requirement["id"]
        paths, test, method, limitation = records[k]
        require(all((report / name).is_file() for name in paths.split(", ")), f"Missing evidence for {k}")
        rows.append(dict(id=k, requirement=requirement["requirement"],
                         official_location=requirement["official_location"], status="PASS",
                         output_path=paths, test_id=test, method_reference=method, limitation=limitation))
    return rows


class ReportValidator(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.tables = 0
        self.images = 0
        self.rtl = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "html":
            self.rtl = attr.get("lang") == "fa" and attr.get("dir") == "rtl"
        if tag == "table":
            self.tables += 1
        if tag in ("a", "img"):
            if tag == "img":
                self.images += 1
            link = attr.get("href" if tag == "a" else "src", "")
            if not link.startswith("https://"):
                self.links.append(link)


def check_presentation(report: Path, figures: Path) -> dict:
    parser = ReportValidator()
    parser.feed((report / "report_work_a.html").read_text(encoding="utf-8"))
    require(parser.rtl and parser.tables >= 9 and parser.images == len(FIGURES), "Incomplete HTML report")
    require(all((report / link).is_file() for link in parser.links), "Broken report links")
    chart_evidence = {}
    for name in FIGURES:
        with Image.open(figures / name) as image:
            require(image.format == "PNG" and image.width >= 1600 and image.height >= 800
                    and all(d >= 200 for d in image.info.get("dpi", (0, 0))), f"Invalid figure {name}")
            chart_evidence[name] = {"width_px": image.width, "height_px": image.height,
                                    "dpi": list(image.info["dpi"])}
            image.verify()
    return dict(id="G5-OUTPUTS", status="PASS", html_tables=parser.tables,
                local_links_checked=len(parser.links), png_files=chart_evidence)


def output_index(root: Path, report: Path, figures: Path) -> str:
    body = "\n".join(f"| {name} | {note} |" for name, note in OUTPUTS.items())
    pngs = "\n".join(f"- [{name}]({Path(os.path.relpath(figures / name, report)).as_posix()})"
                     for name in FIGURES)
    return f"""# فهرست خروجی Work A

شناسهٔ اجرا {report.name}

| نام فایل | محتوا |
| --- | --- |
{body}

## نمودارها

{pngs}

مقدار NA برای احتمال با شرط تهی، همراه وضعیت undefined ذخیره می‌شود. sample_n تعداد افراد دامنه است و denominator مخرج عددی احتمال است. در جدول‌های وزن‌دار این دو مفهوم جدا هستند. !X مکمل رویداد و & اشتراک است. مسیرهای مدرک در ماتریس پوشش نسبت به پوشهٔ اجرا هستند.
"""


def file_entry(path: Path, root: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def manifest(root: Path, report: Path, figures: Path) -> dict:
    files = sorted(p for directory in (report, figures) for p in directory.iterdir()
                   if p.name != "RUN_MANIFEST.json" and p.is_file())
    return {"run_id": report.name, "status": "SUCCESS", "manifest_excludes_itself": True,
            "files": [file_entry(p, root) for p in files]}


def atomic_latest(path: Path, pointer: dict) -> None:
    staging = path.with_name(f".{pointer['run_id']}.latest.tmp")
    try:
        write_json(staging, pointer)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def environment(command: list[str]) -> dict:
    dependencies = ("matplotlib", "Markdown", "pyreadstat", "Pillow", "numpy", "pandas", "narwhals",
                    "contourpy", "cycler", "fonttools", "kiwisolver", "packaging", "pyparsing",
                    "python-dateutil", "six", "pytz", "tzdata")
    packages = {}
    from importlib.metadata import PackageNotFoundError
    for package in dependencies:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"platform": platform.platform(), "python": sys.version, "executable": sys.executable,
            "cwd": str(Path.cwd()), "command": command, "dependencies": packages,
            "analysis_random_seed": None, "randomness": "None in analysis. UUID used only for the run ID.",
            "figure_dpi_requested": DPI,
            "windows_11_python_3_13": "NOT_RUN"}


def run(root: Path, command: list[str]) -> tuple[int, Path]:
    """Create a fresh audit directory and publish the pointer last."""
    run_id = datetime.now(timezone.utc).strftime("work_a_%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:8]
    report = root / REPORTS / run_id
    figures = root / FIGURES_DIR / run_id
    report.mkdir(parents=True, exist_ok=False)
    log = report / "RUN_LOG.txt"
    current_stage = "G0 baseline"
    checks = []
    try:
        append_log(log, f"START {run_id}")
        write_json(report / "ENVIRONMENT.json", environment(command))
        before = baseline_integrity(root)
        checks.append(dict(id="G0-BASELINE-BEFORE", **before))
        append_log(log, f"G0 PASS before run: {before['files_checked']} immutable files")
        current_stage = "G4 fixture tests"
        tests = execute_tests(root, report)
        checks.append(dict(id="G4-FIXTURES", status="PASS", count=tests["fixture_tests"]["executed"],
                           evidence="TEST_RESULTS.json; TEST_LOG.txt"))
        append_log(log, f"G4 PASS: {tests['fixture_tests']['passed']} fixture tests")

        current_stage = "G1 real-data loading and G2 analysis"
        people, audit = load_cohort(root)
        n, cohort = audit["sample_main_n"], audit["sample_main_id_sha256"]
        write_json(report / "event_definitions.json", event_definitions(n, cohort))
        write_json(report / "sample_audit.json", audit)
        tables = [contingency(people, event) for event in PAIRS]
        rows = [row for table in tables for row in table_rows(table)]
        probs = [r for table in tables for mode in PERSPECTIVES for r in probabilities(table, mode)]
        diagnostics = [identity_rows(table, mode) for table in tables for mode in PERSPECTIVES]
        bayes = [r[0] for r in diagnostics]
        independent = [r[1] for r in diagnostics]
        groups = group_rows(people)
        sensitivity = sensitivity_rows(people, exclude_antipodal=False)
        antipodal = sensitivity_rows(people, exclude_antipodal=True)
        checks.extend(check_tables(people, tables, probs, bayes, audit))
        for name, content in (("contingency_tables", rows), ("probabilities", probs), ("bayes_verification", bayes),
                              ("independence_diagnostics", independent), ("subgroup_probabilities", groups),
                              ("threshold_sensitivity", sensitivity), ("antipodal_sensitivity", antipodal)):
            write_csv(report / f"{name}.csv", content)
        derived = [dict(SEQN=p.seqn, sample_main=True, phq9_n_valid=9, phq9=p.phq9,
                        A=p.a, B=p.midpoint >= 1, C=abs(p.duration_signed) >= 1,
                        midpoint_diff_abs_h=p.midpoint, duration_diff_clock_h=p.duration_signed,
                        midpoint_antipodal=p.antipodal, WTMEC2YR=p.weight, SDMVSTRA=p.stratum,
                        SDMVPSU=p.psu, age_group=p.age_group, RIAGENDR=p.sex) for p in people]
        with gzip.GzipFile(filename=str(report / "derived_events.csv.gz"), mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                write_csv_rows(stream, derived)
        append_log(log, f"G1 and G2 internal PASS: {n} adults, cohort SHA-256 {cohort}")

        current_stage = "G1–G3 independent raw-data audit"
        evidence = oracle.evaluate(report, root)
        write_json(report / "independent_oracle.json", evidence)
        tests["independent_real_data_check"] = {"id": "G1-RAW-ORACLE", "status": "PASS",
                                               "artifact": "independent_oracle.json"}
        write_json(report / "TEST_RESULTS.json", tests)
        append_log(report / "TEST_LOG.txt", "G1-RAW-ORACLE PASS: XPT reconstruction and Decimal cross-check")
        checks.append(dict(id="G1-RAW-ORACLE", status="PASS", evidence="independent_oracle.json",
                           anchors=evidence["anchors"]))
        checks.append(dict(id="G3-SPEC", status="PASS", evidence="threshold_sensitivity.csv; "
                           "antipodal_sensitivity.csv; subgroup_probabilities.csv",
                           thresholds_verified=len(THRESHOLDS), antipodal_cases=evidence["anchors"]["midpoint_antipodal"]))
        append_log(log, "G1–G3 independent oracle PASS: real XPT, set arithmetic, exact boundaries")

        current_stage = "G5 report and figures"
        figures.mkdir(parents=True, exist_ok=False)
        make_figures(figures, probs, sensitivity, n)
        for name in ANALYSIS_DOCS:
            shutil.copyfile(root / "docs/phase2" / name, report / name)
        (report / "OUTPUT_INDEX.md").write_text(output_index(root, report, figures), encoding="utf-8")
        write_report(report, report_text(report, figures, root, run_id, audit, rows, probs,
                                         bayes, independent, groups, sensitivity, antipodal))
        write_csv(report / "COVERAGE_WORK_A.csv", coverage_rows(root, report))
        layout_check = check_presentation(report, figures)
        checks.append(layout_check)
        append_log(log, f"G5 output verification PASS: {layout_check['html_tables']} HTML tables, 2 PNG files")
        current_stage = "G0 final baseline integrity"
        after = baseline_integrity(root)
        require(after == before, "Baseline inventory or hashes changed during execution")
        checks.append(dict(id="G0-BASELINE-AFTER", **after))
        append_log(log, f"G0 PASS after run: {after['files_checked']} immutable files")
        current_stage = "G5 run manifest and atomic publication"
        expected = set(OUTPUTS) - {"RUN_MANIFEST.json", "quality_checks.json", "RUN_STATUS.json"}
        require({p.name for p in report.iterdir()} == expected, "Report artifact inventory mismatch")
        write_json(report / "quality_checks.json", {"status": "PASS", "checks": checks})
        write_json(report / "RUN_STATUS.json", {"status": "SUCCESS", "run_id": run_id,
                                               "scope": "Work A", "hub_acceptance": "PENDING"})
        append_log(log, "Analysis, tests, raw-data verification and output checks completed")
        write_json(report / "RUN_MANIFEST.json", manifest(root, report, figures))
        atomic_latest(root / REPORTS / "latest.json",
                      {"run_id": run_id, "status": "SUCCESS", "report": report.relative_to(root).as_posix(),
                       "figures": figures.relative_to(root).as_posix()})
        return 0, report
    except Exception as error:
        (report / "RUN_MANIFEST.json").unlink(missing_ok=True)
        (report / "COVERAGE_WORK_A.csv").unlink(missing_ok=True)
        append_log(log, f"FAIL {current_stage}: {traceback.format_exc()}")
        failure = dict(status="FAIL", run_id=run_id, stage=current_stage, error=str(error))
        checks.append(dict(id=current_stage, status="FAIL", error=str(error)))
        write_json(report / "RUN_STATUS.json", failure)
        write_json(report / "quality_checks.json", {"status": "FAIL", "checks": checks})
        if current_stage == "G1–G3 independent raw-data audit":
            tests["independent_real_data_check"] = {"id": "G1-RAW-ORACLE", "status": "FAIL", "error": str(error)}
            write_json(report / "TEST_RESULTS.json", tests)
        message = f"# اجرای ناموفق Work A\n\n- BLOCKER — {current_stage}\n- {error}\n\n[لاگ اجرا](RUN_LOG.txt)\n"
        (report / "OPEN_QUESTIONS.md").write_text(message, encoding="utf-8")
        return 1, report
