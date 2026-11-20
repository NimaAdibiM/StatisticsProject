"""Run audited Work B and publish its integrated report after visual review."""
from __future__ import annotations

import gzip
import io
import math
import os
import platform
import shutil
import sys
import traceback
import unittest
import uuid
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
from PIL import Image

from .inputs import require, sha256
from .work_a import RecordingResult, append_log, atomic_latest, file_entry, write_csv, write_csv_rows, write_json
from .work_b_figures import FIGS, make_figures
from .work_b_inputs import A_ID, B_ROOT, F_ROOT, R_ROOT, read_json, read_samples, verify_baseline
from .work_b_oracle import audit as audit_oracle
from .work_b_report import b_coverage, construct, integrated_coverage
from .work_b_stats import SEEDS, bmi_results, count_results, phq_results, sleep_results

READY="READY_FOR_VISUAL_REVIEW"
PDF=Path("reports/phase2.pdf")
GATES={
 "G0":"232 protected member hashes before and after",
 "G1":"prepared-domain and raw source verification",
 "G2":"finite population count models, seeds and fixture checks",
 "G3":"raw BMI, descriptive and normal diagnostics verification",
 "G4":"empirical PHQ and both covariances, exact cross-checks",
 "G5":"integrated 13-row coverage and all-page Persian PDF QA",
 "G6":"release archive CRC, member SHA-256 and fresh-environment reproduction",
}


def fixture_tests(root: Path, report: Path) -> dict:
    suite=unittest.TestLoader().discover(str(root/"tests"),pattern="test_phase2_work_b*.py")
    output=io.StringIO()
    res=unittest.TextTestRunner(stream=output,verbosity=2,resultclass=RecordingResult).run(suite)
    (report/"TEST_LOG.txt").write_text(output.getvalue(),encoding="utf-8")
    counts=dict(executed=res.testsRun,passed=sum(r["status"]=="PASS" for r in res.records),
                failed=len(res.failures),errors=len(res.errors),skipped=len(res.skipped))
    status="PASS" if counts["executed"]==counts["passed"] and counts["executed"] else "FAIL"
    result=dict(**counts,status=status,records=res.records,
                command="python -B -m unittest discover -s tests -p test_phase2_work_b*.py -v")
    write_json(report/"TEST_RESULTS.json",result)
    require(status=="PASS","Work B fixture tests not all green")
    return result


def env(command: list[str]) -> dict:
    package_versions={d.metadata["Name"]:d.version for d in distributions()}
    return dict(python=sys.version,platform=platform.platform(),system=platform.system(),
                executable=sys.executable,command=command,packages=dict(sorted(package_versions.items())),
                cwd=str(Path.cwd()),utc_start=datetime.now(timezone.utc).isoformat(),
                random=dict(algorithm="numpy Generator(PCG64)",seeds=list(SEEDS),ordering="ascending SEQN"),
                windows_11="NOT_RUN")


def outputs(root: Path, report: Path, fig: Path, qa: Path, status: str) -> dict:
    files=sorted(p for d in (report,fig,qa) for p in d.rglob("*") if p.is_file() and p.name!="RUN_MANIFEST.json")
    code=[*root.glob("src/phase2/work_b*.py"),*root.glob("scripts/*phase2_work_b.py"),
          *root.glob("tests/test_phase2_work_b*.py"),root/R_ROOT/"phase2.css"]
    return dict(run_id=report.name,status=status,work_a_run_id=A_ID,
                source=read_json(report/"SAMPLE_AND_INPUT_AUDIT.json")["source"],
                source_sha256=read_json(report/"SAMPLE_AND_INPUT_AUDIT.json")["source_sha256"],
                seed_and_code=dict(seeds=list(SEEDS),files=[file_entry(p,root) for p in sorted(code)]),
                manifest_excludes_itself=True,files=[file_entry(p,root) for p in files])


def save_data(report: Path,result: dict) -> None:
    sampling,bmi=result["sampling"],result["bmi"]
    tables={
        "binomial_counts":[r for r in sampling["counts"] if r["seed"]==SEEDS[0]],
        "binomial_model":sampling["model"],"binomial_partition_sensitivity":sampling["summary"],
        "binomial_partition_frequencies":sampling["frequencies"],
        "bmi_distribution":bmi["bins"],"bmi_outliers":bmi["outliers"],"bmi_qq_data":bmi["qq"],
        "bmi_normal_tail_comparison":bmi["tails"],"phq9_pmf":result["phq_pmf"],
        "empirical_moments":[result["phq_moments"]],"covariance_summary":result["cov_summary"],
        "covariance_crosschecks":result["cov_check"],"sleep_scatter_points":result["scatter_points"],
    }
    for name,rows in tables.items():
        write_csv(report/f"{name}.csv",rows)
    with (report/"partition_memberships.csv.gz").open("wb") as stream:
        with gzip.GzipFile(fileobj=stream,filename="",mtime=0,mode="wb") as compressed:
            with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as text:
                write_csv_rows(text,sampling["memberships"])
    write_json(report/"binomial_parameters.json",sampling["parameters"])
    write_json(report/"bmi_descriptives.json",bmi["summary"])


def summary_docs(root: Path,report: Path,result: dict) -> None:
    sub=root/"docs/phase2/work_b"
    for file in ("LIMITATIONS_WORK_B_FA.md","OPEN_ISSUES_WORK_B_FA.md"):
        shutil.copyfile(sub/file,report/file)
    assumptions="""# مدل شمارش و فرض‌ها

رویداد A همان PHQ-9 معتبر با نمرهٔ دست‌کم ۱۰ است. یک بار جایگشت PCG64 روی SEQNهای مرتب برای هر seed و برش پیاپی به بیست نفر، سه افراز یک فایل ثابت را ایجاد می‌کند. در هر افراز هر فرد یک بار وارد می‌شود. میانگین شمار هر افراز به دلیل ثابت بودن مجموع موفقیت‌ها برابر است و واریانس و فراوانی‌ها می‌توانند تغییر کنند.

در یک گروه، مدل مشروط بر N و M، فوق‌هندسی است. Bin(20,M/N) مدل مرجع برای بیست آزمون مستقل با احتمال ثابت است. هر دو مدل میانگین 20p دارند. حاصل ضرب واریانس دوجمله‌ای در (N−20)/(N−1) واریانس فوق‌هندسی است. فاصلهٔ TVD نصف مجموع اختلاف مطلق جرم‌هاست. فراوانی نظری هر k برابر جرم مدل در k ضرب در تعداد گروه‌هاست. seedها و گروه‌ها برای استنباط جمعیتی واحد مستقل نیستند. تفاوت سن و جنس، وزن و خوشه‌ها در طرح پیمایش وجود دارد. برآورد وزن‌دار MEC احتمال موفقیت ثابت برای آزمایش‌های مستقل نیست. امتیازهای TVD توصیفی‌اند.
"""
    (report/"binomial_assumptions_FA.md").write_text(assumptions,encoding="utf-8")
    methods="""# روش‌ها و محدودیت‌های Work B

- شمارش دودویی A از همان دامنهٔ اصلی است. پارامتر نظری p از شمار خام A تقسیم بر افراد دامنه به دست می‌آید. گروه‌بندی جایگشتی به نمونهٔ فرضی مستقل از جامعه تبدیل نمی‌شود.
- BMI با دادهٔ اصلی BMX_L و واحد kg/m² بررسی شد. توزیع تجربی با ستون‌های چگالی دارای مجموع مساحت یک رسم شد. روش انتخاب تعداد بازه Freedman–Diaconis است. برای IQR صفر و دامنهٔ مثبت Sturges و برای دادهٔ ثابت یک بازه استفاده می‌شود. نرمال هم‌میانگین و هم‌انحراف معیار در حالت خام رسم می‌شود.
- چارک خطی نوع ۷، حصار Q1 و Q3 به‌اضافه/منهای ۱٫۵ IQR و مقایسهٔ سخت در بیرون حصار ملاک دورافتاده‌اند. وزن MEC پس از تقسیم بر مجموع وزن به شکل توصیفی در میانگین و مجموع مربعات اعمال شد.
- در PHQ-9، ممان‌ها با جرم تجربی در ۰ تا ۲۷، از روی افراد و با هویت امید مجذور کنترل شدند. مخرج نمونه‌ای N−1 جدا ثبت شد. کوواریانس نمره و هر قدرمطلق خواب با فرمول متمرکز، امید حاصل‌ضرب و NumPy محاسبه و با محاسبهٔ مستقل بر حسب دقیقه یا نیم‌دقیقه از XPT سنجیده شد.
- تحلیل‌های اختیاری وزن‌دار PHQ یا کوواریانس، و حساسیت علامت‌دار خواب اجرا نشدند. رگرسیون و آزمون فرض جزو این فاز نیستند.

[محدودیت‌ها](LIMITATIONS_WORK_B_FA.md) · [موارد باز](OPEN_ISSUES_WORK_B_FA.md)
"""
    (report/"METHODS_AND_LIMITATIONS_FA.md").write_text(methods,encoding="utf-8")
    b=result["bmi"]["summary"]
    m=result["phq_moments"]
    p=result["sampling"]["parameters"]
    c=result["cov_summary"]
    md=f"""# نتایج Work B · NHANES

شناسهٔ اجرا {report.name}

- شمارش. در {p['N']:,} نفر، {p['M']:,} نفر A داشتند. با {p['groups']} گروه بیست نفری، مدل فوق‌هندسی میانگین {p['theoretical_mean']:.5f} و واریانس {p['hypergeom_variance']:.5f} دارد. فاصلهٔ آن با دوجمله‌ای در TVD برابر {p['model_total_variation']:.6f} است.
- BMI. برای {b['n']:,} نفر میانگین {b['mean']:.4f}، میانه {b['median']:.1f} و چولگی مرکزی {b['central_skewness']:.4f} به دست آمد. {b['low_outliers']} مورد پایین‌حصار و {b['high_outliers']} مورد بالاحصار در دامنه نگه داشته شدند. چولگی و Q–Q از تقریب نرمال برای BMI فردی پشتیبانی نمی‌کنند.
- PHQ-9. امید تجربی {m['mean_pmf']:.5f} نمره، واریانس توزیع تجربی {m['variance_pmf_n']:.5f} و واریانس نمونه‌ای {m['sample_variance_n_minus_1']:.5f} نمره² است.
- کوواریانس. برای قدرمطلق اختلاف مدت {c[0]['empirical_covariance_n']:.5f} و برای فاصلهٔ نقطهٔ میانی {c[1]['empirical_covariance_n']:.5f} نمره × ساعت است. این تحلیل خام است و سن و جنس در آن تعدیل نشده‌اند.

[روش‌ها](METHODS_AND_LIMITATIONS_FA.md) · [ممیزی مستقل](INDEPENDENT_ORACLE.json) · [محدودهٔ الزامات](COVERAGE_WORK_B.csv)
"""
    (report/"report_work_b.md").write_text(md,encoding="utf-8")
    output_paths={"figures":(F_ROOT/report.name).as_posix(),"report_source":(R_ROOT/report.name/"phase2.html").as_posix(),
                  "published_pdf":PDF.as_posix(),"run":report.relative_to(root).as_posix(),
                  "tests":"TEST_RESULTS.json","population_audit":"SAMPLE_AND_INPUT_AUDIT.json"}
    write_json(report/"WORK_B_OUTPUT_MAP.json",output_paths)


def figures_check(folder: Path) -> dict:
    files={}
    require({p.name for p in folder.iterdir()}==set(FIGS),"Wrong figure inventory")
    for name in FIGS:
        with Image.open(folder/name) as image:
            dpi=image.info.get("dpi",(0,0))
            require(image.format=="PNG" and image.width>=1600 and image.height>=800 and min(dpi)>=200,
                    f"Invalid plot {name}")
            files[name]={"width_px":image.width,"height_px":image.height,"dpi":list(dpi)}
            image.verify()
    return files


def run(root: Path, command: list[str]) -> tuple[int, Path]:
    """Create an isolated run, then wait for actual all-page review before publishing."""
    runid=datetime.now(timezone.utc).strftime("work_b_%Y%m%dT%H%M%S_%fZ_")+uuid.uuid4().hex[:8]
    report=root/B_ROOT/runid
    fig=root/F_ROOT/runid
    qa=root/R_ROOT/runid
    report.mkdir(parents=True)
    log=report/"RUN_LOG.txt"
    stage="G0"
    checks={}
    try:
        write_json(report/"ENVIRONMENT.json",env(command))
        before=verify_baseline(root)
        write_json(report/"INPUT_IMMUTABILITY_BEFORE.json",before)
        append_log(log,"G0: 232 protected files checked before calculation")
        stage="fixtures"
        tests=fixture_tests(root,report)
        append_log(log,f"{tests['passed']} fixture tests passed")
        stage="G1–G4"
        people,bmi,audit=read_samples(root)
        write_json(report/"SAMPLE_AND_INPUT_AUDIT.json",audit)
        scores=np.array([p.phq9 for p in people],dtype=float)
        phq,phq_m=phq_results(scores)
        cov,cross,points=sleep_results(people,scores,audit["sorted_main_seqn_sha256"])
        result=dict(sampling=count_results(people),bmi=bmi_results(bmi),phq_pmf=phq,phq_moments=phq_m,
                    cov_summary=cov,cov_check=cross,scatter_points=points)
        save_data(report,result)
        audit_independent=audit_oracle(root,report)
        write_json(report/"INDEPENDENT_ORACLE.json",audit_independent)
        append_log(log,f"G1–G4: independent audit {audit_independent['comparisons_passed']} comparisons")
        for gate in ("G1","G2","G3","G4"):
            checks[gate]=dict(status="PASS",description=GATES[gate],
                              evidence=["TEST_RESULTS.json","INDEPENDENT_ORACLE.json"])
        stage="G5"
        summary_docs(root,report,result)
        fig.mkdir(parents=True)
        make_figures(fig,result)
        write_json(report/"FIGURE_QA.json",figures_check(fig))
        coverage_b=b_coverage(root,report)
        write_csv(report/"COVERAGE_WORK_B.csv",coverage_b)
        coverage=integrated_coverage(root,coverage_b)
        qa.mkdir(parents=True)
        write_csv(qa/"PHASE2_COVERAGE_ALL_13.csv",coverage)
        _,pdfqa=construct(root,report,qa,coverage)
        write_json(qa/"PHASE2_REPORT_QA.json",pdfqa)
        append_log(log,f"G5 automated PDF checks: {pdfqa['page_count']} pages rendered")
        checks["G5"]=dict(status="VISUAL_PENDING",description=GATES["G5"])
        stage="G0 final"
        after=verify_baseline(root)
        require(after==before,"Protected baseline changed during Work B")
        write_json(report/"INPUT_IMMUTABILITY_AFTER.json",after)
        checks["G0"]=dict(status="PASS",description=GATES["G0"],files_checked=after["files_checked"])
        checks["G6"]=dict(status="PACKAGE_QA_PENDING",description=GATES["G6"])
        write_json(report/"GATES.json",checks)
        (report/"OUTPUT_INDEX_FA.md").write_text(
            "# فهرست خروجی‌های Work B\n\n"+"\n".join(f"- {p.name}" for p in sorted(report.iterdir()))+
            "\n- RUN_STATUS.json\n- RUN_MANIFEST.json\n\n"
            f"منبع گزارش و پوشش ۱۳ الزام در {qa.relative_to(root).as_posix()}، "
            f"و شکل‌ها در {fig.relative_to(root).as_posix()} قرار دارند.\n",encoding="utf-8")
        write_json(report/"RUN_STATUS.json",dict(status=READY,run_id=runid,work_a_run_id=A_ID,exit_code=0))
        write_json(report/"RUN_MANIFEST.json",outputs(root,report,fig,qa,READY))
        return 0,report
    except Exception as error:
        append_log(log,f"FAIL {stage}: {traceback.format_exc()}")
        write_json(report/"RUN_STATUS.json",dict(status="FAIL",stage=stage,run_id=runid,error=str(error),exit_code=1))
        (report/"OPEN_ISSUES_WORK_B_FA.md").write_text(f"# مانع اجرای Work B\n\n{stage}\n\n{error}\n",encoding="utf-8")
        return 1,report


def publish_pdf(root: Path,candidate: Path,pointer: dict) -> None:
    latest=root/B_ROOT/"latest.json"
    published=root/PDF
    lock=latest.with_name(".publish.lock")
    backup=published.with_name(f".{pointer['run_id']}.backup")
    stage=published.with_name(f".{pointer['run_id']}.pdf.tmp")
    with lock.open("x"):
        pass
    try:
        shutil.copyfile(candidate,stage)
        existed=published.is_file()
        if existed:
            shutil.copyfile(published,backup)
        os.replace(stage,published)
        try:
            atomic_latest(latest,pointer)
        except Exception:
            if existed:
                os.replace(backup,published)
            else:
                published.unlink()
            raise
    finally:
        for temp in (lock,stage,backup):
            temp.unlink(missing_ok=True)


def finalize(root: Path,run_id: str,review_path: Path) -> Path:
    """Bind an actual per-page visual review to the candidate PDF bytes."""
    require(Path(run_id).name==run_id and run_id.startswith("work_b_"),"Invalid run id")
    report,fig,qa=root/B_ROOT/run_id,root/F_ROOT/run_id,root/R_ROOT/run_id
    status_path=report/"RUN_STATUS.json"
    qa_path=qa/"PHASE2_REPORT_QA.json"
    manifest_path=report/"RUN_MANIFEST.json"
    current,original_qa,original_manifest=map(read_json,(status_path,qa_path,manifest_path))
    require(current["status"]==READY and original_manifest["status"]==READY,"Expected unfinalized candidate")
    for row in original_manifest["files"]:
        file=root/row["path"]
        require(file.is_file() and file.stat().st_size==row["bytes"] and sha256(file)==row["sha256"],
                f"Candidate output changed {row['path']}")
    candidate=report/"phase2.candidate.pdf"
    review=read_json(review_path)
    require(review["pdf_sha256"]==original_qa["pdf_sha256"]==sha256(candidate),"Visual review PDF mismatch")
    review_pages=review["pages"]
    require(len(review_pages)==len(original_qa["pages"]) and all(
        p["page"]==expected["page"] and p["preview_sha256"]==expected["sha256"]
        and p["decision"]=="PASS" and bool(p["observation"].strip())
        for p,expected in zip(review_pages,original_qa["pages"],strict=True)
    ),"Visual review pages or decisions do not match candidate")
    require(verify_baseline(root)==read_json(report/"INPUT_IMMUTABILITY_BEFORE.json"),"Baseline changed before publication")
    gates_path=report/"GATES.json"
    gates=read_json(gates_path)
    original_gates=read_json(gates_path)
    review_file=qa/"PDF_VISUAL_REVIEW.json"
    log=report/"RUN_LOG.txt"
    initial_log=log.read_bytes()
    try:
        write_json(review_file,review)
        write_json(qa_path,dict(original_qa,status="PASS",manual_visual_review="PASS",
                                manual_visual_pages=len(review_pages),visual_review=review_file.name))
        gates["G5"]["status"]="PASS"
        write_json(gates_path,gates)
        append_log(log,"G5: 12 pages visually reviewed and bound to PDF SHA-256")
        write_json(status_path,dict(current,status="SUCCESS",published_pdf=PDF.as_posix(),
                                    pdf_sha256=sha256(candidate),release_package="see delivery receipt"))
        write_json(manifest_path,outputs(root,report,fig,qa,"SUCCESS"))
        publish_pdf(root,candidate,dict(status="SUCCESS",run_id=run_id,pdf=PDF.as_posix(),
                    pdf_sha256=sha256(candidate),report=report.relative_to(root).as_posix(),
                    figures=fig.relative_to(root).as_posix(),report_source=qa.relative_to(root).as_posix()))
    except Exception:
        for path,old in ((status_path,current),(qa_path,original_qa),(manifest_path,original_manifest),
                         (gates_path,original_gates)):
            write_json(path,old)
        review_file.unlink(missing_ok=True)
        log.write_bytes(initial_log)
        raise
    return root/PDF
