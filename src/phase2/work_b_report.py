"""Integrate approved Work A outputs with Work B and audit the Persian PDF."""
from __future__ import annotations

import os
from html import escape
from pathlib import Path

import fitz
import subprocess
import platform
import shutil
import tempfile

from .inputs import require, sha256
from .work_b_figures import FIGS
from .work_b_inputs import A_DIR, A_ID, F_ROOT, R_ROOT, SPEC, csv_rows, read_json
from .work_a import write_csv, write_json

A_FIGURES=Path("figures/phase2/work_a")/A_ID
B_EVIDENCE={
 "P2-C05":("binomial_model.csv, binomial_parameters.json, binomial_assumptions_FA.md",
            "CountTests; exact_combinatorial_pmf", "Wonnacott 4-3 pp. 59-62; Stat Labs App. B p. 262", 6),
 "P2-C06":("bmi_distribution.csv, bmi_qq_data.csv, bmi_normal_tail_comparison.csv",
            "NumericTests.test_exact_qq_positions_and_histogram_area; qq_fitted_quantile", "Stat Labs Ch. 1 pp. 15-17",7),
 "P2-C07":("phq9_pmf.csv, empirical_moments.csv",
            "NumericTests.test_empirical_and_sample_moments; phq_raw_exact_moments", "Wonnacott 4-2 pp. 56-58",9),
 "P2-C08":("covariance_summary.csv, covariance_crosschecks.csv, sleep_scatter_points.csv",
            "NumericTests.test_covariance_positive_negative_and_constant; covariance_raw_comparison",
            "Wonnacott 5-3 pp. 88-91; Stat Labs App. B p. 261",10),
 "P2-A02":("binomial_counts.csv, binomial_partition_sensitivity.csv, partition_memberships.csv.gz",
            "CountTests.test_partition_no_duplicates_or_drops; partition_exact_no_duplicates",
            "Stat Labs Ch. 2 pp. 37-38",6),
 "P2-A03":("bmi_descriptives.json, bmi_outliers.csv, bmi_qq_data.csv",
            "NumericTests.test_linear_quantiles_fence_tie_and_bmi_weights; raw_bmi_value",
            "CDC BMX_L; Stat Labs Ch. 1 pp. 15-17",8),
}
A_PAGE={"P2-C01":2,"P2-C02":2,"P2-C03":3,"P2-C04":3,"P2-C09":3,"P2-A01":4,"P2-A04":4}
A_SHORT={"P2-C01":"تعریف رویدادها و متغیرهای Y، D، M",
         "P2-C02":"احتمال‌های حاشیه‌ای و مشترک",
         "P2-C03":"احتمال‌های شرطی",
         "P2-C04":"مقایسه با هویت استقلال",
         "P2-C09":"قضیهٔ بیز",
         "P2-A01":"احتمال شرطی در زیرگروه‌ها",
         "P2-A04":"نسبت خام و نسبت وزن‌دار"}
A_EXPECTATIONS={
    "A":"داشتن هر ۹ پاسخ معتبر و نمرهٔ دست‌کم ۱۰",
    "B":"اختلاف مطلق نقطهٔ میانی خواب با فاصلهٔ دوری دست‌کم ۱ ساعت",
    "C":"قدر مطلق اختلاف طول خوابِ مبتنی بر ساعت دست‌کم ۱ ساعت",
}

def b_coverage(root: Path, run: Path) -> list[dict]:
    inputs=csv_rows(root/SPEC/"WORK_B_REQUIREMENTS.csv")
    require(len(inputs)==6 and {r["id"] for r in inputs}==B_EVIDENCE.keys(),"Invalid Work B requirement register")
    tests=read_json(run/"TEST_RESULTS.json")
    oracle=read_json(run/"INDEPENDENT_ORACLE.json")
    require(tests["status"]=="PASS" and oracle["status"]=="PASS","Unverified Work B coverage")
    passed=[r["id"] for r in tests["records"] if r["status"]=="PASS"]
    rows=[]
    for r in inputs:
        artifacts,checks,reference,page=B_EVIDENCE[r["id"]]
        fixture, oracle_check=checks.split("; ")
        paths=[(run/f).relative_to(root).as_posix() for f in artifacts.split(", ")]
        require(all((root/p).is_file() for p in paths),"Missing B coverage evidence")
        require(any(fixture in item for item in passed) and oracle["checks"].get(oracle_check,0)>0,
                f"Missing executed evidence for {r['id']}")
        rows.append(dict(id=r["id"],requirement=r["official_task"],official_pdf_page="9",work="B",
                         run_id=run.name,status="PASS",pdf_page=page,output_path=", ".join(paths),
                         test_id=checks,method_reference=reference))
    return rows


def integrated_coverage(root: Path, work_b: list[dict]) -> list[dict]:
    rows=[]
    audit=read_json(root/"docs/phase2/work_b/audit/WORK_A_AUDIT_STATUS.json")
                                                                              
    arun = root/A_DIR
    require(read_json(arun/"RUN_STATUS.json")["status"] == "SUCCESS"
            and read_json(arun/"independent_oracle.json")["status"] == "PASS"
            and read_json(arun/"TEST_RESULTS.json")["independent_real_data_check"]["status"] == "PASS",
            "Local Work A raw-data validation missing")
    for r in csv_rows(root/A_DIR/"COVERAGE_WORK_A.csv"):
        files=r["output_path"].split(", ")
        require(r["status"]=="PASS" and all((root/A_DIR/f).is_file() for f in files),"Invalid Work A coverage")
        rows.append(dict(id=r["id"],requirement=A_SHORT[r["id"]],official_pdf_page=r["official_location"],work="A",
                         run_id=A_ID,status="PASS",pdf_page=A_PAGE[r["id"]],
                         output_path=", ".join((A_DIR/f).as_posix() for f in files),
                         test_id=r["test_id"],method_reference=r["method_reference"]))
    require(len(rows)==len(A_PAGE),"Work A coverage incomplete")
    all_rows=sorted(rows+work_b,key=lambda r:(r["id"][3]=="A",r["id"]))
    require(len(all_rows)==len({r["id"] for r in all_rows})==13,"13 official requirements expected")
    return all_rows


def math_text(value) -> str:
    return f'<bdi class="math" dir="ltr">{escape(str(value))}</bdi>'


def num(value, digits=0) -> str:
    return math_text(f"{float(value):,.{digits}f}")


def pct(value, digits=2) -> str:
    return math_text(f"{100*float(value):.{digits}f}%")


def mass(v, weighted=False) -> str:
    return f"{float(v):,.2f}" if weighted else f"{int(v):,}"


def table(headers, rows, dense=False):
    classes=' class="tiny tight"' if dense else ""
    head="".join(f"<th>{h}</th>" for h in headers)
    cells="".join("<tr>"+"".join(f"<td>{c}</td>" for c in row)+"</tr>" for row in rows)
    return f"<table{classes}><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table>"


def p(text): return f"<p>{text}</p>"
def h3(text): return f"<h3>{text}</h3>"
def formula(text): return f'<div class="formula">{escape(text)}</div>'
def sheet(title,body,lead=False):
    tag="h1" if lead else "h2"
    return f'<section class="sheet"><{tag}>{title}</{tag}>{body}</section>'


def source(directory: Path, *files: str) -> str:
    return (f'<p class="source">مسیر شواهد در پروژه '
            f'<bdi dir="ltr" class="code">{escape(directory.as_posix())}/</bdi><br>'
            f'<bdi dir="ltr" class="code">{escape(" · ".join(files))}</bdi></p>')


def figure(root: Path, report_dir: Path, rel: Path, name: str, caption: str, compact=False):
    target=root/rel/name
    require(target.is_file(),f"Missing figure {target}")
    src=Path(os.path.relpath(target,report_dir)).as_posix()
    cls=' class="compact"' if compact else ""
    return f'<figure{cls}><img src="{src}" alt="{escape(caption)}"><figcaption>{caption}</figcaption></figure>'


def work_a_pages(root, qadir, a):
    source_a=lambda *filenames: source(A_DIR,*filenames)
    defs="".join(f"<li>{math_text(k)}: {v}</li>" for k,v in A_EXPECTATIONS.items())
    parts=p("آزمایش تجربی، انتخاب یک فرد از دامنهٔ اصلی است. Y نمرهٔ خام PHQ-9 با مقادیر ممکن ۰ تا ۲۷ است. "
            "A عبور از آستانهٔ غربالگری نشانه‌ها را کد می‌کند. B برای بدهی خواب تصحیح نشده است. "
            "C از مدت رو به جلوی فاصلهٔ خواب و بیداری روی چرخهٔ شبانه‌روز به دست می‌آید.")
    parts+=f"<ul>{defs}</ul>"
    pn=a["prob"]
    choose=lambda pair,mode,k: next(x for x in pn if (x["pair"],x["perspective"],x["definition"])==(pair,mode,k))
    for group,key in (("A-B","B"),("A-C","C")):
        r={(x["A"],x["sleep_event"]):x for x in a["tables"] if x["pair"]==group}
        weighted=lambda x: mass(x["weighted_mass"],True)
        cell=lambda i,j: math_text(f"{mass(r[i,j]['raw_count'])} / {weighted(r[i,j])}")
        parts+=h3(f"جدول {math_text(group)}")
        parts+=table(["رویداد",math_text(key),math_text("¬"+key),"کل"],
            [(math_text(label),cell(i,"1"),cell(i,"0"),cell(i,"all"))
             for i,label in [("1","A"),("0","¬A"),("all","Total")]],True)
    parts+=p("در هر خانه ابتدا شمار افراد و سپس جرم وزن MEC آمده است. واحد عدد وزن‌دار جمع وزن است. "
             "احتمال حاشیه‌ای یا مشترک برابر جرم رویداد تقسیم بر جرم کل است.")
    parts+=table(["زوج","احتمال","خام","وزن‌دار"],
       [(math_text(pair),math_text(expr),pct(choose(pair,"raw",expr)["probability"]),
         pct(choose(pair,"weighted",expr)["probability"]))
        for pair,key in (("A-B","B"),("A-C","C"))
        for expr in ("P(A)",f"P({key})",f"P(A&{key})")],True)
    page2=sheet("رویدادها و جدول‌های احتمال",parts+source_a("event_definitions.json","contingency_tables.csv","probabilities.csv"))

    cond=[]
    for pair,key in (("A-B","B"),("A-C","C")):
        for expr in (f"P(A|{key})",f"P(A|!{key})",f"P({key}|A)",f"P({key}|!A)"):
            raw,weighted=(choose(pair,mode,expr) for mode in ("raw","weighted"))
            pieces=[f"{math_text(f'{mass(r["numerator"],w)} / {mass(r["denominator"],w)}')}<br>{pct(r['probability'])}"
                    for r,w in ((raw,False),(weighted,True))]
            cond.append((math_text(pair),math_text(expr.replace("!","¬")),*pieces))
    content=p("شرط، مخرج را به شمار یا جمع وزن افراد داخل رویداد شرطی محدود می‌کند. شرطِ تهی، احتمال را تعریف‌نشده می‌کند.")
    content+=table(["زوج","احتمال شرطی","خام (صورت / مخرج)","وزن‌دار (صورت / مخرج)"],cond,True)
    content+=h3("هویت استقلال و وارون‌سازی شرط")
    content+=formula("P(A ∩ D) = P(A)P(D)    |    P(A | D) = P(D | A)P(A) / P(D)")
    content+=formula("P(D) = P(D | A) P(A) + P(D | ¬A) P(¬A)")
    content+=p("اگر D یکی از دو رویداد خواب باشد، در هر دو زوج اشتراک تجربی از حاصل‌ضرب دو حاشیه بیشتر است. "
              "این اختلاف یک مقایسهٔ توصیفی در همین دامنه است. ستون بازسازی، نتیجهٔ بیز و قانون احتمال کل را با نسبت مستقیم مقایسه می‌کند.")
    content+=table(["زوج","روش","اشتراک","ضرب حاشیه‌ها","شرطی مستقیم","بازسازی بیز"],
        [(math_text(ind["pair"]),"خام" if ind["perspective"]=="raw" else "MEC",
          pct(ind["p_joint"]),pct(ind["p_product"]),pct(b["direct"]),pct(b["reconstructed"]))
         for ind,b in zip(a["indep"],a["bayes"])],True)
    page3=sheet("شرطی، استقلال تجربی و بیز",content+source_a("probabilities.csv","independence_diagnostics.csv","bayes_verification.csv"))

    captions={"Male":"مرد","Female":"زن"}
    sub=a["subgroups"]
    raw=choose("A-B","raw","P(A)")
    weight=choose("A-B","weighted","P(A)")
    body=p(f"برای همان {num(raw['sample_n'])} نفر، نسبت خام A برابر {pct(raw['probability'])} و نسبت وزنی {pct(weight['probability'])} است. "
           f"مخرج خام همهٔ افراد و مخرج وزنی جمع وزن‌های آنان، {math_text(mass(weight['denominator'],True))}، است.")
    body+=formula("P_w(A) = Σ w_i I(A_i) / Σ w_i     ·     w_i = WTMEC2YR_i")
    body+=table(["سن/جنس ثبت‌شده","تعداد A","مخرج خام","نسبت خام","نسبت MEC"],
          [(captions.get(r["label"],math_text(r["label"])),num(r["a_n"]),num(r["n"]),
            pct(r["p_raw"]),pct(r["p_weighted"])) for r in sub],True)
    body+=p("نسبت خام A در زن‌ها از مردها بیشتر و در گروه‌های سنی بالاتر کمتر است. عدد ۸۰+ در دادهٔ عمومی گروه بالاکدگذاری‌شده است. "
            "DPQ در MEC جمع‌آوری شده است. وزن MEC احتمال انتخاب و تعدیل مشارکت مرحلهٔ معاینه را لحاظ می‌کند. "
            "انتخاب پاسخ‌های کامل خواب و PHQ و خوشه‌بندی، دامنهٔ تفسیر برآورد را محدود می‌کند.")
    body+=figure(root,qadir,A_FIGURES,"01_conditional_comparison.png",
                 "شکل ۱. احتمال شرطی A برای هر شاخص خواب و مکمل آن. مخرج‌های خام روی محور افقی آمده‌اند.",True)
    page4=sheet("وزن MEC و احتمال زیرگروه‌ها",body+source_a("probabilities.csv","subgroup_probabilities.csv","sample_audit.json"))

    sens=[r for r in a["threshold"] if r["perspective"]=="raw"]
    omit=[r for r in a["omit"] if r["perspective"]=="raw" and r["op"]==">=" and float(r["threshold_h"])==1]
    body=p("آستانهٔ یک ساعت یک قرارداد عملیاتی مشترک برای دو شاخص است. جدول چهار شرط از پیش تعیین‌شده را نشان می‌دهد. "
           "با گذار از ≥۱ به >۱، افراد دقیقاً روی مرز به گروه مکمل منتقل می‌شوند. تمام محاسبات پایه شامل دو مورد فاصلهٔ دوری ۱۲ ساعت‌اند.")
    body+=table(["زوج","شرط (ساعت)","روی مرز","تعداد D","تعداد A∩D","A در D","A در مکمل"],
        [(math_text(r["pair"]),math_text(r["op"]+r["threshold_h"]),num(r["exact_boundary_n"]),
          num(r["event_n"]),num(r["joint_n"]),pct(r["p_A_given_event"]),pct(r["p_A_given_complement"])) for r in sens],True)
    body+=p(f"در حساسیت جداگانهٔ حذف دو مورد، دامنهٔ هر دو زوج {num(omit[0]['sample_n'])} نفر است. "
           f"در آستانهٔ اصلی، احتمال خام A در B برابر {pct(omit[0]['p_A_given_event'])} و در C برابر {pct(omit[1]['p_A_given_event'])} ماند.")
    body+=figure(root,qadir,A_FIGURES,"02_threshold_sensitivity.png",
                 "شکل ۲. تغییر شرطی خام و وزن‌دار برحسب آستانه و مخرج‌های مکمل.",True)
    page5=sheet("حساسیت به آستانهٔ خواب",body+source_a("threshold_sensitivity.csv","antipodal_sensitivity.csv"))
    return [page2,page3,page4,page5]


def construct(root: Path, run: Path, qa: Path, coverage: list[dict]) -> tuple[Path, dict]:
    """Use saved tables as report authority and keep the editable HTML."""
    name=run.name
    relative=run.relative_to(root)
    br=F_ROOT/name
    fig=lambda image,caption,compact=False: figure(root,qa,br,image,caption,compact)
    orig=read_json(root/A_DIR/"sample_audit.json")
    audit=read_json(run/"SAMPLE_AND_INPUT_AUDIT.json")
    a={key:csv_rows(root/A_DIR/file) for key,file in {
      "prob":"probabilities.csv","tables":"contingency_tables.csv","indep":"independence_diagnostics.csv",
      "bayes":"bayes_verification.csv","subgroups":"subgroup_probabilities.csv",
      "threshold":"threshold_sensitivity.csv","omit":"antipodal_sensitivity.csv"}.items()}
    ct=read_json(run/"binomial_parameters.json")
    seeds=csv_rows(run/"binomial_partition_sensitivity.csv")
    bmi=read_json(run/"bmi_descriptives.json")
    tails=csv_rows(run/"bmi_normal_tail_comparison.csv")
    moments=csv_rows(run/"empirical_moments.csv")[0]
    cov=csv_rows(run/"covariance_summary.csv")
    flows=["فایل جمعیت‌شناختی","سن ۱۸ سال به بالا","سن و جنس معتبر","وزن مثبت MEC","طرح معتبر",
           "۹ پاسخ معتبر PHQ","چهار زمان معتبر خواب/بیداری","زمان‌های شروع و پایان متمایز"]
    flow=table(["مرحلهٔ دامنهٔ اصلی","ورودی","حذف","مانده"],
               [(label,num(r["enter_n"]),num(r["excluded_n"]),num(r["remaining_n"]))
                for label,r in zip(flows,orig["sample_flow"],strict=True)],True)
    bflow=audit["bmi_inclusion_flow"]
    start=p("درس آمار و کاربردهای آن · مسیر الف · NHANES اوت ۲۰۲۱ تا اوت ۲۰۲۳")
    start+='<p class="kicker">کاربرد احتمال و توزیع‌ها در دادهٔ مشاهده‌شده</p>'
    start+=h3("پرسش پروژه")
    start+=p("در بزرگسالان غیرنظامیِ خارج از مؤسسات در آمریکا، کدام یک از اختلاف مدت خواب یا جابه‌جایی نقطهٔ میانی خواب، "
             "پس از لحاظ سن و جنس، افزایش بیشتری در قدرت توضیحی نمرهٔ PHQ-9 دارد؟ "
             "این فاز تعریف رویداد، احتمال و ساختار تجربی ارتباط را فراهم می‌کند. مقایسهٔ تعدیل‌شده برای فاز چهارم است.")
    start+=h3("افراد و جریان انتخاب")
    start+=p("واحد تحلیل، شخص با شناسهٔ یکتای SEQN است. فایل جمعیت‌شناختی و مؤلفه‌های DPQ، SLQ، BMX "
             "و OCQ از نسخهٔ مقید فاز اول آمده‌اند. ساعت‌های خواب و نمرهٔ PHQ-9 در دامنهٔ اصلی کامل‌اند.")
    start+=flow
    start+=p(f"در دامنهٔ BMI، {num(bflow['positive_mec'])} بزرگسال وزن MEC مثبت داشتند. "
             f"پس از کنترل طرح و حضور در BMX، {num(bflow['bmx_record'])} نفر در این مرحله و {num(bflow['positive_bmi'])} نفر "
             f"با BMI مثبت معتبر باقی ماندند. اشتراک با دامنهٔ اصلی شامل {num(audit['n_main_bmi_overlap'])} نفر است.")
    start+=f'<div class="callout">دو دامنهٔ تحلیل: {num(audit["n_main"])} نفر برای PHQ-9 و خواب · {num(audit["n_bmi"])} نفر برای BMI.</div>'
    start+=source(A_DIR,"sample_audit.json")+source(relative,"SAMPLE_AND_INPUT_AUDIT.json")
    pages=[sheet("خواب، نشانه‌های افسردگی و توزیع‌های تجربی",start,True)]
    pages.extend(work_a_pages(root,qa,a))

    count=p(f"در همان {num(ct['N'])} نفر، تعداد A برابر {num(ct['M'])} است و {math_text('p = M/N')} برابر {pct(ct['p'])}. "
            f"در هر seed ابتدا SEQN مرتب و با PCG64 یک‌بار جایگشت داده شد. {num(ct['groups'])} گروه مجزا با {num(ct['group_n'])} "
            "نفر تشکیل شد. شمار افراد دارای A در هر گروه روی دامنهٔ ۰ تا ۲۰ است.")
    count+=formula("Bin: C(20,k) p^k (1−p)^(20−k)  ·  Hypergeom: C(M,k)C(N−M,20−k) / C(N,20)")
    count+=table(["مدل یا نمونه","میانگین شمار","واریانس شمار (نفر²)","مبنای مخرج"],
         [("دوجمله‌ای",num(ct["theoretical_mean"],4),num(ct["binomial_variance"],4),"مدل"),
          ("فوق‌هندسی",num(ct["theoretical_mean"],4),num(ct["hypergeom_variance"],4),"مدل"),
          ("تجربی، seed اصلی",num(seeds[0]["observed_mean"],4),num(seeds[0]["observed_variance_n"],4),num(ct["groups"])),
          ("نمونه‌ای، seed اصلی",num(seeds[0]["observed_mean"],4),num(seeds[0]["observed_variance_n_minus_1"],4),num(ct["groups"]-1))],True)
    count+=fig(FIGS[0],"شکل ۳. فراوانی مشاهده‌شده و فراوانی مورد انتظار هر مدل، برابر ۲۶۷ ضرب‌در جرم احتمال.",True)
    count+=p(f"در فایل ثابت، انتخاب بدون جایگذاری است. ضریب تصحیح واریانس {math_text('(N−20)/(N−1)')} برابر "
             f"{num(ct['finite_population_correction'],6)} و فاصلهٔ دو PMF به معیار {math_text('TVD = ½Σ|pₖ−qₖ|')} "
             f"برابر {num(ct['model_total_variation'],6)} است. دو مدل نظری برای این فایل نزدیک‌اند. مقایسهٔ مشاهده و مدل در سه seed چنین است.")
    count+=table(["seed","TVD با دوجمله‌ای","TVD با فوق‌هندسی"],
            [(math_text(r["seed"]),num(r["tvd_observed_binomial"],4),num(r["tvd_observed_hypergeom"],4)) for r in seeds],True)
    count+=p("گروه‌ها سهمی از موفقیت‌های ثابت را تقسیم می‌کنند و seedهای دیگر همان افراد را دوباره گروه‌بندی می‌کنند. "
             "ناهمگنی سن و جنس، خوشه‌های پیمایش و وزن‌های متفاوت مانع تعبیر گروه‌ها به آزمایش‌های مستقل جمعیتی هستند. اختلاف فراوانی مشاهده‌ای با هر مدل، از تفاوت خودِ دو مدل بیشتر بود.")
    pages.append(sheet("مدل شمارش در گروه‌های ۲۰نفری",count+source(relative,"binomial_counts.csv","binomial_model.csv","binomial_partition_sensitivity.csv")))

    body=p(f"شاخص {math_text('BMXBMI')} از مؤلفهٔ معاینه، وزن برحسب کیلوگرم تقسیم بر مجذور قد برحسب متر و گرد‌شده به یک رقم اعشار است. "
           f"دامنه شامل {num(bmi['n'])} بزرگسالِ دارای وزن MEC مثبت، طرح معتبر، رکورد BMX و BMI معتبر است. "
           "وابسته کردن انتخاب BMI به کامل‌بودن خواب و PHQ، هدف این تحلیل توزیع را عوض می‌کند.")
    data=[("میانگین","mean",3,"kg/m²"),("میانه","median",2,"kg/m²"),
          ("چارک اول و سوم",None,2,"kg/m²"),("انحراف معیار تجربی","sd_n",3,"kg/m²"),
          ("واریانس تجربی","variance_n",3,"(kg/m²)²"),
          ("انحراف معیار نمونه‌ای","sd_n_minus_1",3,"kg/m²"),
          ("کمینه و بیشینه",None,1,"kg/m²"),("چولگی مرکزی","central_skewness",3,"بدون واحد")]
    paired_values = {
        "چارک اول و سوم": f"{num(bmi['q1'],2)} تا {num(bmi['q3'],2)}",
        "کمینه و بیشینه": f"{num(bmi['min'],1)} تا {num(bmi['max'],1)}",
    }
    body+=table(["آماره","برآورد خام","واحد"],
          [(label,num(bmi[k],d) if k else paired_values[label],unit) for label,k,d,unit in data],True)
    body+=fig(FIGS[1],"شکل ۴. هیستوگرام چگالی خام با منحنی نرمال هم‌میانگین و هم‌انحراف معیار.",False)
    body+=p(f"عرض پیشنهادی Freedman–Diaconis برابر {math_text('2 IQR / n^(1/3)')} است. بازه به {num(bmi['bin_count'])} "
            "بازهٔ هم‌عرض تقسیم شده است. مجموع مساحت ستون‌ها یک است. در صورت IQR صفر و دامنهٔ مثبت، Sturges به کار می‌رود.")
    wm=bmi["weighted_descriptive"]
    body+=p(f"خلاصهٔ توصیفی MEC در همین افراد: میانگین {num(wm['mean'],3)} و واریانس {num(wm['variance'],3)}. "
            "مخرج هر دو مجموع وزن‌های دامنه است. تصویر و منحنی بر مبنای توزیع خام رسم شده‌اند.")
    pages.append(sheet("شکل توزیع شاخص تودهٔ بدنی",body+source(relative,"bmi_descriptives.json","bmi_distribution.csv")))

    body=p("در نمودار Q–Q، محور افقی چندک نرمال با پارامترهای همین نمونه و محور عمودی مقدار مشاهده‌شدهٔ مرتب است. "
           "فاصله از خط همانی، اختلاف با همان نرمال مرجع را نشان می‌دهد.")
    body+=formula("p_i = (i−0.5)/n     ·     x_theoretical = μ + σ Φ⁻¹(p_i)     ·     reference y = x")
    body+=fig(FIGS[2],"شکل ۵. مقایسهٔ چندک‌ها برای BMI خام. هر دو محور واحد کیلوگرم بر متر مربع دارند.")
    body+=table(["صدک","تجربی","نرمال مرجع","اختلاف (kg/m²)"],
         [(pct(r["p"],0),num(r["empirical_quantile"],2),num(r["fitted_normal_quantile"],2),
           num(r["empirical_minus_normal"],2)) for r in tails],True)
    body+=p(f"در دو انتهای جدول، صدک‌های تجربی از نرمالِ هم‌پارامتر بالاترند و میانه پایین‌تر است. "
            f"چولگی مرکزی مثبت {num(bmi['central_skewness'],3)}، دم راست کشیده و انحنا در Q–Q "
            "از تقریب نرمال برای شکل BMI فردی پشتیبانی نمی‌کنند. این بررسی توزیع اندازه‌گیری‌های فردی را می‌سنجد. شکل توزیع میانگین‌های نمونه‌ای مسئلهٔ دیگری است.")
    body+=p(f"با چارک خطی و قاعدهٔ {math_text('Q1 − 1.5 IQR , Q3 + 1.5 IQR')}، حصارها "
            f"{num(bmi['lower_fence'],2)} و {num(bmi['upper_fence'],2)} هستند. "
            f"{num(bmi['low_outliers'])} مورد پایین و {num(bmi['high_outliers'])} مورد بالا شناسایی شد "
            f"(در مجموع {num(bmi['outlier_n'])} مورد، {pct(bmi['outlier_rate'])} از {num(bmi['n'])} نفر). مقادیر برابر حصار بیرون محسوب نشدند. "
            "همهٔ اندازه‌گیری‌های معتبر در محاسبه باقی ماندند. کدبوک BMX مقادیر غیرمعمول و کدهای توضیح معاینه را جداگانه مستند می‌کند.")
    pages.append(sheet("چندک‌ها، دم‌ها و دورافتاده‌های BMI",body+source(relative,"bmi_qq_data.csv","bmi_normal_tail_comparison.csv","bmi_outliers.csv")))

    body=p(f"با انتخاب یکنواخت یک فرد از دامنهٔ اصلی {num(moments['sample_n'])} نفری، Y نمرهٔ خام PHQ-9 است. "
           "جرم هر نمره شمار همان نمره تقسیم بر اندازهٔ نمونه است. دامنهٔ ۰ تا ۲۷ به‌طور کامل در جدول ماشینی گزارش شده است.")
    body+=fig(FIGS[5],"شکل ۶. جرم تجربی نمرهٔ خام PHQ-9. فاصلهٔ بین ستون‌ها گسسته بودن نمره را نشان می‌دهد.")
    body+=formula("E[Y] = Σ y p(y)     ·     Var(Y) = Σ (x−E[X])² p(x) = E[X²] − E[X]²")
    body+=table(["کمیت","مقدار","واحد"],
        [(title,num(moments[k],5),unit) for title,k,unit in [
            ("امید از PMF","mean_pmf","نمره"),("میانگین مستقیم افراد","mean_rows","نمره"),
            ("امید مجذور نمره","second_moment_pmf","نمره²"),
            ("واریانس تجربی از PMF","variance_pmf_n","نمره²"),
            ("واریانس تجربی مستقیم","variance_rows_n","نمره²"),
            ("واریانس از هویت امید مجذور","variance_second_moment_n","نمره²"),
            ("واریانس نمونه‌ای با مخرج N−1","sample_variance_n_minus_1","نمره²")]],True)
    body+=p("برای توزیع تجربی هر فرد جرم ۱/N دارد. در واریانس نمونه‌ای همان مجموع مربعات بر N−1 تقسیم می‌شود. "
            "بازمحاسبهٔ مستقل با فراوانی و امتیازهای خام برابر بود. این اعداد مرکز و پراکندگی نمرهٔ افراد کامل‌داده را توصیف می‌کنند.")
    pages.append(sheet("امید و واریانس نمرهٔ PHQ-9",body+source(relative,"phq9_pmf.csv","empirical_moments.csv")))

    body=p(f"در هر دو زوج، همان {num(cov[0]['sample_n'])} نفر مشاهده شدند. "
           "نمرهٔ خام روی محور عمودی و اندازهٔ اختلاف خواب برحسب ساعت روی محور افقی است. "
           "اندازه و رنگ نقطه تراکم در مختصات یکسان را نشان می‌دهند. محاسبه روی اندازه‌گیری‌های اصلی است.")
    body+=table(["شاخص خواب","میانگین ساعت","کوواریانس با N","کوواریانس با N−1"],
          [(label,num(r["mean_sleep_h"],4),num(r["empirical_covariance_n"],5),num(r["sample_covariance_n_minus_1"],5))
           for label,r in zip(["قدر مطلق اختلاف مدت","فاصلهٔ دوری نقطهٔ میانی"],cov)],True)
    for i,cap in zip((3,4),("شکل ۷. قدرمطلق اختلاف مدت خواب و نمرهٔ PHQ-9.",
                            "شکل ۸. فاصلهٔ دوری نقطهٔ میانی خواب و نمرهٔ PHQ-9.")):
        body+=fig(FIGS[i],cap,True)
    body+=formula("Cov_emp(X,Y) = Σ(x_i−x̄)(y_i−ȳ)/N = E[XY] − E[X]E[Y]")
    body+=p("هر دو کوواریانس مثبت و با واحد نمره × ساعت‌اند. علامت مثبت یعنی میانگین حاصل‌ضرب انحراف‌ها مثبت است. "
            "علامت منفی جهت معکوس و مقدار صفر نبود هم‌تغییری خطی خالص را نشان می‌دهد. قدر کوواریانس به مقیاس وابسته است "
            "و با این تحلیل خام نمی‌توان شاخص برتر پس از تعدیل سن و جنس را تعیین کرد.")
    pages.append(sheet("خواب و نمرهٔ PHQ-9 در دو زوج",body+source(relative,"covariance_summary.csv","covariance_crosschecks.csv","sleep_scatter_points.csv")))

    lim=[
      "DPQ030 خود دربارهٔ بدخوابی یا خواب بیش از حد است. هم‌پوشانی محتوایی می‌تواند در ارتباط مشاهده‌شده سهم داشته باشد.",
      "زمان خواب معمول و نشانه‌های دو هفتهٔ اخیر خودگزارشی‌اند. داده‌های مقطعی ترتیب زمانی یا نتیجهٔ علّی نشان نمی‌دهند.",
      "وزن MEC واریانس طرح‌محور تولید نمی‌کند. دامنهٔ کامل‌داده می‌تواند گزینشی باشد و داده‌ها در طرح NHANES طبقه‌بندی و خوشه‌بندی شده‌اند.",
      "فاز دوم توصیفی و احتمالی است. فاصلهٔ اطمینان، آزمون فرض و بوت‌استرپ در قلمرو استنباط‌اند. رگرسیون و مقایسهٔ قدرت توضیحی تعدیل‌شده به فاز چهارم مربوط‌اند.",
      "این گزارش مربوط به اجرای جدید محلی است و نتیجهٔ موفق قبلی Linux جایگزین آزمون Windows نمی‌شود. وضعیت اجرای تازه و موارد تأییدنشده باید در رسید محلی بررسی شوند."
    ]
    body="<ul>"+"".join(f"<li>{v}</li>" for v in lim)+"</ul>"
    body+=h3("منابع و محل استناد")
    references=[
        "سند پروژهٔ درس، بخش ۶، صفحات PDF ۸ تا ۱۰. تکلیف‌های مشترک ۱ تا ۹ و مسیر الف ۱ تا ۴.",
        "Wonnacott &amp; Wonnacott، Introductory Statistics، نسخهٔ موجود ۱۹۶۹. فصل ۳ ص. چاپی ۴۱ تا ۴۶ (PDF ۵۳ تا ۵۸)، احتمال شرطی، بیز و استقلال. فصل ۴ ص. ۵۲ تا ۶۲ (PDF ۶۴ تا ۷۴) متغیر گسسته، ممان و دوجمله‌ای، ص. ۶۶ تا ۶۷ (PDF ۷۸ تا ۷۹) نرمال. فصل ۵ ص. ۸۸ تا ۹۱ (PDF ۱۰۰ تا ۱۰۳) کوواریانس. شماره‌ها متعلق به نسخهٔ ارسالی‌اند.",
        "Nolan &amp; Speed، Stat Labs. فصل ۱ ص. ۱۵ تا ۱۷ (PDF ۳۱ تا ۳۳)، نمودار چندک. فصل ۲ ص. ۳۷ تا ۳۸ (PDF ۵۲ تا ۵۳)، تصحیح جامعهٔ متناهی. پیوست B ص. ۲۵۹ تا ۲۶۲ (PDF ۲۶۸ تا ۲۷۱)، توزیع گسسته، ممان‌ها، کوواریانس و دوجمله‌ای.",
        'CDC/NCHS، کدبوک‌های DPQ_L، SLQ_L، DEMO_L و <a href="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm">BMX_L</a> برای دورهٔ اوت ۲۰۲۱ تا اوت ۲۰۲۳. <a href="https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx">راهنمای وزن</a>، راهنمای واریانس طرح، و <a href="https://www.cdc.gov/nchs/products/databriefs/db527.htm">Data Brief 527، بخش Definitions</a>. تعداد گروه‌ها، آستانهٔ خواب و انتخاب‌های نمودار قرارداد تحلیل پروژه‌اند.'
    ]
    body+="<ul>"+"".join(f"<li>{v}</li>" for v in references)+"</ul>"
    body+=source(Path("docs/phase2/work_b/audit"),"WORK_A_INDEPENDENT_AUDIT_FA.md","LEGACY_COUNTERFACTUAL.json")
    pages.append(sheet("حدود تفسیر و منابع",body))

    body=p("هفت الزام با اجرای Work A و شش الزام با اجرای Work B پوشش داده شده‌اند. مسیر کامل فایل و شناسهٔ آزمون برای هر ردیف در ماتریس همراه آمده است.")
    body+=table(["شناسه","الزام در گزارش","بخش","صفحه","شاهد اصلی","وضعیت"],
             [(math_text(r["id"]),escape(r["requirement"]),math_text(r["work"]),num(r["pdf_page"]),
               f'<bdi dir="ltr" class="code">{escape(Path(r["output_path"].split(", ")[0]).name)}</bdi>',
               math_text(r["status"])) for r in coverage],True)
    body+=p(f'شناسهٔ اجرای A <bdi dir="ltr" class="code">{A_ID}</bdi><br>'
            f'شناسهٔ اجرای B <bdi dir="ltr" class="code">{name}</bdi>')
    body+=h3("راهنمای شواهد و شکل‌ها")
    body+=p("شکل‌های ۱ و ۲ احتمال شرطی و حساسیت Work A هستند. شکل ۳ شمارش، شکل‌های ۴ و ۵ BMI، "
            "شکل ۶ توزیع PHQ-9 و شکل‌های ۷ و ۸ پراکنش خواب و نمره را نشان می‌دهند.")
    body+=source(qa.relative_to(root),"PHASE2_COVERAGE_ALL_13.csv","PHASE2_REPORT_QA.json","phase2.html")
    body+=source(relative,"RUN_MANIFEST.json","INDEPENDENT_ORACLE.json","TEST_RESULTS.json")
    pages.append(sheet("پوشش ۱۳ الزام و راهنمای شواهد",body))

    relcss=Path(os.path.relpath(root/R_ROOT/"phase2.css",qa)).as_posix()
    html='<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">'
    html+=f'<title>فاز دوم آمار | NHANES</title><meta name="author" content="پروژهٔ آمار و کاربردهای آن">'
                                                                                
    from .local_science import appendix_pages
    pages.extend(appendix_pages(root, qa))
    html+=f'<link rel="stylesheet" href="{relcss}"></head><body>'+"\n".join(pages)+"</body></html>"
    source_path=qa/"phase2.html"
    source_path.write_text(html,encoding="utf-8")
    pdf=run/"phase2.candidate.pdf"
    QA=render_and_check(source_path,pdf,qa/"pages",coverage,audit,ct,bmi,moments,cov)
    return pdf,QA


def _render_pdf(html: Path, pdf: Path) -> str:
    """Prefer system Edge on Windows: no Pango/GTK installation required."""
    if platform.system() == "Windows":
        candidates=[]
        for base in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                     os.environ.get("LOCALAPPDATA")):
            if base:
                candidates.extend([Path(base)/"Microsoft/Edge/Application/msedge.exe",
                                   Path(base)/"Google/Chrome/Application/chrome.exe"])
        for name in ("msedge.exe", "chrome.exe"):
            found=shutil.which(name)
            if found:candidates.append(Path(found))
        browser=next((p for p in candidates if p.is_file()),None)
        require(browser is not None, "Microsoft Edge/Chrome executable not found on Windows")
                                                                                        
        with tempfile.TemporaryDirectory(prefix="nhanes-phase2-browser-") as profile:
            result=subprocess.run([str(browser),"--headless","--disable-gpu","--no-first-run",
                f"--user-data-dir={profile}","--no-default-browser-check",
                "--allow-file-access-from-files","--no-pdf-header-footer",
                f"--print-to-pdf={pdf.resolve()}",html.resolve().as_uri()],
                timeout=180,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors="replace")
        require(result.returncode==0 and pdf.is_file() and pdf.stat().st_size>10000,
                f"Browser PDF print failed: {result.returncode} {result.stderr[-2000:]}")
        return "Edge/Chromium headless print"
    from weasyprint import HTML
    HTML(filename=str(html)).write_pdf(pdf)
    return "WeasyPrint"


def render_and_check(html: Path,pdf: Path,previews: Path,coverage,audit,count,bmi,moments,cov) -> dict:
    engine=_render_pdf(html,pdf)
    previews.mkdir(exist_ok=True)
    anchors=["خواب، نشانه‌های افسردگی", "رویدادها و جدول‌های احتمال",
      "شرطی، استقلال تجربی و بیز","وزن MEC و احتمال زیرگروه‌ها","حساسیت به آستانهٔ خواب",
      "مدل شمارش در گروه‌های", "شکل توزیع شاخص تودهٔ بدنی",
      "چندک‌ها، دم‌ها و دورافتاده‌های BMI","امید و واریانس نمرهٔ PHQ-9",
      "خواب و نمرهٔ PHQ-9 در دو زوج","حدود تفسیر و منابع",
      "پوشش ۱۳ الزام و راهنمای شواهد", "تعریف‌های تأییدشده و شاخص‌های خواب",
      "ممان‌های سه متغیر و توزیع‌های خواب","حساسیت گویهٔ خواب و جهت تغییر",
      "حساسیت انتخاب دادهٔ کامل و وزن‌دهی"]
    clean=lambda value: "".join(value.replace("\u200c","").split())
    pages=[]
    with fitz.open(pdf) as doc:
        texts=[page.get_text() for page in doc]
        require(len(doc)>=len(anchors),f"PDF shorter than approved sections: {len(doc)} pages")
        joined=clean(" ".join(texts))
                                                                                          
                                                                                      
        stable = ["خواب", "رویدادها", "شرطی", "احتمال زیرگروه", "آستانه", "مدل شمارش",
                  "شکل توزیع", "دورافتاده", "امید و واریانس", "در دو زوج",
                  "حدود تفسیر", "راهنمای شواهد", "تعریف", "ممان", "گویه", "حساسیت انتخاب"]
        found=[clean(a) in joined for a in stable]
        require(sum(found)>=14,"Major PDF report sections not extractable")
        require(all("\ufffd" not in t for t in texts),"PDF text contains replacement characters")
        for i,page in enumerate(doc,1):
            require(page.rect.width>0 and page.rect.height>0,"Empty PDF page geometry")
            picture=previews/f"page_{i:02d}.png"
            page.get_pixmap(dpi=115,alpha=False).save(picture)
            pages.append(dict(page=i,preview=picture.name,sha256=sha256(picture),
                              text_characters=len(texts[i-1]),image_objects=len(page.get_image_info())))
        pdf_title=doc.metadata.get("title")
    return dict(status="AUTOMATED_PASS_VISUAL_PENDING",page_count=len(pages),pdf_title=pdf_title,
                pdf_sha256=sha256(pdf),pages=pages,renderer=engine,
                section_anchors=dict(zip(anchors,found)),critical_values_checked=0,
                per_page_render_dpi=115,manual_visual_review="PENDING",
                note="Human review required. Windows render and page breaks are not yet verified in this environment.")
