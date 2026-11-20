"""Render the Work A figures and Persian report from computed results."""
from __future__ import annotations

import os
from pathlib import Path

import markdown
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter

DPI = 240
BLUE = "#174a7e"
ORANGE = "#ab4a1e"
SLEEP_LABELS = {"A-B": "Midpoint timing", "A-C": "Clock-based duration"}
FIGURES = ("01_conditional_comparison.png", "02_threshold_sensitivity.png")


def make_figures(figures: Path, probabilities: list[dict], sensitivity: list[dict], n: int) -> None:
    """Use identical axes for both sleep measures and show each group count."""
    comparison = Figure(figsize=(10.3, 4.8), dpi=DPI, layout="constrained")
    FigureCanvasAgg(comparison)
    axes = comparison.subplots(1, 2, sharey=True)
    handles = []
    for ax, pair in zip(axes, SLEEP_LABELS):
        symbol = pair[-1]
        conditions = [symbol, f"!{symbol}"]
        for mode, dx, marker, color, label in (
            ("raw", -0.09, "o", BLUE, "Raw"), ("weighted", 0.09, "s", ORANGE, "MEC weighted")
        ):
            rows = [next(r for r in probabilities if (r["pair"], r["perspective"], r["definition"])
                         == (pair, mode, f"P(A|{condition})")) for condition in conditions]
            handle, = ax.plot([dx, 1 + dx], [r["probability"] for r in rows],
                              linestyle="none", color=color, marker=marker, markersize=8, label=label)
            if ax is axes[0]:
                handles.append(handle)
            if mode == "raw":
                ax.set_xticks([0, 1], [f"≥ 1 h\nn = {rows[0]['denominator']:,}",
                                      f"< 1 h\nn = {rows[1]['denominator']:,}"])
        ax.set_title(f"{pair}  |  {SLEEP_LABELS[pair]}")
        ax.set_xlim(-0.46, 1.46)
        style_axis(ax)
    comparison.suptitle(f"PHQ-9 ≥ 10 by sleep difference  |  {n:,} complete adults",
                        fontsize=15, fontweight="bold")
    axes[0].set_ylabel("Conditional probability of PHQ-9 ≥ 10")
    axes[0].legend(handles=handles, loc="upper right", frameon=False)
    comparison.savefig(figures / FIGURES[0], dpi=DPI, facecolor="white")

    thresholds = Figure(figsize=(11.3, 5.0), dpi=DPI, layout="constrained")
    FigureCanvasAgg(thresholds)
    axes = thresholds.subplots(1, 2, sharey=True)
    for ax, pair in zip(axes, SLEEP_LABELS):
        for mode, color, marker, label in (("raw", BLUE, "o", "Raw"),
                                           ("weighted", ORANGE, "s", "MEC weighted")):
            rows = [r for r in sensitivity if (r["pair"], r["perspective"]) == (pair, mode)]
            x = list(range(len(rows)))
            for field, line, condition in (
                ("p_A_given_event", "-", "Event"),
                ("p_A_given_complement", "--", "Complement")
            ):
                ax.plot(x, [r[field] for r in rows], color=color, marker=marker,
                        linestyle=line, markersize=5, linewidth=1.7, label=f"{label} · {condition}")
            if mode == "raw":
                ticks = [f"{'≥' if r['op'] == '>=' else '>'}{r['threshold_h']:g} h\n"
                         f"{r['event_n']:,} / {r['sample_n'] - r['event_n']:,}" for r in rows]
                ax.set_xticks(x, ticks)
        ax.set_title(f"{pair}  |  {SLEEP_LABELS[pair]}")
        ax.set_xlabel("Threshold  |  n event / n complement")
        style_axis(ax)
    thresholds.suptitle(f"Threshold sensitivity  |  {n:,} complete adults",
                       fontsize=15, fontweight="bold")
    axes[0].set_ylabel("Conditional probability of PHQ-9 ≥ 10")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5, ncols=2, columnspacing=1)
    thresholds.savefig(figures / FIGURES[1], dpi=DPI, facecolor="white")


def style_axis(ax) -> None:
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 0.24)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)


def md_table(headers: tuple[str, ...], rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def pct(p) -> str:
    return "تعریف‌نشده" if p is None else f"{100*p:.3f}٪"


def pp(p) -> str:
    return "تعریف‌نشده" if p is None else f"{100*p:+.3f}"


def fmt_mass(x) -> str:
    return f"{x:,}" if isinstance(x, int) else f"{x:,.2f}"


def pcell(row: dict) -> str:
    return f"`{fmt_mass(row['numerator'])} / {fmt_mass(row['denominator'])}` → {pct(row['probability'])}"


def rel_link(target: Path, start: Path) -> str:
    return Path(os.path.relpath(target, start)).as_posix()


def report_text(report: Path, figures: Path, root: Path, run_id: str, audit: dict,
                tables: list[dict], probs: list[dict], bayes: list[dict], independence: list[dict],
                groups: list[dict], sensitivity: list[dict], antipodal: list[dict]) -> str:
    def probability(pair, mode, name):
        return next(r for r in probs if (r["pair"], r["perspective"], r["definition"]) == (pair, mode, name))

    raw_a = probability("A-B", "raw", "P(A)")
    weighted_a = probability("A-B", "weighted", "P(A)")
    n = audit["sample_main_n"]
    index = lambda target: rel_link(root / target, report)
    flow = md_table(("مرحله", "ورودی", "حذف", "مانده"), (
        (label, r["enter_n"], r["excluded_n"], r["remaining_n"])
        for label, r in zip(("افراد فایل جمعیت‌شناختی", "سن ۱۸ سال به بالا", "سن و جنس معتبر",
                             "وزن مثبت MEC", "کدهای معتبر طرح", "نه گویهٔ معتبر PHQ",
                             "چهار زمان معتبر خواب/بیداری", "دو جفت زمان با ابتدا و انتهای متمایز"),
                            audit["sample_flow"])))
    sections = [f"""# احتمال رویدادها در NHANES اوت ۲۰۲۱ تا اوت ۲۰۲۳

پروژهٔ آمار و کاربردهای آن · فاز دوم، Work A · شناسهٔ اجرا `{run_id}`

## پرسش، واحد مشاهده و نتیجهٔ اصلی

پرسش این بخش این است که فراوانی عبور از آستانهٔ نشانه‌های افسردگی در میان بزرگسالان دارای اختلاف خواب دست‌کم یک ساعت چگونه تغییر می‌کند. فرد واحد مشاهده است. در نمونهٔ مشترک {n:,} نفری، {raw_a['numerator']:,} نفر نمرهٔ PHQ-9 دست‌کم ۱۰ داشتند. نسبت خام **{pct(raw_a['probability'])}** و نسبت با وزن MEC روی همان افراد **{pct(weighted_a['probability'])}** بود. احتمال شرطی A در گروه دارای اختلاف دست‌کم یک ساعت، برای هر دو شاخص از گروه زیر یک ساعت بیشتر بود. این مقایسه توصیف همین داده‌هاست و سن و جنس را کنترل نمی‌کند.

## دامنه و تعریف رویدادها

جدول زیر مسیر شکل‌گیری نمونه از فایل {audit['master_input']['rows']:,} نفری تا گروه کامل را نشان می‌دهد. فایل بزرگسالان {audit['adult_input']['rows']:,} سطر و {audit['adult_input']['columns']} ستون دارد. هر دو زوج از همان شناسه‌های یکتا، و در هر زوج نسخهٔ خام و وزن‌دار از همان افراد استفاده می‌کنند. [حسابرسی نمونه](sample_audit.json)

{flow}

- **A:** داشتن ۹ پاسخ معتبر ۰ تا ۳ و نمرهٔ `phq9 ≥ 10`. آستانهٔ غربالگریِ نشانه‌های دو هفتهٔ اخیر بر اساس NCHS است. تشخیص بالینی نیاز به ارزیابی جداگانه دارد.
- **B:** `midpoint_diff_abs_h ≥ 1` ساعت. فاصلهٔ مطلق کوتاه‌ترین مسیر روی چرخهٔ ۲۴ ساعته بین نقاط میانی خواب روز کاری و غیرکاری. این تعریف، اصلاح بدهی خواب ندارد.
- **C:** `abs(duration_diff_clock_h) ≥ 1` ساعت. اختلاف مطلق مدت خواب اصلی روز غیرکاری و کاری، از فاصلهٔ رو به جلوی زمان خواب و بیداری روی ساعت.
- **X:** در آزمایش انتخاب یک فرد از همین مجموعه، نمرهٔ خام PHQ-9 او. این متغیر کمی گسسته از ۰ تا ۲۷ است. در انتخاب خام همهٔ افراد احتمال برابر دارند. در انتخاب وزن‌دار احتمال هر فرد متناسب با وزن اوست.

B و C از مشتق‌های ثابت فاز اول استفاده می‌کنند. فاصلهٔ نیمه‌شب با پیمانهٔ ۲۴ محاسبه شده است. `SLD012` و `SLD013` مدت‌های گرد‌شدهٔ منتشرشده‌اند و در C استفاده نشده‌اند. برای این مقایسه، یک ساعت اختلاف معیاری قابل خواندن و یکسان برای دو شاخص است. چهار تعریف از پیش تعیین‌شده بررسی شده‌اند و آستانهٔ اصلی ثابت است. [تعریف ماشینی](event_definitions.json) · [تصمیم‌های آماده‌سازی]({index('docs/PREPARATION_DECISIONS.md')})

## جدول‌های دوطرفه و احتمال‌ها

در جدول‌های دوطرفه هر سلول به شکل «شمارش افراد / مجموع وزن MEC» آمده است. علامت `!` یعنی مکمل و `D` در هر تحلیل رویداد B یا C است. احتمال خام با شمارش و احتمال وزن‌دار با جمع وزن محاسبه می‌شود.

`P(E) = mass(E) / mass(Ω)` و `P(E|F) = mass(E∩F) / mass(F)`.

در حالت خام `mass(E) = n(E)` و در حالت وزن‌دار `mass(E) = Σ_{{i∈E}} WTMEC2YR_i`. برای شرطی‌ها جمع وزن فقط در مجموعهٔ شرط وارد مخرج می‌شود. مخرج صفر، احتمال شرطیِ تعریف‌نشده می‌دهد. جدول‌ها مقدار وزن را تا دو رقم اعشار نمایش می‌دهند. [خانه‌ها و حاشیه‌ها](contingency_tables.csv) · [همهٔ احتمال‌ها با دقت ذخیره‌شده](probabilities.csv)
"""]
    for pair in SLEEP_LABELS:
        d = pair[-1]
        records = {(r["A"], r["sleep_event"]): r for r in tables if r["pair"] == pair}
        def cell(i, j):
            r = records[(i, j)]
            return f"`{fmt_mass(r['raw_count'])} / {fmt_mass(r['weighted_mass'])}`"

        pair_table = md_table(("رویداد PHQ-9", d, f"!{d}", "کل"), (
            (name, cell(a, 1), cell(a, 0), cell(a, "all")) for a, name in ((1, "A"), (0, "!A"), ("all", "کل"))
        ))
        rows = []
        for name in (f"P(A)", f"P(!A)", f"P({d})", f"P(!{d})", f"P(A&{d})", f"P(!(A&{d}))",
                     f"P(A|{d})", f"P(A|!{d})", f"P({d}|A)", f"P({d}|!A)"):
            rows.append((f"`{name.replace('|', '&#124;')}`",
                         pcell(probability(pair, "raw", name)), pcell(probability(pair, "weighted", name))))
        cond = probability(pair, "raw", f"P(A|{d})")
        rest = probability(pair, "raw", f"P(A|!{d})")
        reverse = probability(pair, "raw", f"P({d}|A)")
        w_cond = probability(pair, "weighted", f"P(A|{d})")
        w_rest = probability(pair, "weighted", f"P(A|!{d})")
        label = "جابه‌جایی نقطهٔ میانی خواب" if d == "B" else "اختلاف مدت خواب ساعت‌محور"
        sections.append(f"""### {pair} · {label}

{pair_table}

{md_table(("احتمال", "خام با صورت و مخرج", "وزن‌دار با صورت و مخرج"), rows)}

در نمونهٔ خام، از {cond['denominator']:,} فرد دارای {d}، تعداد {cond['numerator']:,} نفر A را داشتند. در میان {rest['denominator']:,} فرد بدون {d}، نسبت A برابر {pct(rest['probability'])} بود. اگر جهت شرط را عوض کنیم، از میان {reverse['denominator']:,} فرد دارای A، تعداد {reverse['numerator']:,} نفر {d} را داشتند. فاصلهٔ دو احتمال A با و بدون {d} در نمونهٔ خام {pp(cond['probability'] - rest['probability'])} واحد درصد و در نسخهٔ وزن‌دار {pp(w_cond['probability'] - w_rest['probability'])} واحد درصد است.
""")
    independence_table = md_table(("زوج", "نوع", "اشتراک", "حاصل‌ضرب حاشیه‌ها",
                                   "اختلاف اشتراک در واحد درصد", "اختلاف شرطی و حاشیه‌ای A در واحد درصد"),
        ((r["pair"], "خام" if r["perspective"] == "raw" else "وزن‌دار", pct(r["p_joint"]), pct(r["p_product"]),
          pp(r["joint_minus_product"]), pp(r["conditional_minus_marginal"])) for r in independence))
    bayes_table = md_table(("زوج", "نوع", "احتمال شرطی مستقیم", "بازسازی با بیز", "احتمال کل D",
                            "خطای مطلق بیز"),
        ((r["pair"], "خام" if r["perspective"] == "raw" else "وزن‌دار", pct(r["direct"]),
          pct(r["reconstructed"]), pct(r["p_sleep_total_probability"]), f"{abs(r['difference']):.2g}")
         for r in bayes))
    sections.append(f"""![مقایسهٔ احتمال‌های شرطی]({rel_link(figures / FIGURES[0], report)})

## استقلال در توزیع تجربی

برای هر زوج، استقلال تجربی مستلزم برابری `P(A∩D) = P(A)P(D)` است. با شرط مثبت، معادل آن برابری `P(A|D) = P(A)` است. در هر چهار محاسبه اختلاف مثبت مشاهده شد. در این توزیع‌های تجربی، مشاهدهٔ D احتمال A را بالاتر از نسبت حاشیه‌ای می‌برد. جدول اندازهٔ اختلاف را نشان می‌دهد و از این اختلاف دربارهٔ استقلال در جمعیت استنباط نمی‌شود. [شواهد عددی](independence_diagnostics.csv)

{independence_table}

## قضیهٔ بیز و احتمال کل

با مشاهدهٔ D از همین مجموعه، احتمال تجربی A با معکوس کردن جهت شرط به دست می‌آید.

`P(A|D) = P(D|A) × P(A) / P(D)`

`P(D) = P(D|A) × P(A) + P(D|!A) × P(!A)`

برای نمونه در زوج خام A–B، `P(B|A)` برابر `{probability('A-B','raw','P(B|A)')['numerator']}/{raw_a['numerator']}` است. ضرب آن در `{raw_a['numerator']}/{n}` و تقسیم بر `{probability('A-B','raw','P(B)')['numerator']}/{n}` به همان نسبت مستقیم `{probability('A-B','raw','P(A|B)')['numerator']}/{probability('A-B','raw','P(B)')['numerator']}` می‌رسد. این وارون‌سازی احتمال‌های تجربی است. قانون احتمال کل برای P(A) با افراز D و مکمل آن نیز بررسی شد. [جزئیات و باقیمانده‌های عددی](bayes_verification.csv)

{bayes_table}
""")
    age_rows = [r for r in groups if r["group_variable"] == "RIDAGEYR"]
    sex_rows = [r for r in groups if r["group_variable"] == "RIAGENDR"]
    group_table = md_table(("گروه", "تعداد A", "مخرج خام", "نسبت خام",
                            "جرم وزن‌دار A", "مجموع وزن گروه", "نسبت وزن‌دار"), (
        ({"Male": "مرد، کد ۱", "Female": "زن، کد ۲"}.get(r["label"], r["label"]), r["a_n"], r["n"],
         pct(r["p_raw"]), fmt_mass(r["a_weight"]), fmt_mass(r["weight_sum"]), pct(r["p_weighted"])) for r in groups
    ))
    cutoff_table = md_table(("زوج", "آستانه (ساعت)", "روی مرز", "تعداد D", "تعداد A و D",
                             "خام A در D", "خام A در مکمل", "وزن‌دار A در D", "وزن‌دار A در مکمل"),
        ((r["pair"], f"{'≥' if r['op'] == '>=' else '>'}{r['threshold_h']:g}", r["exact_boundary_n"],
          r["event_n"], r["joint_n"], pct(r["p_A_given_event"]), pct(r["p_A_given_complement"]),
          pct(w["p_A_given_event"]), pct(w["p_A_given_complement"]))
         for r, w in zip(sensitivity[::2], sensitivity[1::2])))
    omit_table = md_table(("زوج", "نوع", "مخرج افراد قبل", "مخرج افراد بعد", "تعداد D قبل",
                           "تعداد D بعد", "A در D قبل", "A در D بعد", "A در مکمل بعد"),
        ((r["pair"], "خام" if r["perspective"] == "raw" else "وزن‌دار", r["sample_n"], t["sample_n"],
          r["event_n"], t["event_n"], pct(r["p_A_given_event"]), pct(t["p_A_given_event"]),
          pct(t["p_A_given_complement"]))
         for r, t in zip(sensitivity, antipodal) if r["op"] == ">=" and r["threshold_h"] == 1))
    b_edge = next(r for r in sensitivity if r["pair"] == "A-B" and r["threshold_h"] == 1)
    c_edge = next(r for r in sensitivity if r["pair"] == "A-C" and r["threshold_h"] == 1)
    changes = {}
    for pair in SLEEP_LABELS:
        main_one, strict_one = [r for r in sensitivity if r["pair"] == pair
                                and r["perspective"] == "raw" and r["threshold_h"] == 1]
        changes[pair] = (pct(main_one["p_A_given_event"]), pct(strict_one["p_A_given_event"]))
    peak = max(age_rows, key=lambda r: r["p_raw"])
    low = min(age_rows, key=lambda r: r["p_raw"])
    sections.append(f"""## زیرگروه‌های سن و جنس ثبت‌شده

همهٔ گروه‌ها از نمونهٔ اصلی به دست آمده‌اند. کدهای جنس ۱ و ۲ طبق DEMO_L اسمی‌اند. سن ۸۰ در دادهٔ عمومی به معنای ۸۰ سال و بیشتر است. در جنس ثبت‌شده، نسبت خام A برای زن‌ها {pct(sex_rows[1]['p_raw'])} و برای مردها {pct(sex_rows[0]['p_raw'])} است. بیشترین نسبت خام در گروه سنی `{peak['label']}` با {pct(peak['p_raw'])} و کمترین در `{low['label']}` با {pct(low['p_raw'])} دیده شد. تفاوت‌ها توصیفی‌اند. [جدول زیرگروه‌ها](subgroup_probabilities.csv)

{group_table}

## چرا احتمال خام و MEC فرق دارند؟

نسخهٔ خام A از `{fmt_mass(raw_a['numerator'])} / {fmt_mass(raw_a['denominator'])}` و نسخهٔ وزن‌دار از `{fmt_mass(weighted_a['numerator'])} / {fmt_mass(weighted_a['denominator'])}` به دست آمد. تغییر **{pp(weighted_a['probability'] - raw_a['probability'])} واحد درصد** حاصل سهم متفاوت افراد با وزن‌های متفاوت است. مجموع وزن صورت، جرم وزنی افراد دارای A است و مخرج، مجموع وزن تمام {n:,} نفر. تمام وزن‌های این دامنه مثبت و متناهی‌اند.

SLQ در مصاحبه و DPQ در مرکز معاینهٔ سیار (MEC) جمع‌آوری شده‌اند. راهنمای CDC برای ترکیب این مؤلفه‌ها انتخاب وزن مرحلهٔ MEC را پشتیبانی می‌کند. وزن منتشرشده طراحی نمونه و تعدیلات مشارکت در MEC را منعکس می‌کند. انتخاب افراد دارای تمام گویه‌های PHQ و زمان‌های خواب شرط دیگری است. انطباق وزن MEC با آن انتخاب و نبود سوگیری ناشی از ناپاسخ گویه‌ای یا پنهان‌سازی ساعت‌ها ثابت نشده است. بنابراین عدد وزن‌دار یک نسبت توصیفی در دامنهٔ مشاهده‌شده است. جامعهٔ هدف پیمایش، جمعیت غیرنظامی خارج از مؤسسات آمریکا است. دامنهٔ هدف سؤال پروژه، اعضای ۱۸ سال و بالاتر این جمعیت‌اند.

`SDMVSTRA` و `SDMVPSU` تغییر نکردند. در این دامنه {audit['strata_n']} طبقه و {audit['stratum_psu_n']} ترکیب طبقه و PSU وجود دارد. برای تحلیل استنباطی بعدی، راهنمای CDC استفاده از متغیرهای طراحی و تعریف دامنه در طرح کامل، معمولاً با خطی‌سازی تیلور، را توضیح می‌دهد. [کدبوک DPQ]({index('docs/cdc/DPQ_L.htm')}) · [کدبوک SLQ]({index('docs/cdc/SLQ_L.htm')}) · [راهنمای وزن]({index('docs/cdc/weighting.html')}) · [راهنمای واریانس]({index('docs/cdc/variance.html')})

## حساسیت به تعریف اختلاف خواب

مخرج پایهٔ همهٔ ردیف‌ها {n:,} فرد است. برای `P(A|D)` مخرج خام تعداد D و برای مکمل، {n:,} منهای تعداد D است. جرم‌های وزنی دو شرط و مخرج کل در CSV آمده‌اند. گذار از `≥1` به `>1` برای B دقیقاً {b_edge['exact_boundary_n']:,} نفر، از جمله {b_edge['exact_boundary_a_n']:,} نفر با A، و برای C دقیقاً {c_edge['exact_boundary_n']:,} نفر، از جمله {c_edge['exact_boundary_a_n']:,} نفر با A، را به مکمل منتقل می‌کند. با همین تغییر، احتمال خام A در گروه B از {changes["A-B"][0]} به {changes["A-B"][1]} و در C از {changes["A-C"][0]} به {changes["A-C"][1]} رسید. در هر دو شاخص با سخت‌گیرانه‌تر شدن شرط، تعداد افراد گروه D کم شد و نسبت خام A در این گروه بالا رفت. [جدول حساسیت کامل](threshold_sensitivity.csv)

{cutoff_table}

![حساسیت به آستانهٔ خواب]({rel_link(figures / FIGURES[1], report)})

### حساسیت جداگانهٔ دو مورد فاصلهٔ ۱۲ ساعت

دو مورد antipodal در محاسبهٔ اصلی باقی می‌مانند. جهت این جابه‌جایی یکتا نیست و قدرمطلق آن ۱۲ ساعت است. در سناریوی حذف این دو نفر، هر دو زوج با همان مجموعهٔ کوچک‌تر و با همان چهار آستانه بازشماری شدند. جدول تغییر در آستانهٔ اصلی را نشان می‌دهد. [تمام آستانه‌ها پس از حذف](antipodal_sensitivity.csv)

{omit_table}

## محدودیت‌ها

گویهٔ `DPQ030` دربارهٔ بدخوابی یا خواب بیش از حد است. بخشی از رابطهٔ مشاهده‌شده می‌تواند به هم‌پوشانی محتوایی این گویه با شاخص‌های خواب مربوط باشد. خواب و نشانه‌ها خودگزارشی‌اند و داده مقطعی است. عوامل مخدوش‌کننده و جهت زمانی رابطه در این محاسبات مشخص نمی‌شوند. تغییر آستانه، محدودیت انتشار ساعت‌های خیلی کوتاه یا بلند و کنارگذاشتن دو زمان برابر خواب/بیداری نیز بر تعریف دامنه تأثیر دارند. [گزارش محدودیت‌ها](LIMITATIONS_FA.md) · [مسائل برای بازبینی](OPEN_QUESTIONS.md)

## منابع و شواهد

- **الزام درس:** سند پروژه، صفحات PDF ۸–۱۰، بخش ۶ و تکالیف مشترک ۱، ۲، ۳، ۴، ۹ و مسیر الف ۱ و ۴. [سند پروژه]({index('docs/phase2/spec/amarpr.pdf')}) · [ماتریس پوشش](COVERAGE_WORK_A.csv)
- **نظریهٔ احتمال:** Wonnacott & Wonnacott، *Introductory Statistics*، نسخهٔ ۱۹۶۹، فصل ۳ ص. چاپی ۳۱–۳۶ برای رویدادها و مکمل، و ص. ۴۱–۴۶ برای شرطی، بیز و استقلال (ص. PDF ۴۳–۴۸ و ۵۳–۵۸). فصل ۴، بخش ۴–۱، ص. چاپی ۵۲–۵۴ برای X گسسته (ص. PDF ۶۴–۶۶). شماره‌ها متعلق به PDF ارسالی‌اند. [فهرست منابع ارسالی]({index('docs/phase2/references/REFERENCE_MAP_FA.md')})
- **نظریهٔ احتمال:** Nolan & Speed، *Stat Labs*، پیوست B، ص. چاپی ۲۵۹–۲۶۱ (PDF ۲۶۸–۲۷۰)، متغیر تصادفی گسسته و توزیع مشترک و شرطی. [فهرست منابع ارسالی]({index('docs/phase2/references/REFERENCE_MAP_FA.md')})
- **آستانهٔ PHQ-9:** Brody & Hughes، *Depression Prevalence in Adolescents and Adults: United States, August 2021–August 2023*، NCHS Data Brief 527، آوریل ۲۰۲۵، بخش Definitions. [گزارش NCHS](https://www.cdc.gov/nchs/products/databriefs/db527.htm)
- **تعاریف داده و طرح:** کدبوک‌های DPQ_L، SLQ_L و DEMO_L، انتشار سپتامبر ۲۰۲۴. راهنمای دوره، وزن‌دهی و برآورد واریانس CDC از Snapshotهای ۳ نوامبر ۲۰۲۶. [کدبوک DEMO]({index('docs/cdc/DEMO_L.htm')}) · [راهنمای دوره]({index('docs/cdc/overview.html')})
- **حدود تعریف B:** توضیح مفهوم اختلاف نقطهٔ میانی و نقش بدهی خواب در §۳٫۱ مرور *Social Jetlag and Related Risks for Human Health*. قاعدهٔ کوتاه‌ترین فاصلهٔ دوری و آستانه‌ها قرارداد پروژه‌اند. [مرور منتشرشده](https://pmc.ncbi.nlm.nih.gov/articles/PMC8707256/)
- **روش و شواهد اجرا:** [روش‌ها](METHODS_AND_DECISIONS_FA.md) · [کنترل مستقل دادهٔ خام](independent_oracle.json) · [نتیجهٔ آزمون‌ها](TEST_RESULTS.json) · [فهرست خروجی‌ها](OUTPUT_INDEX.md)
""")
    return "\n".join(sections)


def write_report(report: Path, text: str) -> None:
    (report / "report_work_a.md").write_text(text, encoding="utf-8")
    html = markdown.markdown(text, extensions=["tables"])
                                                                                   
    page = """<!doctype html>
<html lang="fa" dir="rtl">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>گزارش Work A · احتمال رویدادها</title>
<style>
body{background:#f2f5f7;color:#162432;font:17px/1.85 Tahoma,Arial,sans-serif;margin:0}
main{max-width:1050px;margin:24px auto;padding:clamp(16px,4vw,54px);background:white}
h1,h2,h3{color:#163e5c;line-height:1.45} h2{border-bottom:1px solid #dae6ed;padding-bottom:5px}
a{color:#125987} code{direction:ltr;unicode-bidi:isolate;display:inline-block;color:#273e56}
table{border-collapse:collapse;width:100%;display:block;overflow-x:auto;margin:18px 0}
th,td{border-bottom:1px solid #dde8ee;padding:7px 10px;text-align:right}
th{background:#e7f1f6} img{max-width:100%;height:auto}
</style></head>
<body><main>
""" + html.replace("&amp;#124;", "&#124;") + "\n</main></body></html>\n"
    (report / "report_work_a.html").write_text(page, encoding="utf-8")
