from __future__ import annotations

import pandas as pd

from phase1_describe import AGE_GROUPS, FIGURE_NAMES, VARIABLES


def write_reports(root, report, figures, samples, tables):
    main = samples['sample_main']
    adult = samples['adult18']
    auxiliary = samples['sample_auxiliary_bmi_adult']
    numeric = tables['numeric_summary.csv']
    main_summary = numeric[numeric['sample'].eq('sample_main')].set_index('variable')
    weighted = tables['weighted_comparison.csv']
    phq_pair = weighted[weighted.variable.eq('phq9')].iloc[0]
    sex_pairs = weighted[weighted.estimand.eq('proportion')]
    phq = tables['phq9_distribution.csv'].query("sample == 'sample_main'").set_index('category')
    group = tables['grouped_summary.csv']
    age = group[group.variable.eq('phq9') & group.group_variable.eq('age_group')]
    bmi = numeric[numeric.variable.eq('BMXBMI')].iloc[0]
    missing = tables['missingness.csv']
    adult_missing = missing[missing['sample'].eq('adult18')].set_index('variable')
    age_text = '؛ '.join(f"{r.group}: تعداد {int(r.n_persons)}، میانگین {r.mean:.3f}، میانه {r.median:.3f}" for r in age.itertuples())
    sex_text = '؛ '.join(f"کد {i + 1}: خام {100 * r.unweighted:.3f}٪، وزن‌دار {100 * r.weighted:.3f}٪" for i, r in enumerate(sex_pairs.itertuples()))
    overlap = len(set(main.SEQN) & set(auxiliary.SEQN))
    n_antipodal = int(main.midpoint_antipodal.sum())
    n_extreme = int((main.work_duration_clock_extreme | main.free_duration_clock_extreme).sum())
    lines = [
        '# پیش‌نویس توصیفی قسمت دوم فاز اول',
        '',
        f'شناسه اجرای تازه: `{report.name}`. این متن از جدول‌های همین اجرا ساخته شده و گزارش نهایی فاز اول نیست.',
        '',
        '## یافته‌های واقعی و قابل ردیابی',
        '',
        f'۱. از {len(samples["all_prepared"]):,} فرد آماده‌شده، {len(adult):,} بزرگسال و {len(main):,} عضو نمونه اصلی داریم؛ '
        f'{len(adult) - len(main):,} بزرگسال عضو نمونه اصلی نیستند. این اختلاف را نمی‌توان فقط به یک علت گمشدگی نسبت داد. '
        'مدرک: `sample_counts.csv`؛ زنجیره خروج و علت‌ها در گزارش پذیرفته‌شده قسمت اول.',
        '',
        f'۲. میانگین نمره نه‌سؤالی نشانه‌ها {main_summary.loc["phq9", "mean"]:.3f}، '
        f'میانه {main_summary.loc["phq9", "median"]:.3f} و انحراف معیار نمونه {main_summary.loc["phq9", "sample_sd"]:.3f} است. '
        f'نمره صفر برای {int(phq.loc[0, "n"]):,} نفر ({phq.loc[0, "percent_valid"]:.3f}٪ از {len(main):,} نفر) مشاهده شد. '
        f'بیشینه مشاهده‌شده {main_summary.loc["phq9", "max"]:.0f} است؛ نمره ۲۷ با فراوانی {int(phq.loc[27, "n"]):,} نیز در جدول باقی مانده است. '
        'انباشت صفرها و میانه پایین‌تر از میانگین، گزارش هم‌زمان میانگین و میانه را مفید می‌کند. '
        'مدرک: `numeric_summary.csv` و `phq9_distribution.csv`؛ شکل `01_phq9_distribution.png`.',
        '',
        f'۳. میانگین اختلاف مدت خواب غیرکاری منهای کاری {main_summary.loc["duration_diff_clock_h", "mean"]:.3f} ساعت، '
        f'میانه {main_summary.loc["duration_diff_clock_h", "median"]:.3f} و چارک‌ها '
        f'{main_summary.loc["duration_diff_clock_h", "q1"]:.3f} و {main_summary.loc["duration_diff_clock_h", "q3"]:.3f} ساعت‌اند. '
        'این اعداد مدت دوره اصلی خواب محاسبه‌شده از ساعت‌ها را توصیف می‌کنند، نه لزوماً کل خواب شبانه‌روز. '
        'مدرک: `numeric_summary.csv`؛ شکل `02_duration_difference.png`.',
        '',
        f'۴. میانه جابه‌جایی دوری علامت‌دار نقطه میانی {main_summary.loc["midpoint_diff_signed_h", "median"]:.3f} ساعت '
        f'و میانگین قدرمطلق آن {main_summary.loc["midpoint_diff_abs_h", "mean"]:.3f} ساعت است. '
        f'{n_antipodal} جابه‌جایی دقیقاً ۱۲ساعته و {n_extreme} فرد دارای دست‌کم یک پرچم مدت حدی وجود دارد؛ '
        f'نمونه غیرمتقابل {len(samples["sample_sensitivity_nonantipodal"]):,} نفر و نمونه بدون مدت حدی '
        f'{len(samples["sample_sensitivity_no_clock_extremes"]):,} نفر دارد. هیچ‌یک از این افراد از نمونه اصلی حذف نشده‌اند. '
        'مدرک: `numeric_summary.csv`، `flag_frequency.csv` و `sample_counts.csv`؛ شکل `03_midpoint_difference.png`.',
        '',
        f'۵. خلاصه نمره به تفکیک گروه سن ثبت‌شده، با مخرج مستقل هر گروه: {age_text}. '
        'این مقایسه صرفاً توصیفی است. مدرک: `grouped_summary.csv`؛ شکل `04_phq9_age_groups.png`.',
        '',
        f'۶. روی دقیقاً {int(phq_pair.n):,} فرد مشترک، میانگین خام نمره {phq_pair.unweighted:.3f} و وزن‌دار '
        f'{phq_pair.weighted:.3f} است؛ اختلاف وزن‌دار منهای خام {phq_pair.weighted_minus_unweighted:+.3f} واحد نمره است. '
        f'مجموع وزن‌های معاینه {phq_pair.sum_weights:,.3f} است و تعداد اشخاص محسوب نمی‌شود. '
        f'برای ترکیب جنس ثبت‌شده نیز {sex_text}. '
        'مدرک: `weighted_comparison.csv`؛ شکل `05_weighted_sex.png`. تفاوت‌ها توصیف اثر وزن‌دهی‌اند و علت یا معناداری آماری را نشان نمی‌دهند.',
        '',
        f'۷. در نمونه مستقل شاخص توده بدنی {len(auxiliary):,} نفر، میانگین {bmi["mean"]:.3f}، '
        f'میانه {bmi["median"]:.3f} و انحراف معیار {bmi["sample_sd"]:.3f} کیلوگرم بر مترمربع است. '
        f'اشتراک با نمونه اصلی {overlap:,} نفر است و {len(auxiliary) - overlap:,} نفر از این نمونه عضو نمونه اصلی نیستند. '
        'توصیف این شاخص به داشتن نمره یا ساعت خواب کامل مشروط نشده است. مدرک: `numeric_summary.csv` و `weighted_comparison.csv`.',
        '',
        f'۸. در کل بزرگسالان، نمره نه‌سؤالی برای {int(adult_missing.loc["phq9", "n_missing"]):,} نفر '
        f'({adult_missing.loc["phq9", "percent_missing"]:.3f}٪) و اختلاف نقطه میانی برای '
        f'{int(adult_missing.loc["midpoint_diff_signed_h", "n_missing"]):,} نفر '
        f'({adult_missing.loc["midpoint_diff_signed_h", "percent_missing"]:.3f}٪) موجود نیست. '
        'صفر بودن گمشدگی متغیرهای اصلی در نمونه کامل‌مورد پیامد تعریف نمونه است، نه اثبات نبود سوگیری. '
        'مدرک: `missingness.csv`.',
        '',
        '## تفسیر، حدود و پیشنهاد محدود برای سؤال',
        '',
        'مطالعه مقطعی و مشاهده‌ای است؛ خواب و نشانه‌ها خودگزارشی‌اند. انتخاب نمونه کامل‌مورد و حذف موارد فاقد ساعت قابل‌استفاده می‌تواند ترکیب نمونه را تغییر دهد. '
        'وزن‌های موجود به‌تنهایی تضمین رفع عدم پاسخ به سؤال‌ها نیستند. جامعه هدف اولیه بزرگسالان جمعیت غیرنظامی غیرساکن مؤسسات آمریکاست، '
        'ولی خلاصه‌های حاضر مستقیماً افراد واجد شرایط نمونه تحلیلی را توصیف می‌کنند و تعمیم بی‌قید به همه بزرگسالان مجاز نیست.',
        '',
        'میانگین و انحراف معیار خطی اختلاف دوری فقط مختص نمایش قراردادی بازه منفی دوازده تا دوازده‌اند؛ '
        'داده‌های نزدیک دو سوی برش می‌توانند میانگین خطی گمراه‌کننده بدهند. جهت اختلاف دقیق دوازده ساعت نامعین است؛ '
        'آن را به معنی جلو یا عقب رفتن قطعی ساعت زیستی تفسیر نکنید. جدول نمونه غیرمتقابل و قدرمطلق، توصیف مکمل‌اند؛ '
        'قدر مطلق جای متغیر اصلی علامت‌دار را نگرفته است.',
        '',
        'سن ۸۰، کد گروه ۸۰ سال و بیشتر است؛ خلاصه‌های عددی سن درباره مقدار منتشرشده‌اند و میانگین سن واقعی نیستند. '
        'گروه‌های سنی این پروژه از پیش در کد ثابت شده‌اند و توصیه رسمی بهینه‌سازی واریانس محسوب نمی‌شوند. '
        'شاخص هشت‌سؤالی بدون سؤال خواب در قسمت اول موجود است؛ این شاخص نسخه استاندارد هشت‌سؤالی پرسش‌نامه نیست و اینجا جایگزین نمره اصلی نشده است.',
        '',
        'پیشنهاد برای نهایی‌سازی: سؤال را فعلاً به ارتباط دو اختلاف خواب با نمره نشانه‌ها در بزرگسالان دارای داده کامل محدود نگه دارید؛ '
        'مقایسه قدرت توضیحی باید در فاز استنباط، با تعریف مدل، سن بالاکدشده، طرح پیمایش و بررسی حساسیت به مرز دوری و مدت‌های حدی مشخص شود. '
        'توزیع صفرها و چولگی نمره ایجاب می‌کند مناسب‌بودن روش بعدی بررسی شود. توزیع‌های تک‌متغیره حاضر برتری هیچ شاخصی را اثبات نمی‌کنند. '
        'کارت پروژه عمداً تغییر داده نشده است؛ تصویب صورت نهایی سؤال و درج آن در گزارش نهایی باقی است.',
        '',
        'برای استنباط بعدی، وزن معاینه همراه با طبقه و خوشه و روش واریانس مناسب و تحلیل زیرجمعیت لازم است. '
        'در این اجرا خطای معیار، فاصله اطمینان، آزمون فرض، رگرسیون یا ادعای تشخیصی ساخته نشده است.',
        '',
        '## شرح فارسی شکل‌ها',
        '',
        '| فایل | معنا و مخرج |',
        '|---|---|',
        '| `01_phq9_distribution.png` | فراوانی نمرات صحیح صفر تا ۲۷؛ تمام اعضای نمونه اصلی. |',
        '| `02_duration_difference.png` | توزیع اختلاف علامت‌دار مدت با خط مرجع صفر؛ تمام اعضای نمونه اصلی. |',
        '| `03_midpoint_difference.png` | توزیع جابه‌جایی دوری علامت‌دار، با دو مرز بازه و توضیح ابهام ۱۲ساعته. |',
        '| `04_phq9_age_groups.png` | جعبه و میانه و پراکندگی نمره در چهار گروه؛ تعداد واقعی هر گروه زیر آن آمده است. |',
        '| `05_weighted_sex.png` | درصد دو کد جنس در همان افراد، با وزن و بدون وزن؛ محور درصد از صفر تا صد. |',
        '',
        'کدهای جنس طبق کدبوک جمعیت‌شناختی: ۱ مرد، ۲ زن. این کدها اندازه کمی نیستند. '
        'برچسب‌های داخل شکل‌ها انگلیسی‌اند تا اتصال حروف فارسی آسیب نبیند.',
    ]
    (report / 'interpretation_FA.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    methods = '''# Methods and audit contract

All data are read from the accepted preparation pointer. No XPT read, preparation rerun, imputation, recoding of existing variables, trimming or redefinition of sample flags occurs.

## Denominators and units

- `sample` is the named existing flag; `all_prepared` is the complete DEMO master. Each SEQN is one person. Main sample is a complete-case analytic sample, not a random subsample independently selected here. BMI uses `sample_auxiliary_bmi_adult` independently.
- `sample_counts.csv`: non-exclusive sample membership counts; rows must not be summed across samples.
- `categorical_frequency.csv`: `n` is category count; `frequency=n/denominator_valid`; `percent_valid=100*n/denominator_valid`; `percent_all=100*n/denominator_all`. Missing counts are repeated metadata, not extra categories. Group sums equal n_valid. Empty denominators produce NA.
- Age groups are [18,40), [40,60), [60,80), [80,81) on released integer age. 80 means 80+, not exact age; no replacement with 85 is made. Sex codes: 1 Male, 2 Female per DEMO_L codebook. No severity cutoffs or diagnostic categories are created.
- `phq9_distribution.csv`: all scores 0,...,27 retained even with count zero; cumulative_n sums counts through each score; empirical_cdf=cumulative_n/n_valid. Observed zero is never missing.
- `numeric_summary.csv`: arithmetic mean=sum(x)/n_valid; median/Q1/Q3 use numpy.quantile(method='linear'), Hyndman-Fan type 7: index=(n-1)*p and linear interpolation; sample_sd=sqrt(sum((x-mean)^2)/(n_valid-1)), ddof=1; IQR=Q3-Q1; min/max observed. SD is NA for n<2; all location statistics are NA for n=0. Statistics are unweighted and variable-wise; nonfinite observed values fail domain checks rather than becoming zero. Released top-coded age summaries do not estimate actual mean age.
- `grouped_summary.csv`: n_persons is all main-sample persons in that single group; n_valid/n_missing refer to that variable in the group; denominator_sample is total main sample, not the mean denominator. Weighted mean uses valid variable and positive finite weight within that same group, with n_weighted and sum_weights separately reported.
- `weighted_comparison.csv`: both raw and weighted summaries use the identical mask: finite x AND finite w AND w>0, with no different denominator for raw and weighted. n=n included persons, denominator_unweighted=n, sum_weights=sum(w), unweighted=sum(x)/n, weighted=sum(w*x)/sum(w), difference=weighted-unweighted. Numerators are also stored. Proportions use x=1 for the indicated recorded sex code and 0 for the other valid code, in [0,1] units; multiply by 100 for percent. An unknown code fails; missing sex is excluded rather than coded 0. Invalid weight counts with valid x and invalid/missing x are separate, non-overlapping exclusions. n_total=n+n_excluded. Weight is a sampling weight, never replication count. same_people_sha256 hashes sorted included SEQN (newline-separated, no trailing newline), making the shared set auditable; hash is not anonymization. Empty pairs return n=0, sum_weights=0, NA results. Weight/numerator overflow fails.
- `missingness.csv`: percentage=100*n_missing/denominator_sample; only prepared analytical variable availability, not inferred reasons for missingness. Adult and main universes stay separate.
- `flag_frequency.csv`: existing flags retained, counts by flag and sample; flags can overlap and counts must not be added across different flags. False means that flag is not set, not necessarily that all raw values are known. Reuse main and adult denominators shown.
- `histogram_bins.csv`: all histogram bins including zero cells; left-inclusive/right-exclusive except final bin inclusive on right. Midpoint validation excludes +12, so no +12 value enters final bin. Duration bins width .5 hours across [-24,24]; midpoint bins width .5 across [-12,12]. Figures draw all observed counts; duration display covers observed min/max plus margin. Zero references are explicit.
- `variable_dictionary.csv` records source, unit and interpretation caveat. Work/free refer to the CDC wording weekday/workday and weekend/non-workday; they do not assert employment or actual work schedule.

## Scientific restrictions

Shortest signed midpoint difference is on [-12,12). A 12h tie is conventionally represented at -12 with ambiguous direction; original antipodal flag and conservative sample are retained. Linear mean, quantiles and SD describe the chosen branch; they are not a circular mean/variance and may mislead near its cut. Magnitude summaries and nonantipodal sample are complementary, not substitutions for the signed main variable. Existing extreme-duration flags (<3 or >=14 hours) are retained with separate counts; released censored duration codes 2/14 are not treated as exact periods. No new sleep metric is derived.

All weighted results are descriptive point summaries of selected complete cases. They do not supply design-based SE, CI, p-values or reliable population generalization by themselves. Later inference needs WTMEC2YR, SDMVSTRA, SDMVPSU, an appropriate variance procedure and subpopulation analysis on the full design base. Item nonresponse may still bias results despite existing sample weights. No significance, causal or clinical diagnostic claim is made. phq_no_sleep8 is not standardized PHQ-8.

## Reproducibility and status

Each run gets an exclusive timestamp/UUID directory. Existing run directories and ZIP destinations cannot be overwritten. `COMPUTED_PENDING_VALIDATION` is not SUCCESS. Delivery runs all new tests, independently recalculates saved summaries from the prepared inputs using standard-library loops/statistics, checks percentage/group/histogram counts, opens every PNG, verifies accepted files and before/after input/code hashes, and writes a manifest of payload SHA-256 hashes. Manifest excludes itself to avoid self-reference. Delivery receipt in ZIP hashes manifest. Tests are fresh for each run. Prior preparation test evidence is not presented as a fresh rerun.

The complete project ZIP retains all original files. The review ZIP includes current descriptive outputs only, the accepted preparation pointer and summary needed as input evidence, the two required processed files, code, tests, documentation and new manifests. Historical detailed preparation reports are omitted only in review packaging and are recorded as such; they remain in the complete project. No raw XPT, virtual environment, synthetic fixture data, historical descriptive run or prior ZIP is included in review. Test fixtures exist only transiently in temporary directories.

## Primary sources

The original archived CDC codebooks and their hashes remain under docs/cdc. Existing codebooks, not guessed code semantics, determine age topcoding, sex labels and sleep questions. URLs:

- DEMO_L: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm (RIDAGEYR, RIAGENDR, WTMEC2YR)
- SLQ_L: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/SLQ_L.htm (main sleeping period, released duration censoring)
- DPQ_L: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DPQ_L.htm (nine complete scored items, 0-27)
- BMX_L: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm (measured body data)
- CDC weighting: https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx (weight selection; weights do not account for item nonresponse)
- CDC variance: https://wwwn.cdc.gov/nchs/nhanes/tutorials/varianceestimation.aspx (strata/PSU, complex design and subpopulation inference)
- Course requirements: docs/part2/amarpr.pdf, PDF pp. 6-8. Final PDF and GitHub tag are pending.
'''
    (report / 'methods.md').write_text(methods, encoding='utf-8')
    pointer = root / 'reports/phase1/preparation/latest.json'
    prep = root / 'reports/phase1/preparation' / __import__('json').loads(pointer.read_text(encoding='utf-8-sig'))['run_id']
    prep_rel = prep.relative_to(root).as_posix()
    coverage = [
        ('مشترک۱', '۶', 'منشأ و جمع‌آوری', 'قسمت اول انجام شده', 'docs/PREPARATION_DECISIONS.md; data/README.md; ' + prep_rel + '/provenance.csv'),
        ('مشترک۲', '۶', 'واحد و ساختار', 'قسمت اول انجام شده', prep_rel + '/structure.csv; ' + prep_rel + '/identifier_audit.csv'),
        ('مشترک۳', '۶', 'نمونه‌گیری و تعمیم', 'قسمت اول انجام شده', 'docs/PREPARATION_DECISIONS.md; PROJECT_CARD.md; ' + prep_rel + '/survey_design_summary.csv'),
        ('مشترک۴', '۶', 'مقیاس متغیرها', 'قسمت اول انجام شده', prep_rel + '/raw_variable_dictionary.csv; ' + prep_rel + '/derived_variable_semantics.csv'),
        ('مشترک۵', '۶', 'ممیزی کیفیت', 'قسمت اول انجام شده', prep_rel + '/checks.csv; ' + prep_rel + '/raw_quality.csv; ' + prep_rel + '/merged_quality.csv'),
        ('مشترک۶', '۶', 'فراوانی و توزیع تجربی', 'این قسمت تولید شده', 'categorical_frequency.csv; phq9_distribution.csv; interpretation_FA.md'),
        ('مشترک۷', '۶', 'مرکز و پراکندگی', 'این قسمت تولید شده', 'numeric_summary.csv; methods.md'),
        ('مشترک۸', '۶–۷', 'مصورسازی درست', 'این قسمت تولید شده', '; '.join(FIGURE_NAMES)),
        ('مشترک۹', '۷', 'مقایسه توصیفی گروه‌ها', 'این قسمت تولید شده', 'grouped_summary.csv; 04_phq9_age_groups.png'),
        ('مشترک۱۰-پیشنهاد', '۷', 'پیشنهاد محدودسازی سؤال', 'این قسمت تولید شده', 'interpretation_FA.md'),
        ('مشترک۱۰-نهایی', '۷', 'تصویب و درج سؤال نهایی', 'برای گزارش نهایی/تحویل GitHub باقی است', 'PROJECT_CARD.md unchanged; final confirmation/report pending'),
        ('الف۱', '۷', 'کلید و ادغام', 'قسمت اول انجام شده', prep_rel + '/joins.csv; ' + prep_rel + '/pairwise_coverage.csv'),
        ('الف۲', '۷', 'وزن و طرح', 'قسمت اول انجام شده', prep_rel + '/weight_states.csv; ' + prep_rel + '/survey_design_psu_cells.csv; docs/PREPARATION_DECISIONS.md'),
        ('الف۳', '۷', 'مقایسه خام و وزن‌دار', 'این قسمت تولید شده', 'weighted_comparison.csv; 05_weighted_sex.png; methods.md'),
        ('الف۴', '۷', 'جامعه تحلیلی و خروج‌ها', 'قسمت اول انجام شده', prep_rel + '/sample_flow.csv; ' + prep_rel + '/sample_counts.csv; ' + prep_rel + '/sample_exclusion_flags.csv'),
        ('خروجی-PDF', '۸', 'گزارش رسمی', 'برای گزارش نهایی/تحویل GitHub باقی است', 'reports/phase1.pdf not produced'),
        ('خروجی-کارت', '۸', 'کارت پروژه', 'قسمت اول انجام شده', 'PROJECT_CARD.md; final question approval pending'),
        ('خروجی-کد', '۸', 'کد بازتولیدپذیر قسمت دوم', 'این قسمت تولید شده', 'src/phase1_describe.py; scripts/phase1_part2_delivery.py; tests/test_phase1_describe.py'),
        ('خروجی-راهنما', '۸', 'افزوده راهنما', 'این قسمت تولید شده', 'README.md; docs/part2/RUN_PART2_FA.md'),
        ('خروجی-GitHub', '۸', 'تحویل و برچسب فاز', 'برای گزارش نهایی/تحویل GitHub باقی است', 'phase-1 tag and GitHub delivery not performed'),
    ]
    pd.DataFrame(coverage, columns=['requirement', 'pdf_pages', 'description_FA', 'status_FA', 'evidence']).to_csv(report / 'requirements_coverage.csv', index=False, encoding='utf-8-sig')
    coverage_text = ['# ماتریس پوشش الزامات صفحات ۶ تا ۸', '',
                     'مدارک قسمت اول در پروژه کامل حفظ شده‌اند؛ در بسته بازبینی کوچک، گزارش‌های تفصیلی قدیمی به‌عنوان خروجی تازه ارائه نمی‌شوند. '
                     'موارد مسیرهای ب و ج به پروژه مسیر الف مربوط نیستند. موارد انجام‌شده این قسمت پس از قبولی کنترل اجرا قابل پذیرش‌اند.', '',
                     '| مورد | صفحه | شرح | وضعیت | مدرک |', '|---|---|---|---|---|']
    coverage_text.extend('| ' + ' | '.join(row) + ' |' for row in coverage)
    (report / 'requirements_coverage_FA.md').write_text('\n'.join(coverage_text) + '\n', encoding='utf-8')
