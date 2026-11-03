# منشأ فایل‌های خام

منبع: CDC / NCHS، NHANES August 2021–August 2023. برای بازیابی، فقط از این سه مسیر موجود در راهنمای رسمی درس شروع کنید:

1. صفحه دوره: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023
2. فهرست فایل‌ها: https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Cycle=2021-2023
3. راهنمای طرح نمونه‌گیری و تحلیل: https://wwwn.cdc.gov/nchs/NHANES/continuousnhanes/overviewbrief.aspx?cycle=2021-2023

| فایل | بخش CDC | کاربرد |
|---|---|---|
| `DEMO_L.xpt` | Demographics | شناسه، سن، جنس و متغیرهای طرح نمونه‌گیری |
| `SLQ_L.xpt` | Questionnaire — Sleep Disorders | خواب روزهای کاری و غیرکاری |
| `DPQ_L.xpt` | Questionnaire — Mental Health / Depression Screener | نشانه‌های افسردگی |
| `OCQ_L.xpt` | Questionnaire — Occupation | حساسیت به وضعیت اشتغال |
| `BMX_L.xpt` | Examination — Body Measures | BMI برای فاز دوم |

فایل‌ها با `SEQN` اتصال داده می‌شوند. فایل `SHA256SUMS.txt` اثرانگشت نسخه‌های موجود در این بسته است؛ اثرانگشت مستقل منتشرشده توسط CDC نیست و به‌تنهایی اصالت منبع را اثبات نمی‌کند.

**راهنمای کلیک برای بازدریافت:** در صفحه دوره، زیر **Data, Documentation, Codebooks** بخش مربوط را باز کنید. در جدولِ آن بخش، نام فایل/موضوع بالا را پیدا کنید و لینک ستون **Data File** (با پسوند `.XPT`) را انتخاب کنید، نه لینک **Doc File**.


## آماده‌سازی محلی

کد آماده‌سازی و ممیزی اکنون در `src/phase1_prepare.py` است. داده‌های آماده در `data/processed/<run-id>/` قرار می‌گیرند و همهٔ افراد مبنا حفظ می‌شوند. فایل `reports/phase1/preparation/latest.json` به آخرین اجرای کامل اشاره می‌کند. راهنمای اجرای دقیق و سیاست برخورد با گمشدگی و صفرها در `PREPARATION_README_FA.md` و `docs/PREPARATION_DECISIONS.md` آمده است. تاریخ بازیابی مستقل و اثرانگشت مستندات در `docs/cdc/` ثبت شده‌اند؛ این تاریخ لزوماً تاریخ اولیهٔ دریافت بستهٔ کاربر نیست.
