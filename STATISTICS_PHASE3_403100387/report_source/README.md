# بازسازی گزارش فاز سوم

گزارش نهایی `reports/phase3.pdf` از داده‌های تجمیعی اجرای واقعی در `reports/phase3/` ساخته شده است. برای بازسازی از ریشه پروژه در Linux با Cairo/Pango، librsvg، قلم‌های Noto Sans Arabic و Noto Kufi Arabic و کتابخانه‌های Python matplotlib، NumPy، pandas و PyMuPDF:

```sh
python report_source/source/report.py reports/phase3 preview/phase3.pdf
python report_source/source/verify_report.py reports/phase3 preview/phase3.pdf
```

برای بازسازی شکل توازن (اختیاری)، از `python report_source/source/plot_balance.py reports/phase3 preview/figures` استفاده کنید. شکل حاضر از قبل در فایل‌های تحویلی موجود است؛ بازسازی را در preview انجام دهید تا فایل اصلی تغییر نکند. برای تطبیق گزارش ثابت، از شکل‌های موجود استفاده کنید. کد گزارش فقط مقادیر تجمیعی را می‌خواند، نه داده فردی. فرمول‌ها برداری و با Computer Modern Math حروف‌چینی شده‌اند. PDF نهایی از نظر متن و رندر کنترل شده است.
