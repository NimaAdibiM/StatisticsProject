from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path, PureWindowsPath
import platform
import re
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGE_GROUPS = ('18-39', '40-59', '60-79', '80+')
SEX_GROUPS = {1: 'Male (code 1)', 2: 'Female (code 2)'}
VARIABLES = {
    'phq9': ('score', 'Nine valid items; 0-27; no clinical diagnosis'),
    'duration_diff_clock_h': ('hours', 'Free-day minus workday clock-derived main sleep period'),
    'midpoint_diff_signed_h': ('hours', 'Shortest signed circular shift [-12,12); linear summaries depend on cut'),
    'midpoint_diff_abs_h': ('hours', 'Magnitude of shortest circular shift; 12-hour direction ambiguous'),
    'work_duration_clock_h': ('hours', 'Clock-derived main sleep period on workdays; flagged extremes retained'),
    'free_duration_clock_h': ('hours', 'Clock-derived main sleep period on free days; flagged extremes retained'),
    'RIDAGEYR': ('released_years', '80 represents 80+; summaries describe top-coded released age'),
    'BMXBMI': ('kg/m^2', 'Independent auxiliary adult BMI sample; not conditional on main sample'),
}
FLAGS = ('work_duration_clock_extreme', 'free_duration_clock_extreme', 'midpoint_antipodal',
         'work_duration_censored', 'free_duration_censored')
SAMPLE_FLAGS = ('adult18', 'sample_main', 'sample_auxiliary_bmi_adult',
                'sample_sensitivity_nonantipodal', 'sample_sensitivity_no_clock_extremes',
                'sample_sensitivity_typical_sleep')
TABLE_NAMES = ('sample_counts.csv', 'categorical_frequency.csv', 'phq9_distribution.csv',
               'numeric_summary.csv', 'grouped_summary.csv', 'weighted_comparison.csv',
               'flag_frequency.csv', 'missingness.csv', 'histogram_bins.csv', 'variable_dictionary.csv')
FIGURE_NAMES = ('01_phq9_distribution.png', '02_duration_difference.png',
                '03_midpoint_difference.png', '04_phq9_age_groups.png', '05_weighted_sex.png')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def project_path(root, value):
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('Invalid project-relative path')
    windows = PureWindowsPath(value)
    normalized = value.replace('\\', '/')
    parts = normalized.split('/')
    if windows.drive or windows.root or normalized.startswith('/') or any(p in ('', '.', '..') for p in parts):
        raise ValueError('Unsafe project-relative path: ' + value)
    target = Path(root).joinpath(*parts).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError('Path escapes project')
    return target


def numeric(values):
    return pd.to_numeric(pd.Series(values, copy=False), errors='raise').astype(float)


def check_domain(values, kind):
    x = numeric(values)
    observed = x.notna()
    valid = np.isfinite(x)
    if kind == 'phq9':
        valid &= x.between(0, 27) & x.mod(1).eq(0)
    elif kind == 'RIAGENDR':
        valid &= x.isin([1, 2])
    elif kind == 'RIDAGEYR':
        valid &= x.between(0, 80) & x.mod(1).eq(0)
    elif kind == 'midpoint_diff_signed_h':
        valid &= x.ge(-12) & x.lt(12)
    elif kind == 'midpoint_diff_abs_h':
        valid &= x.between(0, 12)
    elif kind in ('work_duration_clock_h', 'free_duration_clock_h'):
        valid &= x.gt(0) & x.lt(24)
    if (observed & ~valid).any():
        raise ValueError('Invalid domain: ' + kind)
    return x


def age_groups(values):
    x = check_domain(values, 'RIDAGEYR')
    return pd.cut(x, [18, 40, 60, 80, 81], right=False, labels=AGE_GROUPS)


def sex_groups(values):
    return check_domain(values, 'RIAGENDR').map(SEX_GROUPS)


def summary(values):
    x = numeric(values)
    if (x.notna() & ~np.isfinite(x)).any():
        raise ValueError('Non-finite observed value')
    v = x.dropna().to_numpy()
    n = len(v)
    q = np.quantile(v, [.25, .5, .75], method='linear') if n else [np.nan] * 3
    return dict(n_total=len(x), n_valid=n, n_missing=len(x) - n,
                mean=float(np.mean(v)) if n else np.nan, median=q[1],
                sample_sd=float(np.std(v, ddof=1)) if n > 1 else np.nan,
                q1=q[0], q3=q[2], iqr=q[2] - q[0],
                min=float(np.min(v)) if n else np.nan, max=float(np.max(v)) if n else np.nan)


def weighted_pair(values, weights, ids=None):
    labeled = [(name, item.index) for name, item in (('values', values), ('weights', weights), ('ids', ids))
               if isinstance(item, pd.Series)]
    if len(labeled) > 1:
        first_name, first_index = labeled[0]
        for name, index in labeled[1:]:
            if not first_index.equals(index):
                raise ValueError('Misaligned Series indices: ' + first_name + ' vs ' + name)
    x = numeric(values).to_numpy()
    w = numeric(weights).to_numpy()
    if len(x) != len(w):
        raise ValueError('Values and weights length mismatch')
    if ids is not None and len(ids) != len(x):
        raise ValueError('IDs length mismatch')
    valid_value = np.isfinite(x)
    valid_weight = np.isfinite(w) & (w > 0)
    keep = valid_value & valid_weight
    n = int(keep.sum())
    xv, wv = x[keep], w[keep]
    sw = float(wv.sum())
    if not np.isfinite(sw):
        raise ValueError('Weight sum overflow')
    weighted_numerator = float(np.dot(xv, wv)) if n else 0.
    numerator = float(xv.sum()) if n else 0.
    if not np.isfinite(weighted_numerator) or not np.isfinite(numerator):
        raise ValueError('Numerator overflow')
    raw = numerator / n if n else np.nan
    weighted = weighted_numerator / sw if sw else np.nan
    selected = np.asarray(ids)[keep] if ids is not None else np.flatnonzero(keep)
    digest = hashlib.sha256('\n'.join(str(v) for v in sorted(selected.tolist())).encode('utf-8')).hexdigest()
    return dict(n_total=len(x), n=n, n_excluded=len(x) - n,
                n_invalid_or_missing_value=int((~valid_value).sum()),
                n_invalid_weight_with_valid_value=int((valid_value & ~valid_weight).sum()),
                denominator_unweighted=n, sum_weights=sw, numerator_unweighted=numerator,
                numerator_weighted=weighted_numerator, unweighted=raw, weighted=weighted,
                weighted_minus_unweighted=weighted - raw, same_people_sha256=digest,
                weight_variable='WTMEC2YR', variance_estimation='none')


def frequency(values, categories, sample_name, variable):
    categories = tuple(categories)
    if len(set(categories)) != len(categories):
        raise ValueError('Duplicate categories: ' + variable)
    x = pd.Series(values, copy=False)
    valid = x.notna()
    if (~x[valid].isin(categories)).any():
        raise ValueError('Unknown category: ' + variable)
    nvalid = int(valid.sum())
    rows = []
    for category in categories:
        n = int(x.eq(category).sum())
        rows.append(dict(sample=sample_name, variable=variable, category=category, n=n,
                         n_total=len(x), n_valid=nvalid, n_missing=len(x) - nvalid,
                         denominator_valid=nvalid, frequency=n / nvalid if nvalid else np.nan,
                         percent_valid=100 * n / nvalid if nvalid else np.nan,
                         denominator_all=len(x), percent_all=100 * n / len(x) if len(x) else np.nan,
                         weighting='unweighted'))
    return rows


def bool_column(frame, column):
    series = frame[column]
    if not series.isin([True, False, 'True', 'False']).all():
        raise ValueError('Missing/invalid boolean: ' + column)
    return series.map({True: True, False: False, 'True': True, 'False': False}).astype(bool)


def verify_part1(root):
    spec = json.loads((Path(root) / 'docs/part2/part1_reference_hashes.json').read_text(encoding='utf-8'))
    omitted = []
    review = Path(root) / 'PART2_REVIEW_RECEIPT.json'
    review_mode = review.is_file() and json.loads(review.read_text(encoding='utf-8')).get('package_kind') == 'part2_review'
    for entry in spec['files']:
        path = project_path(root, entry['path'])
        if not path.is_file():
            if review_mode and entry['path'].startswith(('reports/phase1/preparation/', 'reports/phase1/source_checks/', 'reports/phase1/test_runs/')) and entry['path'].endswith(('.csv', '.json', '.txt')) and path.name not in ('latest.json', 'summary.json'):
                omitted.append(entry['path'])
                continue
            raise ValueError('Missing accepted file: ' + entry['path'])
        if entry['path'] == 'README.md':
            content = path.read_bytes()[:entry['bytes']]
            actual = hashlib.sha256(content).hexdigest()
        else:
            actual = sha256(path)
        if actual != entry['sha256']:
            raise ValueError('Accepted file changed: ' + entry['path'])
    return dict(status='PASS', original_files_checked=len(spec['files']) - len(omitted), historical_reports_omitted=omitted,
                exception='README.md original byte prefix retained; one appended section allowed')


def load_prepared(root):
    root = Path(root).resolve()
    pointer_path = root / 'reports/phase1/preparation/latest.json'
    pointer = json.loads(pointer_path.read_text(encoding='utf-8-sig'))
    run_id = pointer['run_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid preparation run ID')
    processed = project_path(root, pointer['processed'])
    report = project_path(root, pointer['report'])
    if processed != root / 'data/processed' / run_id or report != root / 'reports/phase1/preparation' / run_id:
        raise ValueError('Preparation pointer paths do not match run ID')
    summary_path = report / 'summary.json'
    accepted = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    if accepted['status'] not in ('PASS', 'PASS_WITH_WARNINGS') or accepted['checks'].get('FAIL', 0):
        raise ValueError('Preparation not accepted')
    entries = {project_path(root, e['path']): e for e in accepted['prepared']}
    inputs = [pointer_path, summary_path]
    frames = []
    for name in ('nhanes_prepared_all.csv.gz', 'nhanes_prepared_adult18.csv.gz'):
        path = processed / name
        if path not in entries or sha256(path) != entries[path]['sha256']:
            raise ValueError('Prepared data SHA-256 mismatch: ' + name)
        inputs.append(path)
        frame = pd.read_csv(path, float_precision='round_trip', keep_default_na=False, na_values=['NA'])
        for c in (*SAMPLE_FLAGS, *FLAGS):
            frame[c] = bool_column(frame, c)
        for c in (*VARIABLES, 'RIAGENDR'):
            check_domain(frame[c], c)
        if frame.SEQN.isna().any() or not frame.SEQN.is_unique or not frame.SEQN.mod(1).eq(0).all():
            raise ValueError('Invalid or duplicate SEQN')
        frames.append(frame)
    all_data, adults = frames
    pd.testing.assert_frame_equal(all_data.loc[all_data.adult18].reset_index(drop=True), adults, check_dtype=False)
    samples = select_samples(all_data)
    counts = {name: len(frame) for name, frame in samples.items()}
    expected = dict(all_prepared=11933, adult18=8153, sample_main=5340, sample_auxiliary_bmi_adult=6235)
    for name, n in expected.items():
        if counts[name] != n:
            raise ValueError(f'Accepted count mismatch: {name}: {counts[name]} != {n}')
    main = samples['sample_main']
    if main.SDMVSTRA.nunique() != 15 or len(main[['SDMVSTRA', 'SDMVPSU']].drop_duplicates()) != 30:
        raise ValueError('Main survey cells mismatch')
    for name in ('sample_main', 'sample_auxiliary_bmi_adult'):
        d = samples[name]
        if not (np.isfinite(d.WTMEC2YR) & d.WTMEC2YR.gt(0)).all():
            raise ValueError('Invalid accepted sample weights: ' + name)
    if main[list(VARIABLES)[:-1]].isna().any().any() or not main.RIAGENDR.isin([1, 2]).all():
        raise ValueError('Incomplete accepted main sample')
    if not main.midpoint_antipodal.equals(pd.Series(np.isclose(main.midpoint_diff_signed_h.abs(), 12, atol=1e-10, rtol=0), index=main.index, name='midpoint_antipodal')):
        raise ValueError('Antipodal flag mismatch')
    if not np.allclose(main.midpoint_diff_abs_h, main.midpoint_diff_signed_h.abs(), rtol=0, atol=1e-10):
        raise ValueError('Midpoint magnitude mismatch')
    for c in SAMPLE_FLAGS[1:]:
        if (all_data[c] & ~all_data.adult18).any():
            raise ValueError('Non-adult member: ' + c)
    if not all_data.sample_sensitivity_nonantipodal.equals(all_data.sample_main & ~all_data.midpoint_antipodal):
        raise ValueError('Nonantipodal sample mismatch')
    return all_data, samples, inputs, pointer


def select_samples(data):
    return {'all_prepared': data, **{name: data.loc[bool_column(data, name)] for name in SAMPLE_FLAGS}}


def build_tables(samples):
    frequencies, phq, summaries, grouped, weighted, flags, missing = [], [], [], [], [], [], []
    counts = [dict(sample=name, n=len(d), selection='all rows' if name == 'all_prepared' else 'accepted flag: ' + name,
                   denominator_all=len(samples['all_prepared']), denominator_adult=len(samples['adult18'])) for name, d in samples.items()]
    for name in ('adult18', 'sample_main'):
        d = samples[name]
        frequencies.extend(frequency(sex_groups(d.RIAGENDR), list(SEX_GROUPS.values()), name, 'RIAGENDR'))
        frequencies.extend(frequency(age_groups(d.RIDAGEYR), AGE_GROUPS, name, 'age_group'))
        distribution = frequency(check_domain(d.phq9, 'phq9'), range(28), name, 'phq9')
        cumulative = 0
        for row in distribution:
            cumulative += row['n']
            row['cumulative_n'] = cumulative
            row['empirical_cdf'] = cumulative / row['n_valid'] if row['n_valid'] else np.nan
        phq.extend(distribution)
        for flag in FLAGS:
            flags.extend(frequency(bool_column(d, flag), [False, True], name, flag))
    for name in ('adult18', 'sample_main', 'sample_sensitivity_nonantipodal', 'sample_sensitivity_no_clock_extremes'):
        for variable, (unit, caveat) in VARIABLES.items():
            if variable == 'BMXBMI':
                continue
            summaries.append(dict(sample=name, variable=variable, unit=unit, denominator_sample=len(samples[name]),
                                  weighting='unweighted', quantile_method='numpy_linear_type7', note=caveat,
                                  **summary(samples[name][variable])))
    bmi = samples['sample_auxiliary_bmi_adult']
    summaries.append(dict(sample='sample_auxiliary_bmi_adult', variable='BMXBMI', unit='kg/m^2',
                          denominator_sample=len(bmi), weighting='unweighted', quantile_method='numpy_linear_type7',
                          note=VARIABLES['BMXBMI'][1], **summary(bmi.BMXBMI)))
    for name in ('adult18', 'sample_main', 'sample_auxiliary_bmi_adult'):
        d = samples[name]
        variables = ['BMXBMI'] if name == 'sample_auxiliary_bmi_adult' else list(VARIABLES)[:-1]
        for variable in variables:
            result = summary(d[variable])
            missing.append(dict(sample=name, variable=variable, denominator=len(d), n_valid=result['n_valid'],
                                n_missing=result['n_missing'], percent_missing=100 * result['n_missing'] / len(d) if len(d) else np.nan))
    main = samples['sample_main']
    for variable in ('phq9', 'duration_diff_clock_h', 'midpoint_diff_signed_h', 'midpoint_diff_abs_h'):
        for group_variable, labels, categories in (
            ('RIAGENDR', sex_groups(main.RIAGENDR), list(SEX_GROUPS.values())),
            ('age_group', age_groups(main.RIDAGEYR), AGE_GROUPS),
        ):
            for category in categories:
                group = main.loc[labels.eq(category)]
                pair = weighted_pair(group[variable], group.WTMEC2YR, group.SEQN)
                grouped.append(dict(sample='sample_main', group_variable=group_variable, group=category,
                                    variable=variable, unit=VARIABLES[variable][0], n_persons=len(group),
                                    denominator_sample=len(main), **summary(group[variable]),
                                    n_weighted=pair['n'], sum_weights=pair['sum_weights'],
                                    weighted_mean=pair['weighted'], same_people_sha256=pair['same_people_sha256']))
    for name, variables in (('sample_main', ('phq9', 'duration_diff_clock_h', 'midpoint_diff_signed_h', 'midpoint_diff_abs_h')),
                            ('sample_auxiliary_bmi_adult', ('BMXBMI',))):
        d = samples[name]
        for variable in variables:
            weighted.append(dict(sample=name, estimand='mean', variable=variable, category='',
                                 unit=VARIABLES[variable][0], **weighted_pair(d[variable], d.WTMEC2YR, d.SEQN)))
    for code, label in SEX_GROUPS.items():
        values = main.RIAGENDR.eq(code).astype(float).where(main.RIAGENDR.notna())
        weighted.append(dict(sample='sample_main', estimand='proportion', variable='RIAGENDR', category=label,
                             unit='proportion_0_to_1', **weighted_pair(values, main.WTMEC2YR, main.SEQN)))
    return {name: pd.DataFrame(rows) for name, rows in (
        ('sample_counts.csv', counts), ('categorical_frequency.csv', frequencies), ('phq9_distribution.csv', phq),
        ('numeric_summary.csv', summaries), ('grouped_summary.csv', grouped), ('weighted_comparison.csv', weighted),
        ('flag_frequency.csv', flags), ('missingness.csv', missing),
        ('variable_dictionary.csv', [dict(variable=v, unit=u, definition=note, source='BMX_L' if v == 'BMXBMI' else 'DPQ_L' if v == 'phq9' else 'DEMO_L' if v == 'RIDAGEYR' else 'SLQ_L') for v, (u, note) in VARIABLES.items()]))}


def make_figures(samples, tables, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'figure.facecolor': 'white'})
    main = samples['sample_main']
    color, accent = '#215E82', '#D47A36'
    histogram_rows = []

    def canvas(title, footnote):
        fig, ax = plt.subplots(figsize=(9, 5.8))
        fig.subplots_adjust(left=.11, right=.97, bottom=.22, top=.83)
        fig.suptitle(title, x=.11, y=.97, ha='left', fontsize=15, fontweight='bold')
        ax.set_title(f'NHANES Aug 2021-Aug 2023 | sample_main | n = {len(main):,}', loc='left', fontsize=10, pad=14, fontweight='normal')
        fig.text(.11, .04, footnote, fontsize=9, va='bottom')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        return fig, ax

    def save(fig, name):
        fig.savefig(destination / name, dpi=220)
        plt.close(fig)

    phq = tables['phq9_distribution.csv'].query("sample == 'sample_main'")
    fig, ax = canvas('Observed PHQ-9 scores', f'Unweighted counts; valid score denominator = {int(phq.n.sum()):,}.\nAll integer scores 0-27 are displayed; this is a symptom score, not a diagnosis.')
    ax.bar(phq.category, phq.n, color=color, width=.85)
    ax.set(xlabel='PHQ-9 total score (0-27)', ylabel='Persons (count)', xlim=(-.6, 27.6), ylim=(0, None))
    ax.set_xticks(range(0, 28, 3))
    save(fig, FIGURE_NAMES[0])
    for variable, edges, title, label, note, file in (
        ('duration_diff_clock_h', np.arange(-24, 24.5, .5), 'Difference in main sleep-period duration', 'Free-day minus workday duration (hours)',
         'Unweighted counts; 0.5-hour bins; zero means equal durations.\nClock-derived periods; existing extreme-duration flags are retained.', FIGURE_NAMES[1]),
        ('midpoint_diff_signed_h', np.arange(-12, 12.5, .5), 'Signed circular shift in sleep midpoint', 'Shortest free-day minus workday midpoint shift (hours)',
         'Unweighted counts; 0.5-hour bins; domain [-12, 12); +12 is excluded.\nExactly 12-hour shifts are stored at -12; their direction is ambiguous.', FIGURE_NAMES[2]),
    ):
        fig, ax = canvas(title, note)
        values = main[variable].dropna().to_numpy()
        counts, bins, _ = ax.hist(values, bins=edges, color=color, edgecolor='white', linewidth=.4)
        for i, count in enumerate(counts):
            histogram_rows.append(dict(sample='sample_main', variable=variable, bin_left=bins[i], bin_right=bins[i + 1],
                                       interval='[left,right)' if i < len(counts) - 1 else '[left,right]',
                                       n=int(count), denominator_valid=len(values), weighting='unweighted'))
        ax.axvline(0, color=accent, linewidth=1.5, label='Zero difference')
        if variable == 'midpoint_diff_signed_h':
            ax.set_xlim(-12, 12)
            ax.set_xticks(np.arange(-12, 13, 3))
            ax.axvline(-12, color=accent, linestyle=':', linewidth=1)
            ax.axvline(12, color=accent, linestyle=':', linewidth=1)
        else:
            ax.set_xlim(min(-1, np.floor(values.min()) - .5), max(1, np.ceil(values.max()) + .5))
        ax.set(xlabel=label, ylabel='Persons (count)', ylim=(0, None))
        ax.legend(frameon=False, fontsize=9)
        save(fig, file)
    fig, ax = canvas('PHQ-9 by released age group', 'Unweighted boxes: median, Q1/Q3; whiskers within 1.5 IQR; points = remaining observations.\n80+ is a separate top-coded category. No hypothesis tests or uncertainty intervals.')
    ages = age_groups(main.RIDAGEYR)
    values = [main.loc[ages.eq(group), 'phq9'].to_numpy() for group in AGE_GROUPS]
    artists = ax.boxplot(values, patch_artist=True, flierprops={'markersize': 2, 'alpha': .3}, medianprops={'color': accent, 'linewidth': 2})
    for box in artists['boxes']:
        box.set(facecolor=color, alpha=.6)
    ax.set_xticks(range(1, 5), [f'{group}\nn = {len(v):,}' for group, v in zip(AGE_GROUPS, values)])
    ax.set(xlabel='Released age group (years)', ylabel='PHQ-9 total score', ylim=(-.7, 27.7))
    save(fig, FIGURE_NAMES[3])
    pairs = tables['weighted_comparison.csv'].query("estimand == 'proportion'")
    if pairs.empty or pairs.n.nunique() != 1:
        raise ValueError('Inconsistent denominator across recorded-sex weighted pairs')
    fig, ax = canvas('Recorded sex: unweighted and MEC-weighted shares', f'Identical persons in both summaries; n = {int(pairs.n.iloc[0]):,}; denominator = all valid recorded sex codes.\nWeights: WTMEC2YR, positive and finite. Descriptive proportions only; no survey SE/CI.')
    locations = np.arange(len(pairs))
    for shift, column, label, c in ((-.19, 'unweighted', 'Unweighted', color), (.19, 'weighted', 'MEC-weighted', accent)):
        bars = ax.bar(locations + shift, 100 * pairs[column], .36, label=label, color=c)
        ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=10)
    ax.set_xticks(locations, pairs.category)
    ax.set(xlabel='Recorded sex (CDC codes)', ylabel='Share of same sample (%)', ylim=(0, 100))
    ax.legend(frameon=False, loc='upper right')
    save(fig, FIGURE_NAMES[4])
    tables['histogram_bins.csv'] = pd.DataFrame(histogram_rows)


def allocate_run(root, run_id=None):
    run_id = run_id or datetime.now(timezone.utc).strftime('describe_%Y%m%dT%H%M%S_%fZ_') + uuid.uuid4().hex[:8]
    if not re.fullmatch(r'describe_[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid descriptive run ID')
    report = Path(root) / 'reports/phase1/descriptive' / run_id
    figures = Path(root) / 'figures/phase1/descriptive' / run_id
    if report.exists() or figures.exists():
        raise FileExistsError('Run already exists; no overwrite: ' + run_id)
    report.mkdir(parents=True, exist_ok=False)
    figures.mkdir(parents=True, exist_ok=False)
    return run_id, report, figures


def compute_run(root=ROOT, run_id=None):
    root = Path(root).resolve()
    run_id, report, figures = allocate_run(root, run_id)
    write_json(report / 'run_status.json', dict(status='RUNNING', run_id=run_id, started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        preservation = verify_part1(root)
        data, samples, input_paths, pointer = load_prepared(root)
        input_paths += [root / 'PROJECT_CARD.md', root / 'requirements.txt', root / 'requirements-phase1-constraints.txt']
        input_paths += sorted((root / 'docs/cdc').glob('*'))
        input_hashes = {p.relative_to(root).as_posix(): sha256(p) for p in input_paths if p.is_file()}
        code_paths = [p for folder in ('src', 'scripts', 'tests') for p in (root / folder).glob('*.py')]
        code_paths += sorted(root.glob('*.cmd'))
        code_paths += sorted((root / 'docs/part2').glob('*'))
        code_hashes = {p.relative_to(root).as_posix(): sha256(p) for p in code_paths if p.is_file()}
        environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                           packages={p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'matplotlib')},
                           windows_python313_verified=sys.platform == 'win32' and sys.version_info[:2] == (3, 13), command=sys.argv)
        write_json(report / 'provenance.json', dict(run_id=run_id, preparation=pointer, input_hashes=input_hashes,
                   code_hashes=code_hashes, environment=environment, part1_preservation=preservation))
        tables = build_tables(samples)
        make_figures(samples, tables, figures)
        for name, frame in tables.items():
            frame.to_csv(report / name, index=False, encoding='utf-8-sig', na_rep='NA', lineterminator='\n', float_format='%.17g')
        from phase1_describe_report import write_reports
        write_reports(root, report, figures, samples, tables)
        write_json(report / 'run_status.json', dict(status='COMPUTED_PENDING_VALIDATION', run_id=run_id,
                   computed_utc=datetime.now(timezone.utc).isoformat(), preparation_run_id=pointer['run_id']))
        return run_id, report, figures
    except Exception as exc:
        write_json(report / 'run_status.json', dict(status='FAILED', run_id=run_id, error=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    run_id, report, _ = compute_run(args.root, args.run_id)
    print(f'Computed {run_id}; validation/delivery requires scripts/phase1_part2_delivery.py')
    print(report)


if __name__ == '__main__':
    main()
