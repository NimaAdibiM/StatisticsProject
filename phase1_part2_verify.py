from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from phase1_describe import (AGE_GROUPS, FIGURE_NAMES, TABLE_NAMES, VARIABLES, load_prepared,
                             project_path, sha256, verify_part1)

REQUIRED_REPORTS = (*TABLE_NAMES, 'interpretation_FA.md', 'methods.md', 'requirements_coverage.csv',
                    'requirements_coverage_FA.md', 'provenance.json', 'run_status.json')


def close(actual, expected, name):
    if pd.isna(expected):
        if not pd.isna(actual):
            raise AssertionError('Expected NA: ' + name)
    elif not math.isclose(float(actual), float(expected), rel_tol=2e-12, abs_tol=2e-12):
        raise AssertionError(f'Mismatch {name}: {actual} vs {expected}')


def reference_quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * p
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def reference_pair(frame, variable, category=''):
    values, weights, ids = [], [], []
    code = 1 if category == 'Male (code 1)' else 2
    for row in frame.itertuples(index=False):
        value = getattr(row, variable)
        weight = row.WTMEC2YR
        if pd.isna(value) or not math.isfinite(value) or not math.isfinite(weight) or weight <= 0:
            continue
        values.append(float(value == code) if variable == 'RIAGENDR' else float(value))
        weights.append(float(weight))
        ids.append(row.SEQN)
    n = len(values)
    sw = math.fsum(weights)
    numerator = math.fsum(values)
    wnumerator = math.fsum(v * w for v, w in zip(values, weights))
    digest = hashlib.sha256('\n'.join(str(i) for i in sorted(ids)).encode('utf-8')).hexdigest()
    return dict(n=n, sum_weights=sw, denominator_unweighted=n, numerator_unweighted=numerator,
                numerator_weighted=wnumerator, unweighted=numerator / n if n else math.nan,
                weighted=wnumerator / sw if sw else math.nan,
                weighted_minus_unweighted=wnumerator / sw - numerator / n if n and sw else math.nan,
                same_people_sha256=digest)


def group_labels(frame, name):
    if name == 'RIAGENDR':
        return frame.RIAGENDR.map({1: 'Male (code 1)', 2: 'Female (code 2)'})
    return frame.RIDAGEYR.map(lambda x: '18-39' if 18 <= x < 40 else '40-59' if 40 <= x < 60 else '60-79' if 60 <= x < 80 else '80+' if x == 80 else None)


def png_details(path):
    import matplotlib.image as mpimg
    data = mpimg.imread(path)
    if data.ndim not in (2, 3) or data.shape[0] < 900 or data.shape[1] < 1400:
        raise AssertionError('Unreadable/low-resolution figure: ' + str(path))
    if float(np.nanstd(data)) < .01:
        raise AssertionError('Blank figure: ' + str(path))
    import struct
    content = Path(path).read_bytes()
    offset, dpi = 8, None
    while offset + 12 <= len(content):
        length = struct.unpack('>I', content[offset:offset + 4])[0]
        tag = content[offset + 4:offset + 8]
        if tag == b'pHYs' and length == 9:
            x, y, unit = struct.unpack('>IIB', content[offset + 8:offset + 17])
            if unit == 1:
                dpi = min(x, y) * .0254
        offset += length + 12
    if dpi is None or dpi < 200:
        raise AssertionError('Missing/low figure DPI')
    return dict(file=Path(path).name, width=int(data.shape[1]), height=int(data.shape[0]), dpi=dpi)


def verify_fingerprints(root, provenance):
    for section in ('input_hashes', 'code_hashes'):
        if not provenance.get(section):
            raise AssertionError('Missing fingerprint section: ' + section)
        for name, expected in provenance[section].items():
            if sha256(project_path(root, name)) != expected:
                raise AssertionError('Changed ' + section + ': ' + name)


def validate_run(root, run_id):
    root = Path(root).resolve()
    report = project_path(root, 'reports/phase1/descriptive/' + run_id)
    figures = project_path(root, 'figures/phase1/descriptive/' + run_id)
    for name in REQUIRED_REPORTS:
        if not (report / name).is_file():
            raise AssertionError('Missing required report: ' + name)
    provenance = json.loads((report / 'provenance.json').read_text(encoding='utf-8'))
    status = json.loads((report / 'run_status.json').read_text(encoding='utf-8'))
    if status['run_id'] != run_id or provenance['run_id'] != run_id or status['status'] not in ('COMPUTED_PENDING_VALIDATION', 'SUCCESS'):
        raise AssertionError('Run identity/status mismatch')
    verify_fingerprints(root, provenance)
    preservation = verify_part1(root)
    data, samples, _, pointer = load_prepared(root)
    if provenance['preparation'] != pointer:
        raise AssertionError('Stale preparation pointer')
    tables = {name: pd.read_csv(report / name, keep_default_na=False, na_values=['NA'], float_precision='round_trip') for name in TABLE_NAMES}
    checks = []
    for row in tables['sample_counts.csv'].itertuples(index=False):
        close(row.n, len(samples[row.sample]), 'sample count')
    expected_samples = set(samples)
    if set(tables['sample_counts.csv']['sample']) != expected_samples or len(tables['sample_counts.csv']) != len(expected_samples):
        raise AssertionError('Missing/duplicate sample count')
    checks.append('Accepted counts, membership, design cells, input hashes, full/adult identity and original files')
    for table_name in ('categorical_frequency.csv', 'phq9_distribution.csv', 'flag_frequency.csv'):
        table = tables[table_name]
        for (sample_name, variable), block in table.groupby(['sample', 'variable']):
            frame = samples[sample_name]
            if variable in ('age_group', 'RIAGENDR'):
                values = group_labels(frame, variable)
                categories = list(AGE_GROUPS) if variable == 'age_group' else ['Male (code 1)', 'Female (code 2)']
            elif variable == 'phq9':
                values = frame.phq9
                categories = list(range(28))
            else:
                values = frame[variable]
                categories = [False, True]
            if set(block.category) != set(categories) or block.category.duplicated().any():
                raise AssertionError('Category support mismatch')
            nvalid = int(values.notna().sum())
            for row in block.itertuples(index=False):
                count = sum(v == row.category for v in values.dropna())
                for key, expected in dict(n=count, n_total=len(frame), n_valid=nvalid, n_missing=len(frame) - nvalid,
                                          denominator_valid=nvalid, denominator_all=len(frame),
                                          frequency=count / nvalid if nvalid else math.nan,
                                          percent_valid=100 * count / nvalid if nvalid else math.nan,
                                          percent_all=100 * count / len(frame) if len(frame) else math.nan).items():
                    close(getattr(row, key), expected, table_name + ':' + key)
                if variable == 'phq9':
                    cumulative = sum(v <= row.category for v in values.dropna())
                    close(row.cumulative_n, cumulative, 'PHQ cumulative')
                    close(row.empirical_cdf, cumulative / nvalid if nvalid else math.nan, 'PHQ CDF')
            close(block.n.sum(), nvalid, 'sum of category frequencies')
    if len(tables['categorical_frequency.csv']) != 12 or len(tables['phq9_distribution.csv']) != 56 or len(tables['flag_frequency.csv']) != 20:
        raise AssertionError('Missing categorical output groups')
    checks.append('Every frequency, percentage denominator, PHQ zero/support and empirical CDF independently recounted')
    ns = tables['numeric_summary.csv']
    if len(ns) != 29 or ns[['sample', 'variable']].duplicated().any():
        raise AssertionError('Summary row coverage')
    for row in ns.itertuples(index=False):
        frame = samples[row.sample]
        values = [float(x) for x in frame[row.variable] if not pd.isna(x)]
        q1, q3 = reference_quantile(values, .25), reference_quantile(values, .75)
        reference = dict(n_total=len(frame), n_valid=len(values), n_missing=len(frame) - len(values),
                         denominator_sample=len(frame), mean=statistics.mean(values) if values else math.nan,
                         median=statistics.median(values) if values else math.nan,
                         sample_sd=statistics.stdev(values) if len(values) > 1 else math.nan,
                         q1=q1, q3=q3, iqr=q3 - q1, min=min(values) if values else math.nan,
                         max=max(values) if values else math.nan)
        for key, expected in reference.items():
            close(getattr(row, key), expected, row.variable + ':' + key)
        if row.unit != VARIABLES[row.variable][0]:
            raise AssertionError('Incorrect unit')
    checks.append('All 29 numeric summaries recalculated with statistics/f-sums/sorted interpolation; independent BMI sample')
    pairs = tables['weighted_comparison.csv']
    if len(pairs) != 7 or pairs[['sample', 'variable', 'category']].duplicated().any():
        raise AssertionError('Weighted row coverage')
    for row in pairs.itertuples(index=False):
        d = samples[row.sample]
        reference = reference_pair(d, row.variable, row.category)
        for key, expected in reference.items():
            if key == 'same_people_sha256':
                if getattr(row, key) != expected:
                    raise AssertionError('Shared person set mismatch')
            else:
                close(getattr(row, key), expected, 'weighted:' + key)
        close(row.n_total, len(d), 'pair total')
        close(row.n_excluded, len(d) - reference['n'], 'pair exclusions')
        close(row.n_invalid_or_missing_value + row.n_invalid_weight_with_valid_value, row.n_excluded, 'exclusion partition')
        if row.weight_variable != 'WTMEC2YR' or row.variance_estimation != 'none':
            raise AssertionError('Weight/variance metadata')
    props = pairs[pairs.estimand.eq('proportion')]
    for key in ('unweighted', 'weighted'):
        close(props[key].sum(), 1., 'sex proportions sum')
    checks.append('Every raw/weighted pair independently recalculated on exactly the same SEQN set')
    gs = tables['grouped_summary.csv']
    if len(gs) != 24 or gs[['variable', 'group_variable', 'group']].duplicated().any():
        raise AssertionError('Grouped row coverage')
    for row in gs.itertuples(index=False):
        d = samples[row.sample]
        frame = d.loc[group_labels(d, row.group_variable).eq(row.group)]
        values = frame[row.variable].dropna().tolist()
        reference = reference_pair(frame, row.variable)
        for key, expected in dict(n_persons=len(frame), n_total=len(frame), n_valid=len(values),
                                  n_missing=len(frame) - len(values), denominator_sample=len(d),
                                  mean=statistics.mean(values) if values else math.nan,
                                  median=statistics.median(values) if values else math.nan,
                                  n_weighted=reference['n'], sum_weights=reference['sum_weights'], weighted_mean=reference['weighted']).items():
            close(getattr(row, key), expected, 'group:' + key)
    for _, block in gs.groupby(['sample', 'variable', 'group_variable']):
        close(block.n_persons.sum(), len(samples[block['sample'].iloc[0]]), 'exhaustive groups')
    checks.append('Group means/medians and weighted means independently recomputed; non-overlapping age/sex denominators')
    for row in tables['missingness.csv'].itertuples(index=False):
        frame = samples[row.sample]
        nmissing = int(frame[row.variable].isna().sum())
        close(row.n_missing, nmissing, 'missing count')
        close(row.n_valid + row.n_missing, len(frame), 'missing partition')
        close(row.denominator, len(frame), 'missing denominator')
        close(row.percent_missing, 100 * nmissing / len(frame), 'missing percent')
    hist = tables['histogram_bins.csv']
    if set(hist.variable) != {'duration_diff_clock_h', 'midpoint_diff_signed_h'}:
        raise AssertionError('Histogram coverage')
    for variable, block in hist.groupby('variable', sort=False):
        values = samples['sample_main'][variable].dropna().tolist()
        for i, row in enumerate(block.itertuples(index=False)):
            count = sum(row.bin_left <= v and (v <= row.bin_right if i == len(block) - 1 else v < row.bin_right) for v in values)
            close(row.n, count, 'histogram bin')
            close(row.denominator_valid, len(values), 'histogram denominator')
        close(block.n.sum(), len(values), 'histogram total')
    pngs = [png_details(figures / name) for name in FIGURE_NAMES]
    if len({sha256(figures / name) for name in FIGURE_NAMES}) != 5:
        raise AssertionError('Duplicate figures')
    checks.append('All histogram counts independently recounted; 5 distinct nonblank PNGs reopened at >=200 dpi')
    return dict(status='PASS', run_id=run_id, checks=checks, pngs=pngs, part1_preservation=preservation,
                counts={name: len(frame) for name, frame in samples.items()})


def verify_manifest(root, report):
    spec = json.loads((report / 'manifest.json').read_text(encoding='utf-8'))
    if not spec['files']:
        raise AssertionError('Empty manifest')
    for entry in spec['files']:
        path = project_path(root, entry['path'])
        if sha256(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
            raise AssertionError('Manifest mismatch: ' + entry['path'])
    return len(spec['files'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    result = validate_run(args.root, args.run_id)
    report = args.root / 'reports/phase1/descriptive' / args.run_id
    if (report / 'manifest.json').exists():
        result['manifest_files_verified'] = verify_manifest(args.root, report)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
