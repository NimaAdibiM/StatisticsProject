"""B03: reconcile a fixed NHANES release with its official CDC codebook.

A CDC codebook can document questionnaire routing instructions that are not
published XPT variables. Those are distinct from missing dataset columns.
B03 validates section names and membership; measurement scale/skip-rule
semantics belong to subsequent criteria.
"""
from __future__ import annotations

                                                             
                                                                               
DOCUMENTATION_ONLY = {
    'DEMO_L': set(),
    'SLQ_L': set(),
    'DPQ_L': set(),
    'OCQ_L': {'OCQ200'},
    'BMX_L': set(),
}


def compare_codebook_schema(file_name, xpt_columns, book):
    """Return auditable schema comparisons, with unexpected items explicit.

    The official page order is recorded but not required to equal the XPT
    storage order: existence/identity matter, not HTML display ordering.
    """
    if file_name not in DOCUMENTATION_ONLY:
        raise ValueError(f'B03 unexpected file {file_name}')
    columns = list(xpt_columns)
    if len(columns) != len(set(columns)):
        raise ValueError(f'B03 duplicate XPT columns in {file_name}')
    doc_only_expected = DOCUMENTATION_ONLY[file_name]
    doc_only_observed = {name for name, spec in book.items()
                         if name != 'SEQN' and not spec['frequencies']}
    published_order = [name for name in book if name not in doc_only_expected]
    expected_published = set(published_order)
    actual = set(columns)
    reasons = []
    if actual != expected_published:
        reasons.append('missing_from_xpt=' + repr(sorted(expected_published - actual)))
        reasons.append('unlisted_xpt_columns=' + repr(sorted(actual - expected_published)))
    if doc_only_observed != doc_only_expected:
        reasons.append('documentation_only_expected=' + repr(sorted(doc_only_expected)))
        reasons.append('documentation_only_actual=' + repr(sorted(doc_only_observed)))
    for name in doc_only_expected & set(book):
        spec = book[name]
        if 'CHECK ITEM' not in (spec['info'].get('English Text', '') + ' ' + spec['info'].get('English Instructions', '')).upper():
            reasons.append(f'{name}: expected routing/check item, not data variable')
    for name in expected_published & set(book):
        if not book[name]['info'].get('SAS Label'):
            reasons.append(f'{name}: published variable lacks SAS Label')
    rows = []
    positions = {name: i for i, name in enumerate(columns, start=1)}
    for i, (name, spec) in enumerate(book.items(), start=1):
        role = 'documentation_only_check_item' if name in doc_only_expected else 'released_column'
        rows.append(dict(file=file_name, variable=name, codebook_order=i,
                         xpt_order=positions.get(name, ''), role=role,
                         present_in_xpt=name in actual,
                         has_codebook_frequency=bool(spec['frequencies']),
                         sas_label=spec['info'].get('SAS Label', ''),
                         variable_name=spec['info'].get('Variable Name', '')))
    return dict(ok=not reasons, problems=reasons,
                expected_published=published_order,
                observed_xpt=columns,
                documentation_only=sorted(doc_only_observed),
                order_matches=(published_order == columns), rows=rows)
