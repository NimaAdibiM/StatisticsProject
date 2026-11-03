"""Pure, auditable person-level NHANES merge coverage calculations.

Inputs are sets of already validated unique SEQN identifiers.  Rates always
specify their denominator; absence from a component is not item nonresponse.
"""
from __future__ import annotations


def _pct(count: int, denominator: int):
    return 100.0 * count / denominator if denominator else None


def pairwise_coverage(left_name, right_name, left_ids, right_ids):
    left, right = set(left_ids), set(right_ids)
    both = len(left & right)
    left_only = len(left - right)
    right_only = len(right - left)
    assert both + left_only == len(left)
    assert both + right_only == len(right)
    return dict(
        left=left_name, right=right_name,
        left_n=len(left), right_n=len(right),
        both=both, left_only=left_only, right_only=right_only,
        denominator_left=len(left), denominator_right=len(right),
        matched_percent_left=_pct(both, len(left)),
        matched_percent_right=_pct(both, len(right)),
        left_only_percent_left=_pct(left_only, len(left)),
        right_only_percent_right=_pct(right_only, len(right)),
    )


def component_join_coverage(file_name, role, demo_ids, component_ids, scope):
    measures = pairwise_coverage('DEMO_L', file_name, demo_ids, component_ids)
    eligible_n = int(scope['nominal_eligible_n'])
    observed_in_scope = int(scope['observed_in_scope_n'])
    eligible_missing = int(scope['eligible_without_component_n'])
    if observed_in_scope + eligible_missing != eligible_n:
        raise ValueError(f'{file_name}: nominal eligibility partition disagrees')
    return dict(
        file=file_name, role=role,
        base_n=measures['left_n'], component_n=measures['right_n'],
        matched=measures['both'], base_only=measures['left_only'],
        component_only=measures['right_only'],
        denominator_base=measures['denominator_left'],
        matched_percent_base=measures['matched_percent_left'],
        denominator_component=measures['denominator_right'],
        matched_percent_component=measures['matched_percent_right'],
        base_only_percent_base=measures['left_only_percent_left'],
        component_only_percent_component=measures['right_only_percent_right'],
        nominal_eligible_n=eligible_n,
        observed_in_nominal_scope_n=observed_in_scope,
        eligible_without_file=eligible_missing,
        eligible_coverage_denominator=eligible_n,
        eligible_coverage_percent=_pct(observed_in_scope, eligible_n),
        eligible_without_file_percent=_pct(eligible_missing, eligible_n),
        outside_file_scope=int(scope['component_outside_nominal_scope_n']),
        relation='one-to-one on valid unique SEQN',
    )
