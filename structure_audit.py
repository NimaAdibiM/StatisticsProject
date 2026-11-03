"""Independent B04--B07 semantic, eligibility, identifier and duplication contracts.

Semantic scales/roles are PROJECT classifications; source labels and target text
must still be obtained directly from the archived CDC codebooks. No raw edits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

                                                                                  
                                                                          
                                                                           
                                                               
SEMANTICS = {
    'DEMO_L': {
        'SEQN': ('identifier', 'none', 'join_key', 'Identifier, never a numeric explanatory variable'),
        'RIDSTATR': ('nominal', 'code', 'eligibility', 'Interview/examination status; 2 denotes examined'),
        'RIDAGEYR': ('discrete_quantitative_topcoded', 'years', 'baseline_covariate', 'Code 80 means age 80 or older, not exactly 80'),
        'RIDAGEMN': ('discrete_quantitative', 'months', 'eligibility_support', 'Infant month age; only in specified infant universe'),
        'RIAGENDR': ('nominal', 'code', 'baseline_covariate', 'CDC labels this as Gender; do not treat numeric codes as quantitative'),
        'INDFMPIR': ('quantitative_topcoded', 'ratio', 'sensitivity_covariate', 'Income to poverty ratio; zero valid and 5 is topcoded'),
        'WTMEC2YR': ('nonnegative_quantitative', 'survey_weight', 'survey_weight', 'MEC examination sampling weight; zero is not positive weight'),
        'WTINT2YR': ('nonnegative_quantitative', 'survey_weight', 'alternate_survey_weight', 'Interview weight, not substitute for MEC weight'),
        'SDMVSTRA': ('nominal', 'masked_design_code', 'survey_stratum', 'Masked stratum identifier; not an outcome or continuous variable'),
        'SDMVPSU': ('nominal', 'masked_design_code', 'survey_psu', 'PSU identifier interpreted within stratum'),
    },
    'SLQ_L': {
        'SEQN': ('identifier', 'none', 'join_key', 'Unique component respondent identifier'),
        'SLQ300': ('circular_time', 'HH:MM', 'workday_sleep_onset', 'Usual weekday/workday sleep time, not proof of employment'),
        'SLQ310': ('circular_time', 'HH:MM', 'workday_wake', 'Usual weekday/workday wake time'),
        'SLQ320': ('circular_time', 'HH:MM', 'nonworkday_sleep_onset', 'Usual weekend/nonworkday sleep time'),
        'SLQ330': ('circular_time', 'HH:MM', 'nonworkday_wake', 'Usual weekend/nonworkday wake time'),
        'SLD012': ('quantitative_with_interval_codes', 'hours', 'sleep_summary_crosscheck', 'Half-hour-rounded summary; codes 2 and 14 are interval categories'),
        'SLD013': ('quantitative_with_interval_codes', 'hours', 'sleep_summary_crosscheck', 'Half-hour-rounded summary; codes 2 and 14 are interval categories'),
    },
    'DPQ_L': {
        'SEQN': ('identifier', 'none', 'join_key', 'Unique component respondent identifier'),
        **{f'DPQ{x:03d}': ('ordinal', 'symptom_frequency_code', 'phq9_item', 'Valid scores 0..3; refusal 7 and unknown 9 are not scores') for x in range(10, 100, 10)},
        'DPQ100': ('ordinal', 'difficulty_code', 'followup_quality_only', 'Functional difficulty follow-up, excluded from PHQ-9 score'),
    },
    'OCQ_L': {
        'SEQN': ('identifier', 'none', 'join_key', 'Unique component respondent identifier'),
        'OCD150': ('nominal', 'employment_status_code', 'employment_sensitivity', 'Work status last week, not a shift-work measure'),
        'OCQ180': ('quantitative_with_interval_codes', 'hours_per_week', 'employment_quality', 'Public bottom/top codes and refusal codes are not exact hours'),
        'OCQ210': ('nominal', 'response_code', 'employment_quality', 'Routed weekly hours question'),
        'OCQ215': ('discrete_quantitative', 'days_per_week', 'employment_quality', 'Days worked, subject to questionnaire routing and special codes'),
        'OCQ383': ('nominal', 'response_code', 'employment_quality', 'Code 7 means Other; not refusal'),
    },
    'BMX_L': {
        'SEQN': ('identifier', 'none', 'join_key', 'Unique component respondent identifier'),
        'BMDSTATS': ('nominal', 'component_status_code', 'bmi_quality', 'Body measures component status'),
        'BMXBMI': ('continuous_quantitative', 'kg/m^2', 'phase2_auxiliary', 'BMI is a derived measure based on measured anthropometry'),
        'BMXWT': ('continuous_quantitative', 'kg', 'bmi_quality', 'Measured body weight'),
        'BMXHT': ('continuous_quantitative', 'cm', 'bmi_quality', 'Measured standing height'),
    },
}

DERIVED = {
    'phq9': ('discrete_quantitative', 'score_0_to_27', 'primary_outcome', 'Sum only with nine valid scored items'),
    'phq_no_sleep8': ('discrete_quantitative', 'score_0_to_24', 'outcome_sensitivity', 'Excludes DPQ030; NOT the standardized PHQ-8'),
    'duration_diff_clock_h': ('continuous_quantitative', 'hours', 'primary_explanatory_duration', 'Free-day minus workday main sleep duration'),
    'midpoint_diff_signed_h': ('circular_signed_difference', 'hours', 'primary_explanatory_timing', 'Shortest signed difference, conventional range [-12,12)'),
    'onset_diff_signed_h': ('circular_signed_difference', 'hours', 'sensitivity_timing', 'Free minus work sleep-onset timing; signed shortest displacement with ambiguous 12h tie flagged'),
}


def semantic_row(file_name: str, variable: str):
    entry = SEMANTICS.get(file_name, {}).get(variable)
    if entry is None:
        return dict(measurement_scale='not_assigned_noncore', unit='not_assigned',
                    analysis_role='not_selected_for_current_question', interpretation_caveat='', core=False)
    scale, unit, role, caveat = entry
    return dict(measurement_scale=scale, unit=unit, analysis_role=role,
                interpretation_caveat=caveat, core=True)


def verify_semantic_registry(file_name: str, published_names, book):
    """All chosen variables must exist and have actual CDC codebook descriptions."""
    names = set(published_names)
    required = set(SEMANTICS[file_name])
    missing = sorted(required - names)
    undocumented = sorted(v for v in required if v not in book or
                          not book[v]['info'].get('English Text') or
                          not book[v]['info'].get('Target'))
    return dict(ok=not missing and not undocumented,
                missing=missing, undocumented=undocumented,
                classified_core_count=len(required), released_count=len(names))


def identifier_metrics(frame: pd.DataFrame):
    """Disjoint primary failure categories and separate duplicate counts.

    Duplicate payloads excluding SEQN may be genuine equal answers of different
    people and are intentionally NOT a failure of participant identity.
    """
    if 'SEQN' not in frame.columns:
        return dict(valid=False, rows=len(frame), missing_key_column=1,
                    missing=0, wrong_type=0, infinite=0, nonpositive=0,
                    fractional=0, imprecise_integer=0, duplicate_key_excess=0,
                    duplicate_key_rows=0, exact_duplicate_excess=int(frame.duplicated().sum()),
                    equal_payload_excess=0, usable_unique=0)
    s = frame['SEQN']
    missing = s.isna()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    wrong_type = pd.Series(False, index=frame.index)
    if not numeric:
        wrong_type = ~missing
        values = np.full(len(s), np.nan, dtype=float)
    else:
        try:
            values = s.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            wrong_type = ~missing
            values = np.full(len(s), np.nan, dtype=float)
    finite = np.isfinite(values)
    infinite = (~missing.to_numpy()) & (~wrong_type.to_numpy()) & ~finite
    positive = (values > 0) & finite
    nonpositive = finite & (values <= 0)
    fractional = np.zeros(len(values), dtype=bool)
    fractional[positive] = np.mod(values[positive], 1) != 0
    imprecise = positive & ~fractional & (values > 2**53)
    usable = finite & positive & ~fractional & ~imprecise & ~wrong_type.to_numpy()
    candidate = pd.Series(values[usable])
    dup_excess = int(candidate.duplicated().sum())
    dup_rows = int(candidate.duplicated(keep=False).sum())
    exact = int(frame.duplicated().sum())
    payload = int(frame.drop(columns=['SEQN']).duplicated().sum())
    result = dict(rows=int(len(frame)), missing_key_column=0, missing=int(missing.sum()),
                  wrong_type=int(wrong_type.sum()), infinite=int(infinite.sum()),
                  nonpositive=int(nonpositive.sum()), fractional=int(fractional.sum()),
                  imprecise_integer=int(imprecise.sum()), duplicate_key_excess=dup_excess,
                  duplicate_key_rows=dup_rows, exact_duplicate_excess=exact,
                  equal_payload_excess=payload, usable_unique=int(candidate.nunique()))
    result['valid'] = not any(result[k] for k in
                              ('missing', 'wrong_type', 'infinite', 'nonpositive',
                               'fractional', 'imprecise_integer', 'duplicate_key_excess'))
    return result


SCOPE_DESCRIPTIONS = {
    'DEMO_L': 'All sampled screening respondents in the released DEMO file',
    'SLQ_L': 'Nominal eligibility: ages >=16; interview completion may vary',
    'DPQ_L': 'Public ages >=18 and MEC examined; ACASI additionally requires English/Spanish without proxy/interpreter',
    'OCQ_L': 'Nominal eligibility: ages >=16; occupation question routing varies',
    'BMX_L': 'MEC examined participants; individual measurements have age-specific eligibility',
}


def nominal_file_scope(demographics: pd.DataFrame, file_name: str):
    if file_name not in SCOPE_DESCRIPTIONS:
        raise ValueError(f'Unknown file scope {file_name}')
    if file_name == 'DEMO_L':
        return pd.Series(True, index=demographics.index)
    age = demographics['RIDAGEYR']
    if file_name in ('SLQ_L','OCQ_L'):
        return age.ge(16)
    if file_name == 'DPQ_L':
        return age.ge(18) & demographics['RIDSTATR'].eq(2)
    return demographics['RIDSTATR'].eq(2)


def file_scope_metrics(demographics: pd.DataFrame, component: pd.DataFrame, file_name: str):
    eligible = set(demographics.loc[nominal_file_scope(demographics, file_name), 'SEQN'])
    appeared = set(component['SEQN'])
    all_demo = set(demographics['SEQN'])
    return dict(file=file_name, description=SCOPE_DESCRIPTIONS[file_name],
                nominal_eligible_n=len(eligible), released_component_n=len(appeared),
                component_outside_nominal_scope_n=len(appeared - eligible),
                eligible_without_component_n=len(eligible - appeared),
                component_not_in_DEMO_n=len(appeared - all_demo),
                observed_in_scope_n=len(appeared & eligible),
                note='Nominal eligibility is an upper bound, NOT guaranteed questionnaire completion or inclusion')
