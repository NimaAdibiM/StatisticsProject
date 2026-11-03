"""Conservative, auditable *reasons* for missing derived body measures.

Do not impute anything or claim to know why the underlying examination
measurement was absent. Inputs are the original published NHANES variables.
"""
import pandas as pd


def bmi_missing_dependency(d: pd.DataFrame) -> pd.Series:
    """For absent BMI, classify observed availability of BMI inputs.

    BMI = weight kg / (height m)^2, CDC BMX_L documentation. The resulting
    labels describe whether inputs exist, not participant nonresponse causes.
    """
    no_wt=d['BMXWT'].isna()
    no_ht=d['BMXHT'].isna()
    reason=pd.Series('inputs_present', index=d.index,dtype='object')
    reason.loc[no_wt & no_ht]='bmi_uncomputable_weight_and_height_absent'
    reason.loc[no_wt & ~no_ht]='bmi_uncomputable_weight_absent'
    reason.loc[~no_wt & no_ht]='bmi_uncomputable_height_absent'
    return reason


def bmi_category_missing_dependency(d: pd.DataFrame) -> pd.Series:
    """Flag observable dependency failures and possible screening/exam age drift.

    A screen-age 19-year-old with present BMI may have turned 20 by the MEC
    examination (CDC BMX_L); this is a possibility, not an established cause.
    """
    result=pd.Series('undetermined', index=d.index,dtype='object')
    result.loc[d['BMXBMI'].isna()]='pediatric_category_unavailable_bmi_absent'
    potential=(d['BMXBMI'].notna() & d['RIDAGEYR'].eq(19) & d['RIDEXAGM'].isna())
    result.loc[potential]='possible_age20_at_exam_screening19'
    return result
