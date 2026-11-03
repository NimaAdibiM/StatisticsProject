"""A05: independently test the primary XPORT numeric decode against raw IBM bytes.

Both values are on the *same rows*; only the independent XPORT reader may
provide the reference. SAS tagged missing values are NaN in the primary data,
while their distinct byte tags are counted separately in the XPORT audit.
Do not threshold small positive values to zero.
"""
from __future__ import annotations

import pandas as pd


def compare_numeric_column(primary: pd.Series, reference_values, missing_tags: dict) -> dict:
    """Return exact mismatch and zero/missing diagnostics; never change input values."""
    if not pd.api.types.is_numeric_dtype(primary):
        raise TypeError('Primary XPORT numeric column is not numeric')
    if len(primary) != len(reference_values):
        raise ValueError('Primary and byte-level XPORT row counts differ')
    raw = pd.Series(reference_values, index=primary.index)
    equal = primary.eq(raw) | (primary.isna() & raw.isna())
    return {
        'mismatches': int((~equal).sum()),
        'primary_zero': int(primary.eq(0).sum()),
        'raw_zero': int(raw.eq(0).sum()),
        'primary_missing': int(primary.isna().sum()),
        'raw_missing': int(raw.isna().sum()),
        'tagged_missing': int(sum(missing_tags.values())),
    }
