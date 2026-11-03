"""B02: verify the ordered XPORT storage schema against decoded columns.

The authoritative storage kind, byte length and record offset come from the
independent NAMESTR decoder, not from pandas dtypes (which are in-memory types).
This module intentionally does not infer statistical measurement scales.
"""
from __future__ import annotations

import pandas as pd


def build_column_inventory(fields, frame, readstat_types=None):
    """Return ordered per-column storage metadata or raise on schema mismatch.

    readstat_types may be None/an empty mapping when ReadStat does not expose
    types for a given file. When supplied, the mapping must be complete.
    """
    names = [f['name'] for f in fields]
    columns = list(frame.columns)
    if len(set(names)) != len(names) or len(set(columns)) != len(columns):
        raise ValueError('B02 duplicate column names in XPORT descriptor or data frame')
    if names != columns:
        raise ValueError(f'B02 XPORT/DataFrame column inventory or order mismatch: {names!r} != {columns!r}')
    if readstat_types:
        if set(readstat_types) != set(names):
            raise ValueError('B02 incomplete or unexpected ReadStat type metadata')
    position = 0
    inventory = []
    for ordinal, field in enumerate(fields, start=1):
        name = field['name']
        kind = field['kind']
        length = field['width']
        offset = field['offset']
        if not isinstance(length, int) or length <= 0 or offset != position:
            raise ValueError(f'B02 invalid storage length/offset at {name}')
        position += length
        series = frame[name]
        dtype = series.dtype
        if kind == 'numeric':
            if length != 8 or not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
                raise ValueError(f'B02 numeric XPORT column {name} has incompatible DataFrame storage {dtype}')
            expected_readstat = 'double'
        elif kind == 'character':
            if not (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
                raise ValueError(f'B02 character XPORT column {name} has incompatible DataFrame storage {dtype}')
                                                                             
            if not series.dropna().map(lambda value: isinstance(value, str)).all():
                raise ValueError(f'B02 character XPORT column {name} contains non-string values')
            expected_readstat = 'string'
        else:
            raise ValueError(f'B02 unsupported XPORT storage kind for {name}: {kind}')
        readstat_type = 'not_available'
        if readstat_types:
            readstat_type = readstat_types[name]
            if readstat_type != expected_readstat:
                raise ValueError(f'B02 ReadStat type mismatch at {name}: {readstat_type} != {expected_readstat}')
        inventory.append(dict(variable=name, xpt_position=ordinal, xpt_kind=kind,
                              xpt_width_bytes=length, xpt_offset_bytes=offset,
                              readstat_type=readstat_type, pandas_dtype=str(dtype)))
    return inventory
