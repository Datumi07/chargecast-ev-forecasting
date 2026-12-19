"""Normalize device IDs and column names for both ingestion paths."""

import re

import pandas as pd


def norm(s):
    return s.astype('string').str.strip().str.upper().str.replace(
        '\\.0$',
        '',
        regex=True
    ).replace('', pd.NA)


def col(s):
    return re.sub('[^a-z0-9]+', '_', str(s).lower()).strip('_')
