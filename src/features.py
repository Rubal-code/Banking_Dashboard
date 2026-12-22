"""Reusable feature engineering transformer for Bank Marketing data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]

ORDINAL_COLUMNS = ["education"]
EDUCATION_ORDER = [
    "unknown",
    "illiterate",
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "professional.course",
    "university.degree",
]

NOMINAL_COLUMNS = [
    "job",
    "marital",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

NUMERIC_COLUMNS = [
    "age",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "was_previously_contacted",
    "pdays_clean",
    "duration_log",
    "campaign_log",
    "unknown_count",
]


class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-grounded features and missingness indicators from raw banking inputs."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        df = df[RAW_FEATURE_COLUMNS].copy()

        # Explicit missingness indicator: count how many categorical fields are 'unknown'
        cat_cols = ORDINAL_COLUMNS + NOMINAL_COLUMNS
        for col in cat_cols:
            df[col] = df[col].astype(str).str.strip()

        df["unknown_count"] = (df[cat_cols] == "unknown").sum(axis=1)

        # Sentinel 999 in pdays means client was not previously contacted
        pdays_num = pd.to_numeric(df["pdays"], errors="coerce").fillna(999)
        duration_num = pd.to_numeric(df["duration"], errors="coerce").fillna(0).clip(lower=0)
        campaign_num = pd.to_numeric(df["campaign"], errors="coerce").fillna(1).clip(lower=1)

        df["was_previously_contacted"] = (pdays_num != 999).astype(int)
        df["pdays_clean"] = np.where(pdays_num == 999, -1, pdays_num)
        df["duration_log"] = np.log1p(duration_num)
        df["campaign_log"] = np.log1p(campaign_num)

        return df
