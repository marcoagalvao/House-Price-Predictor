"""Custom leak-free Scikit-learn transformers for the Ames Housing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import ORDINAL_FEATURE_MAPS


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorize numerical features based on training quantiles."""

    def __init__(self, lower_q: float = 0.005, upper_q: float = 0.995):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.lower_ = X.quantile(self.lower_q).to_numpy(dtype=float)
            self.upper_ = X.quantile(self.upper_q).to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            self.lower_ = np.nanquantile(arr, self.lower_q, axis=0)
            self.upper_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            clipped = np.clip(X.to_numpy(dtype=float), self.lower_, self.upper_)
            return pd.DataFrame(clipped, columns=X.columns, index=X.index)
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(len(self.lower_))], dtype=object)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Impute a numerical column using group medians learned strictly on fit data."""

    def __init__(self, group_col: str = "Neighborhood", target_col: str = "Lot Frontage"):
        self.group_col = group_col
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y=None):
        if isinstance(X, pd.DataFrame) and self.group_col in X.columns and self.target_col in X.columns:
            self.group_medians_ = (
                X.groupby(self.group_col)[self.target_col].median().dropna().to_dict()
            )
            self.global_median_ = float(X[self.target_col].median())
        else:
            self.group_medians_ = {}
            self.global_median_ = 0.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xc = X.copy()
        if self.group_col in Xc.columns and self.target_col in Xc.columns:
            missing_mask = Xc[self.target_col].isna()
            if missing_mask.any():
                mapped = Xc.loc[missing_mask, self.group_col].map(self.group_medians_)
                Xc.loc[missing_mask, self.target_col] = mapped.fillna(self.global_median_)
        return Xc


class OrdinalQualityEncoder(BaseEstimator, TransformerMixin):
    """Encode Ames ordinal quality/condition string scales into ordered numeric values."""

    def __init__(self, mapping_dict: dict[str, dict[str, int]] | None = None):
        self.mapping_dict = mapping_dict

    def fit(self, X, y=None):
        self.maps_ = self.mapping_dict if self.mapping_dict is not None else ORDINAL_FEATURE_MAPS
        if isinstance(X, pd.DataFrame):
            self.columns_ = list(X.columns)
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.medians_ = {}
            for col in self.columns_:
                col_map = self.maps_.get(col, {})
                encoded = X[col].astype(str).map(col_map)
                med = encoded.median()
                self.medians_[col] = float(med) if pd.notna(med) else 0.0
        else:
            self.columns_ = []
            self.medians_ = {}
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            out = np.empty((len(X), len(self.columns_)), dtype=float)
            for idx, col in enumerate(self.columns_):
                col_map = self.maps_.get(col, {})
                fallback = self.medians_.get(col, 0.0)
                mapped = X[col].fillna("NoFeature").astype(str).map(col_map)
                out[:, idx] = mapped.fillna(fallback).to_numpy(dtype=float)
            return out
        return np.asarray(X, dtype=float)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(self.columns_, dtype=object)
