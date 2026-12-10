"""Data loading, structural missing handling, and domain feature engineering."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_RAW,
    ID_COLS,
    RANDOM_STATE,
    STRUCTURAL_CAT_COLS,
    STRUCTURAL_NUM_ZERO_COLS,
    TARGET,
    TEST_SIZE,
)


def load_raw_data(path: str | Path = DATA_RAW) -> pd.DataFrame:
    """Load Ames Housing CSV with clean typing for categorical codes."""
    df = pd.read_csv(path)
    if "MS SubClass" in df.columns:
        # MS SubClass is a categorical building code (20, 60, 120...), not a continuous number.
        df["MS SubClass"] = df["MS SubClass"].astype(str)
    return df


def make_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split features and target while removing identifier columns."""
    y = df[TARGET].copy()
    X = df.drop(columns=[TARGET] + ID_COLS, errors="ignore").copy()
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split using target price deciles for balanced evaluation."""
    n_bins = min(10, max(2, len(y) // 40))
    y_bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y_bins,
    )


def filter_domain_scope(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude 3 documented non-residential partial-sale anomalies using features only (zero target leakage).

    Per Dean De Cock (2011) Ames Housing documentation, properties with
    Gr Liv Area > 4000 sq ft and Sale Condition == 'Partial' represent unusual
    incomplete/agricultural transactions outside standard residential valuation scope.
    Because this filter uses strictly input features (never SalePrice), it is leak-free.
    """
    if "Gr Liv Area" not in df.columns or "Sale Condition" not in df.columns:
        return df.copy()
    mask = ~((df["Gr Liv Area"] > 4000) & (df["Sale Condition"] == "Partial"))
    return df.loc[mask].reset_index(drop=True)


def handle_structural_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Replace structural NAs that explicitly mean 'feature absent' in Ames Housing."""
    df = df.copy()

    for col in STRUCTURAL_CAT_COLS:
        if col in df.columns:
            series = df[col].replace({"": np.nan, "NA": np.nan, "None": np.nan})
            df[col] = series.fillna("NoFeature").astype(str)

    for col in STRUCTURAL_NUM_ZERO_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "Garage Yr Blt" in df.columns and "Year Built" in df.columns:
        df["Garage Yr Blt"] = pd.to_numeric(df["Garage Yr Blt"], errors="coerce").fillna(
            pd.to_numeric(df["Year Built"], errors="coerce")
        )

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain-specific real estate features from raw property attributes."""
    df = df.copy()

    if "Yr Sold" in df.columns and "Year Built" in df.columns:
        df["HouseAge"] = (df["Yr Sold"] - df["Year Built"]).clip(lower=0)

    if "Yr Sold" in df.columns and "Year Remod/Add" in df.columns:
        df["YearsSinceRemod"] = (df["Yr Sold"] - df["Year Remod/Add"]).clip(lower=0)

    if "Year Remod/Add" in df.columns and "Year Built" in df.columns:
        df["IsRemodeled"] = (df["Year Remod/Add"] > df["Year Built"]).astype(int)

    if "Total Bsmt SF" in df.columns and "Gr Liv Area" in df.columns:
        df["TotalSF"] = df["Total Bsmt SF"].fillna(0) + df["Gr Liv Area"].fillna(0)

    bath_cols = ["Full Bath", "Half Bath", "Bsmt Full Bath", "Bsmt Half Bath"]
    if all(col in df.columns for col in bath_cols):
        df["TotalBath"] = (
            df["Full Bath"].fillna(0)
            + 0.5 * df["Half Bath"].fillna(0)
            + df["Bsmt Full Bath"].fillna(0)
            + 0.5 * df["Bsmt Half Bath"].fillna(0)
        )

    porch_cols = ["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch", "Wood Deck SF"]
    if all(col in df.columns for col in porch_cols):
        df["TotalPorchSF"] = sum(df[col].fillna(0) for col in porch_cols)

    if "Total Bsmt SF" in df.columns:
        df["HasBasement"] = (df["Total Bsmt SF"].fillna(0) > 0).astype(int)
    if "Garage Area" in df.columns:
        df["HasGarage"] = (df["Garage Area"].fillna(0) > 0).astype(int)
    if "Fireplaces" in df.columns:
        df["HasFireplace"] = (df["Fireplaces"].fillna(0) > 0).astype(int)
    if "2nd Flr SF" in df.columns:
        df["Has2ndFloor"] = (df["2nd Flr SF"].fillna(0) > 0).astype(int)
    if "Pool Area" in df.columns:
        df["HasPool"] = (df["Pool Area"].fillna(0) > 0).astype(int)

    if "Gr Liv Area" in df.columns and "Lot Area" in df.columns:
        df["LivingLotRatio"] = df["Gr Liv Area"] / df["Lot Area"].clip(lower=1.0)

    return df


def prepare_dataset(path: str | Path = DATA_RAW, apply_domain_filter: bool = True) -> pd.DataFrame:
    """Load and apply deterministic structural cleaning and feature engineering."""
    df = load_raw_data(path)
    if apply_domain_filter:
        df = filter_domain_scope(df)
    df = handle_structural_missing(df)
    df = add_features(df)
    return df
