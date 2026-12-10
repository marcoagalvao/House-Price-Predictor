"""Unit tests for data preparation, domain filtering, and leak-free transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import STRUCTURAL_CAT_COLS, STRUCTURAL_NUM_ZERO_COLS
from src.data import (
    filter_domain_scope,
    handle_structural_missing,
    load_raw_data,
    make_xy,
    prepare_dataset,
    split_data,
)
from src.transformers import GroupMedianImputer, OrdinalQualityEncoder, QuantileClipper


def test_load_raw_data_types_and_shape():
    df = load_raw_data()
    assert len(df) == 2930
    assert "SalePrice" in df.columns
    assert pd.api.types.is_string_dtype(df["MS SubClass"]) or df["MS SubClass"].dtype == object


def test_domain_scope_filter_removes_only_partial_over_4000_without_target():
    df = load_raw_data()
    df_no_target = df.drop(columns=["SalePrice"])
    filtered = filter_domain_scope(df_no_target)
    assert len(df_no_target) - len(filtered) == 3
    remaining_big_partial = filtered[
        (filtered["Gr Liv Area"] > 4000) & (filtered["Sale Condition"] == "Partial")
    ]
    assert remaining_big_partial.empty


def test_structural_missing_eliminates_structural_nulls():
    df = handle_structural_missing(load_raw_data())
    for col in STRUCTURAL_CAT_COLS:
        if col in df.columns:
            assert df[col].isna().sum() == 0
    for col in STRUCTURAL_NUM_ZERO_COLS:
        if col in df.columns:
            assert df[col].isna().sum() == 0
    assert df["Garage Yr Blt"].isna().sum() == 0


def test_feature_engineering_outputs_valid_non_negative_values():
    df = prepare_dataset()
    expected_new = [
        "HouseAge",
        "YearsSinceRemod",
        "IsRemodeled",
        "TotalSF",
        "TotalBath",
        "TotalPorchSF",
        "HasBasement",
        "HasGarage",
        "HasFireplace",
        "Has2ndFloor",
        "HasPool",
        "LivingLotRatio",
    ]
    for col in expected_new:
        assert col in df.columns
    assert (df["HouseAge"] >= 0).all()
    assert (df["YearsSinceRemod"] >= 0).all()
    assert np.allclose(df["TotalSF"], df["Total Bsmt SF"] + df["Gr Liv Area"])


def test_stratified_split_preserves_price_distribution():
    df = prepare_dataset()
    X, y = make_xy(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert "SalePrice" not in X_train.columns
    assert "Order" not in X_train.columns
    assert "PID" not in X_train.columns
    # Stratified split should keep train/test medians within 5%
    rel_diff = abs(y_train.median() - y_test.median()) / y_train.median()
    assert rel_diff < 0.05


def test_group_median_imputer_uses_only_fit_medians():
    train = pd.DataFrame(
        {
            "Neighborhood": ["A", "A", "B", "B"],
            "Lot Frontage": [60.0, 80.0, 100.0, np.nan],
        }
    )
    test = pd.DataFrame(
        {
            "Neighborhood": ["A", "B", "C"],
            "Lot Frontage": [np.nan, np.nan, np.nan],
        }
    )
    imp = GroupMedianImputer("Neighborhood", "Lot Frontage").fit(train)
    out = imp.transform(test)
    assert out["Lot Frontage"].iloc[0] == 70.0
    assert out["Lot Frontage"].iloc[1] == 100.0
    assert out["Lot Frontage"].iloc[2] == 80.0  # global train median of [60, 80, 100]


def test_ordinal_quality_encoder_preserves_ranking():
    df = pd.DataFrame({"Kitchen Qual": ["Po", "Fa", "TA", "Gd", "Ex"]})
    enc = OrdinalQualityEncoder().fit(df)
    arr = enc.transform(df).ravel()
    assert list(arr) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_quantile_clipper_caps_extremes():
    arr = np.array([[0.0], [10.0], [20.0], [30.0], [1000.0]])
    clipper = QuantileClipper(lower_q=0.1, upper_q=0.8).fit(arr)
    out = clipper.transform(np.array([[-500.0], [25.0], [9999.0]]))
    assert out[0, 0] > -500.0
    assert out[1, 0] == 25.0
    assert out[2, 0] < 9999.0
