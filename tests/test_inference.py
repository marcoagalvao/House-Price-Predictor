"""Regression and integration tests for inference, calibrated intervals, SHAP, comps, and what-if."""

from __future__ import annotations

import pytest

from src.inference import (
    PropertyInput,
    build_appraisal_report_markdown,
    build_consistent_property_frame,
    explain_prediction_shap,
    find_comparable_homes,
    load_model_bundle,
    predict_valuation,
    simulate_what_if_scenarios,
    sqft_to_sqm,
    sqm_to_sqft,
)


@pytest.fixture(scope="module")
def bundle():
    return load_model_bundle()


def test_unit_conversion_roundtrip():
    sqm = 165.0
    assert pytest.approx(sqft_to_sqm(sqm_to_sqft(sqm)), rel=1e-6) == sqm


def test_inference_frame_never_overwrites_user_area_or_age(bundle):
    """Regression guard against the original add_features() overwrite bug."""
    prop = PropertyInput(
        neighborhood="CollgCr",
        overall_qual=8,
        gr_liv_area_sqft=2400.0,
        total_bsmt_sf_sqft=1200.0,
        year_built=2006,
        year_remod=2008,
        garage_cars=3,
        fireplaces=2,
        house_style="2Story",
    )
    frame = build_consistent_property_frame(prop, bundle.reference_df, bundle.feature_columns)
    assert frame["Gr Liv Area"].iloc[0] == pytest.approx(2400.0)
    assert frame["Total Bsmt SF"].iloc[0] == pytest.approx(1200.0)
    assert frame["TotalSF"].iloc[0] == pytest.approx(3600.0)
    assert frame["HouseAge"].iloc[0] == 4
    assert frame["1st Flr SF"].iloc[0] + frame["2nd Flr SF"].iloc[0] == pytest.approx(2400.0)


def test_physical_consistency_when_garage_and_basement_absent(bundle):
    prop = PropertyInput(
        neighborhood="OldTown",
        overall_qual=5,
        gr_liv_area_sqft=1050.0,
        total_bsmt_sf_sqft=0.0,
        garage_cars=0,
        fireplaces=0,
        house_style="1Story",
    )
    frame = build_consistent_property_frame(prop, bundle.reference_df, bundle.feature_columns)
    assert frame["Total Bsmt SF"].iloc[0] == 0.0
    assert frame["Bsmt Qual"].iloc[0] == "NoFeature"
    assert frame["HasBasement"].iloc[0] == 0
    assert frame["Garage Cars"].iloc[0] == 0
    assert frame["Garage Area"].iloc[0] == 0.0
    assert frame["Garage Type"].iloc[0] == "NoFeature"
    assert frame["HasGarage"].iloc[0] == 0
    assert frame["Fireplace Qu"].iloc[0] == "NoFeature"
    assert frame["1st Flr SF"].iloc[0] == pytest.approx(1050.0)
    assert frame["2nd Flr SF"].iloc[0] == 0.0


def test_prediction_intervals_and_economic_monotonicity(bundle):
    small_low = PropertyInput(
        neighborhood="OldTown",
        overall_qual=4,
        gr_liv_area_sqft=900.0,
        total_bsmt_sf_sqft=400.0,
        year_built=1940,
        year_remod=1960,
        garage_cars=1,
        kitchen_qual="Fa",
    )
    large_high = PropertyInput(
        neighborhood="NridgHt",
        overall_qual=9,
        gr_liv_area_sqft=2600.0,
        total_bsmt_sf_sqft=1600.0,
        year_built=2008,
        year_remod=2009,
        garage_cars=3,
        kitchen_qual="Ex",
    )

    val_low = predict_valuation(small_low, bundle)
    val_high = predict_valuation(large_high, bundle)

    assert val_low["p10_price"] < val_low["predicted_price"] < val_low["p90_price"]
    assert val_high["p10_price"] < val_high["predicted_price"] < val_high["p90_price"]
    assert val_high["predicted_price"] > val_low["predicted_price"] * 2.5

    # Increasing living area alone must increase price meaningfully
    base_prop = PropertyInput(gr_liv_area_sqft=1100.0, total_bsmt_sf_sqft=800.0)
    bigger_prop = PropertyInput(gr_liv_area_sqft=2300.0, total_bsmt_sf_sqft=800.0)
    assert (
        predict_valuation(bigger_prop, bundle)["predicted_price"]
        > predict_valuation(base_prop, bundle)["predicted_price"] + 25_000
    )


def test_shap_reconciles_to_exact_predicted_price(bundle):
    prop = PropertyInput()
    val = predict_valuation(prop, bundle)
    shap_res = explain_prediction_shap(val["input_df"], bundle, val["predicted_price"])

    total_reconstructed = shap_res["base_price"] + shap_res["all_factors"]["impact_dollar"].sum()
    assert total_reconstructed == pytest.approx(val["predicted_price"], abs=1.0)
    # Ensure one-hot columns were grouped (no duplicate raw feature names)
    assert shap_res["all_factors"]["feature"].is_unique


def test_comparable_homes_and_what_if_and_report(bundle):
    prop = PropertyInput()
    val = predict_valuation(prop, bundle)
    shap_res = explain_prediction_shap(val["input_df"], bundle, val["predicted_price"])
    comps = find_comparable_homes(prop, bundle.reference_df, val["predicted_price"], k=5)
    what_if = simulate_what_if_scenarios(prop, bundle, val["predicted_price"], unit="m²")

    assert len(comps) == 5
    assert (comps["Similaridade (%)"] > 0).all() and (comps["Similaridade (%)"] <= 100).all()
    assert not what_if.empty
    assert what_if["Impacto (USD)"].max() > 0

    report = build_appraisal_report_markdown(prop, val, shap_res, comps, what_if, unit="m²")
    assert "Laudo Estimativo de Valor Imobiliário" in report
    assert "Imóveis Comparáveis Reais" in report
