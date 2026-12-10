"""Integration tests for UI chart builders, HTML renderers, and all property presets."""

from __future__ import annotations

import pytest

from app.charts import (
    make_ab_delta_chart,
    make_actual_vs_predicted_chart,
    make_global_shap_chart,
    make_market_neighborhood_chart,
    make_market_scatter_chart,
    make_residuals_chart,
    make_shap_waterfall_chart,
    make_slice_evaluation_chart,
    make_valuation_range_chart,
    make_what_if_chart,
)
from app.styles import (
    render_ab_comparison_cards,
    render_model_kpi_grid,
    render_ood_banner,
    render_studio_header,
    render_valuation_hero,
)
from src.config import NEIGHBORHOOD_NAMES, PROPERTY_PRESETS
from src.inference import (
    PropertyInput,
    compare_properties,
    detect_out_of_distribution,
    explain_prediction_shap,
    find_comparable_homes,
    load_model_bundle,
    predict_valuation,
    simulate_what_if_scenarios,
    sqft_to_sqm,
)


@pytest.fixture(scope="module")
def bundle():
    return load_model_bundle()


def test_all_presets_run_end_to_end_and_render_charts(bundle):
    header_html = render_studio_header(bundle.metadata)
    assert "Ames Valuation Studio" in header_html
    assert "Holdout R²" in header_html

    kpi_html = render_model_kpi_grid(bundle.metadata)
    assert "Cobertura P10–P90" in kpi_html

    prices = {}
    for preset_key, cfg in PROPERTY_PRESETS.items():
        prop = PropertyInput(
            neighborhood=cfg["neighborhood"],
            overall_qual=cfg["overall_qual"],
            overall_cond=cfg["overall_cond"],
            gr_liv_area_sqft=cfg["gr_liv_area_sqft"],
            total_bsmt_sf_sqft=cfg["total_bsmt_sf_sqft"],
            lot_area_sqft=cfg["lot_area_sqft"],
            year_built=cfg["year_built"],
            year_remod=cfg["year_remod"],
            bedrooms=cfg["bedrooms"],
            full_bath=cfg["full_bath"],
            half_bath=cfg["half_bath"],
            garage_cars=cfg["garage_cars"],
            fireplaces=cfg["fireplaces"],
            central_air=cfg["central_air"],
            kitchen_qual=cfg["kitchen_qual"],
            house_style=cfg["house_style"],
        )
        val = predict_valuation(prop, bundle)
        prices[preset_key] = val["predicted_price"]
        shap_res = explain_prediction_shap(val["input_df"], bundle, val["predicted_price"])
        comps = find_comparable_homes(prop, bundle.reference_df, val["predicted_price"])
        what_if = simulate_what_if_scenarios(prop, bundle, val["predicted_price"], unit="m²")

        nb_label = NEIGHBORHOOD_NAMES.get(prop.neighborhood, prop.neighborhood)
        hero_html = render_valuation_hero(
            val,
            nb_label,
            unit="m²",
            area_liv_display=sqft_to_sqm(prop.gr_liv_area_sqft),
            total_area_display=sqft_to_sqm(prop.total_sf_sqft),
        )
        assert "$" in hero_html
        assert len(comps) == 5

        # Ensure every Plotly figure builds cleanly with traces
        assert len(make_valuation_range_chart(val, nb_label).data) >= 4
        assert len(make_shap_waterfall_chart(shap_res).data) == 1
        assert len(make_what_if_chart(what_if).data) == 1

    # Sanity ordering across the 3 realistic presets
    assert prices["compacta"] < prices["familiar"] < prices["alto_padrao"]


def test_market_and_diagnostic_charts_build_cleanly(bundle):
    assert len(make_market_neighborhood_chart(bundle.reference_df, "CollgCr", "median_price").data) == 1
    assert len(make_market_neighborhood_chart(bundle.reference_df, "CollgCr", "unit_price").data) == 1
    assert len(make_market_scatter_chart(bundle.reference_df, 160.0, 215000.0, unit="m²").data) == 2
    assert len(make_actual_vs_predicted_chart(bundle.holdout_eval).data) == 3
    assert len(make_residuals_chart(bundle.holdout_eval).data) == 1
    assert len(make_global_shap_chart(bundle.metadata["global_shap"]).data) == 1
    for key in ("by_price_tier", "by_era", "by_quality_band"):
        assert len(make_slice_evaluation_chart(bundle.metadata["slice_evaluation"][key]).data) == 2

    prop_a = PropertyInput(overall_qual=5)
    prop_b = PropertyInput(overall_qual=8)
    va, vb = predict_valuation(prop_a, bundle), predict_valuation(prop_b, bundle)
    sa = explain_prediction_shap(va["input_df"], bundle, va["predicted_price"])
    sb = explain_prediction_shap(vb["input_df"], bundle, vb["predicted_price"])
    comp = compare_properties(prop_a, va, sa, prop_b, vb, sb)
    assert len(make_ab_delta_chart(comp).data) == 1
    assert "Diferença líquida" in render_ab_comparison_cards(comp, "College Creek", "College Creek", "m²")

    ood = detect_out_of_distribution(PropertyInput(gr_liv_area_sqft=4500.0), bundle.metadata)
    assert "Out-of-Distribution" in render_ood_banner(ood)
