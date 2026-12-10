"""Automated endpoint tests for the FastAPI valuation microservice (in-memory ASGI)."""

from __future__ import annotations

import asyncio
import httpx

from api.main import app


def _request(method: str, path: str, json: dict | None = None) -> httpx.Response:
    async def _call() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=json)

    return asyncio.run(_call())


def test_health_and_model_info():
    res = _request("GET", "/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["holdout_r2"] > 0.90

    info = _request("GET", "/model-info")
    assert info.status_code == 200
    meta = info.json()
    assert "slice_evaluation" in meta
    assert "training_distribution" in meta
    assert "conformal_intervals" in meta


def test_presets_endpoint():
    res = _request("GET", "/presets")
    assert res.status_code == 200
    data = res.json()
    assert {"compacta", "familiar", "alto_padrao"}.issubset(data.keys())


def test_predict_metric_and_imperial_consistency():
    metric_payload = {
        "unit": "m²",
        "neighborhood": "CollgCr",
        "overall_qual": 7,
        "gr_liv_area": 160.0,
        "total_bsmt_area": 90.0,
        "lot_area": 900.0,
        "year_built": 2003,
        "year_remod": 2004,
        "garage_cars": 2,
    }
    res_m2 = _request("POST", "/predict", json=metric_payload)
    assert res_m2.status_code == 200
    d_m2 = res_m2.json()

    assert d_m2["p10_price_usd"] < d_m2["predicted_price_usd"] < d_m2["p90_price_usd"]
    assert d_m2["ood_check"]["status"] == "normal"
    assert len(d_m2["top_shap_factors"]) == 8
    assert len(d_m2["comparable_sales"]) == 5

    imperial_payload = {
        **metric_payload,
        "unit": "ft²",
        "gr_liv_area": 160.0 * 10.7639104167,
        "total_bsmt_area": 90.0 * 10.7639104167,
        "lot_area": 900.0 * 10.7639104167,
    }
    res_ft2 = _request("POST", "/predict", json=imperial_payload)
    assert res_ft2.status_code == 200
    d_ft2 = res_ft2.json()
    assert abs(d_m2["predicted_price_usd"] - d_ft2["predicted_price_usd"]) < 1.0


def test_predict_triggers_ood_alert_on_extreme_area():
    res = _request(
        "POST",
        "/predict",
        json={
            "unit": "m²",
            "neighborhood": "NridgHt",
            "overall_qual": 9,
            "gr_liv_area": 420.0,
            "total_bsmt_area": 250.0,
            "lot_area": 4000.0,
            "year_built": 2008,
            "year_remod": 2008,
            "include_comps": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ood_check"]["status"] == "ood"
    assert data["ood_check"]["n_alerts"] >= 1
    assert data["comparable_sales"] is None


def test_predict_rejects_invalid_neighborhood():
    res = _request("POST", "/predict", json={"neighborhood": "BairroInexistente"})
    assert res.status_code == 422


def test_what_if_endpoint():
    res = _request(
        "POST",
        "/what-if",
        json={
            "unit": "m²",
            "neighborhood": "CollgCr",
            "overall_qual": 6,
            "gr_liv_area": 140.0,
            "total_bsmt_area": 80.0,
            "lot_area": 850.0,
            "year_built": 1998,
            "year_remod": 1998,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["base_predicted_price_usd"] > 0
    assert len(body["scenarios"]) >= 3
