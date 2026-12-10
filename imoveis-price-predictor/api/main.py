"""FastAPI microservice exposing Ames Valuation Studio predictions, CQR intervals, SHAP, and comps."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    HOUSE_STYLE_LABELS,
    KITCHEN_QUAL_LABELS,
    NEIGHBORHOOD_NAMES,
    PROPERTY_PRESETS,
    REFERENCE_SALE_YEAR,
)
from src.inference import (  # noqa: E402
    ModelBundle,
    PropertyInput,
    detect_out_of_distribution,
    explain_prediction_shap,
    find_comparable_homes,
    load_model_bundle,
    predict_valuation,
    simulate_what_if_scenarios,
    sqm_to_sqft,
)

_STATE: dict[str, ModelBundle] = {}


def _get_bundle() -> ModelBundle:
    if "bundle" not in _STATE:
        _STATE["bundle"] = load_model_bundle()
    return _STATE["bundle"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _get_bundle()
    yield


app = FastAPI(
    title="Ames Valuation Studio API",
    description=(
        "API REST de avaliação automatizada de imóveis residenciais (Ames Housing) "
        "com XGBoost em escala logarítmica, intervalos calibrados P10–P90 (CQR), "
        "detecção Out-of-Distribution (OOD), explicabilidade SHAP reconciliada e imóveis comparáveis."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PropertyRequest(BaseModel):
    """Input payload for real estate valuation (supports metric m² or imperial ft²)."""

    unit: Literal["m²", "ft²"] = Field(default="m²", description="Unidade de área do payload.")
    neighborhood: str = Field(default="CollgCr", examples=["CollgCr", "NridgHt", "BrkSide"])
    overall_qual: int = Field(default=7, ge=1, le=10)
    overall_cond: int = Field(default=5, ge=1, le=10)
    gr_liv_area: float = Field(default=160.0, gt=20.0, le=10000.0, description="Área útil.")
    total_bsmt_area: float = Field(default=89.0, ge=0.0, le=8000.0, description="Área do porão.")
    lot_area: float = Field(default=910.0, gt=50.0, le=250000.0, description="Área do terreno.")
    year_built: int = Field(default=2003, ge=1872, le=REFERENCE_SALE_YEAR)
    year_remod: int = Field(default=2004, ge=1872, le=REFERENCE_SALE_YEAR)
    bedrooms: int = Field(default=3, ge=0, le=10)
    full_bath: int = Field(default=2, ge=0, le=6)
    half_bath: int = Field(default=1, ge=0, le=4)
    garage_cars: int = Field(default=2, ge=0, le=5)
    fireplaces: int = Field(default=1, ge=0, le=4)
    central_air: bool = Field(default=True)
    kitchen_qual: Literal["Ex", "Gd", "TA", "Fa", "Po"] = Field(default="Gd")
    house_style: str = Field(default="2Story")
    include_comps: bool = Field(default=True, description="Retornar os 5 imóveis comparáveis reais.")

    @field_validator("neighborhood")
    @classmethod
    def validate_neighborhood(cls, value: str) -> str:
        if value not in NEIGHBORHOOD_NAMES:
            valid = ", ".join(sorted(NEIGHBORHOOD_NAMES.keys()))
            raise ValueError(f"Bairro '{value}' inválido. Valores aceitos: {valid}")
        return value

    @field_validator("house_style")
    @classmethod
    def validate_house_style(cls, value: str) -> str:
        if value not in HOUSE_STYLE_LABELS:
            valid = ", ".join(sorted(HOUSE_STYLE_LABELS.keys()))
            raise ValueError(f"Estilo '{value}' inválido. Valores aceitos: {valid}")
        return value

    @field_validator("kitchen_qual")
    @classmethod
    def validate_kitchen_qual(cls, value: str) -> str:
        if value not in KITCHEN_QUAL_LABELS:
            raise ValueError(f"Qualidade de cozinha inválida: {value}")
        return value

    def to_property_input(self) -> PropertyInput:
        conv = sqm_to_sqft if self.unit == "m²" else float
        return PropertyInput(
            neighborhood=self.neighborhood,
            overall_qual=self.overall_qual,
            overall_cond=self.overall_cond,
            gr_liv_area_sqft=conv(self.gr_liv_area),
            total_bsmt_sf_sqft=conv(self.total_bsmt_area),
            lot_area_sqft=conv(self.lot_area),
            year_built=self.year_built,
            year_remod=max(self.year_built, self.year_remod),
            bedrooms=self.bedrooms,
            full_bath=self.full_bath,
            half_bath=self.half_bath,
            garage_cars=self.garage_cars,
            fireplaces=self.fireplaces,
            central_air=self.central_air,
            kitchen_qual=self.kitchen_qual,
            house_style=self.house_style,
            yr_sold=REFERENCE_SALE_YEAR,
        )


class ShapFactor(BaseModel):
    feature: str
    label_pt: str
    impact_dollar: float
    impact_pct: float


class OodAlert(BaseModel):
    feature: str
    label_pt: str
    severity: str
    message: str


class OodCheck(BaseModel):
    status: Literal["normal", "ood"]
    n_alerts: int
    alerts: list[OodAlert]


class ValuationResponse(BaseModel):
    predicted_price_usd: float
    p10_price_usd: float
    p90_price_usd: float
    spread_half_pct: float
    price_per_sqm_usd: float
    price_per_sqft_usd: float
    neighborhood_code: str
    neighborhood_name: str
    neighborhood_median_usd: float
    delta_vs_neighborhood_pct: float
    market_percentile: float
    empirical_coverage_pct: float
    shap_base_price_usd: float
    top_shap_factors: list[ShapFactor]
    ood_check: OodCheck
    comparable_sales: list[dict] | None = None


@app.get("/health", tags=["Operações"])
def health_check() -> dict[str, object]:
    bundle = _get_bundle()
    return {
        "status": "ok",
        "model": bundle.metadata["production_model"]["name"],
        "trained_at_utc": bundle.metadata["trained_at_utc"],
        "holdout_r2": bundle.metadata["production_model"]["metrics_holdout"]["R2"],
    }


@app.get("/model-info", tags=["Modelo"])
def model_info() -> dict[str, object]:
    bundle = _get_bundle()
    return bundle.metadata


@app.get("/presets", tags=["Utilitários"])
def list_presets() -> dict[str, dict]:
    return PROPERTY_PRESETS


@app.post("/predict", response_model=ValuationResponse, tags=["Avaliação"])
def predict_endpoint(payload: PropertyRequest) -> ValuationResponse:
    try:
        bundle = _get_bundle()
        prop = payload.to_property_input()
        val = predict_valuation(prop, bundle)
        shap_res = explain_prediction_shap(val["input_df"], bundle, val["predicted_price"], top_n=8)
        ood = detect_out_of_distribution(prop, bundle.metadata, unit=payload.unit)

        comps_records = None
        if payload.include_comps:
            comps_df = find_comparable_homes(prop, bundle.reference_df, val["predicted_price"], k=5)
            comps_records = comps_df.to_dict(orient="records")

        factors = [
            ShapFactor(
                feature=str(row["feature"]),
                label_pt=str(row["label_pt"]),
                impact_dollar=round(float(row["impact_dollar"]), 2),
                impact_pct=round(float(row["impact_pct"]), 2),
            )
            for _, row in shap_res["top_factors"].iterrows()
        ]

        return ValuationResponse(
            predicted_price_usd=round(float(val["predicted_price"]), 2),
            p10_price_usd=round(float(val["p10_price"]), 2),
            p90_price_usd=round(float(val["p90_price"]), 2),
            spread_half_pct=round(float(val["spread_half_pct"]), 2),
            price_per_sqm_usd=round(float(val["price_per_sqm_liv"]), 2),
            price_per_sqft_usd=round(float(val["price_per_sqft_liv"]), 2),
            neighborhood_code=prop.neighborhood,
            neighborhood_name=NEIGHBORHOOD_NAMES.get(prop.neighborhood, prop.neighborhood),
            neighborhood_median_usd=round(float(val["neighborhood_median"]), 2),
            delta_vs_neighborhood_pct=round(float(val["delta_vs_nb_pct"]), 2),
            market_percentile=round(float(val["market_percentile"]), 1),
            empirical_coverage_pct=round(float(val["empirical_coverage_pct"]), 2),
            shap_base_price_usd=round(float(shap_res["base_price"]), 2),
            top_shap_factors=factors,
            ood_check=OodCheck(**ood),
            comparable_sales=comps_records,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/what-if", tags=["Avaliação"])
def what_if_endpoint(payload: PropertyRequest) -> dict[str, object]:
    bundle = _get_bundle()
    prop = payload.to_property_input()
    val = predict_valuation(prop, bundle)
    what_if_df = simulate_what_if_scenarios(
        prop, bundle, val["predicted_price"], unit=payload.unit
    )
    return {
        "base_predicted_price_usd": round(float(val["predicted_price"]), 2),
        "scenarios": what_if_df.to_dict(orient="records"),
    }
