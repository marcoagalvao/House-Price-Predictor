"""Domain-consistent inference, reconciled SHAP attribution, comparable sales, and what-if simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
import joblib
import numpy as np
import pandas as pd
import shap

from .config import (
    FEATURE_LABELS_PT,
    HOLDOUT_EVAL_PATH,
    HOUSE_STYLE_LABELS,
    KITCHEN_QUAL_LABELS,
    METADATA_PATH,
    MODEL_POINT_PATH,
    MODEL_Q10_PATH,
    MODEL_Q90_PATH,
    NEIGHBORHOOD_NAMES,
    REFERENCE_SALE_YEAR,
    SQFT_PER_SQM,
    TARGET,
)
from .data import add_features, handle_structural_missing, make_xy, prepare_dataset
from .train import _extract_source_feature_name


def sqm_to_sqft(sqm: float) -> float:
    return float(sqm) * SQFT_PER_SQM


def sqft_to_sqm(sqft: float) -> float:
    return float(sqft) / SQFT_PER_SQM


@dataclass(frozen=True)
class PropertyInput:
    """Canonical representation of user-specified property attributes (imperial internal units)."""

    neighborhood: str = "CollgCr"
    overall_qual: int = 7
    overall_cond: int = 5
    gr_liv_area_sqft: float = 1720.0
    total_bsmt_sf_sqft: float = 960.0
    lot_area_sqft: float = 9800.0
    year_built: int = 2003
    year_remod: int = 2004
    bedrooms: int = 3
    full_bath: int = 2
    half_bath: int = 1
    garage_cars: int = 2
    fireplaces: int = 1
    central_air: bool = True
    kitchen_qual: str = "Gd"
    house_style: str = "2Story"
    yr_sold: int = REFERENCE_SALE_YEAR

    def __post_init__(self) -> None:
        if not (1 <= self.overall_qual <= 10):
            raise ValueError("overall_qual deve estar entre 1 e 10.")
        if not (1 <= self.overall_cond <= 10):
            raise ValueError("overall_cond deve estar entre 1 e 10.")
        if self.gr_liv_area_sqft <= 0:
            raise ValueError("gr_liv_area_sqft deve ser maior que zero.")
        if self.total_bsmt_sf_sqft < 0:
            raise ValueError("total_bsmt_sf_sqft não pode ser negativo.")
        if self.lot_area_sqft <= 0:
            raise ValueError("lot_area_sqft deve ser maior que zero.")

    @property
    def total_sf_sqft(self) -> float:
        return self.gr_liv_area_sqft + self.total_bsmt_sf_sqft

    @property
    def house_age(self) -> int:
        return max(0, self.yr_sold - self.year_built)

    @property
    def effective_year_remod(self) -> int:
        return max(self.year_built, min(self.year_remod, self.yr_sold))


@dataclass
class ModelBundle:
    point_model: object
    q10_model: object
    q90_model: object
    metadata: dict
    holdout_eval: pd.DataFrame
    reference_df: pd.DataFrame
    feature_columns: list[str]
    shap_explainer: object


def load_model_bundle() -> ModelBundle:
    """Load trained models, conformal metadata, holdout evaluation, and reference data."""
    point_model = joblib.load(MODEL_POINT_PATH)
    q10_model = joblib.load(MODEL_Q10_PATH)
    q90_model = joblib.load(MODEL_Q90_PATH)

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    with open(HOLDOUT_EVAL_PATH, encoding="utf-8") as f:
        holdout_eval = pd.DataFrame(json.load(f))

    reference_df = prepare_dataset()
    X_ref, _ = make_xy(reference_df)
    shap_explainer = shap.TreeExplainer(point_model.named_steps["model"])

    return ModelBundle(
        point_model=point_model,
        q10_model=q10_model,
        q90_model=q90_model,
        metadata=metadata,
        holdout_eval=holdout_eval,
        reference_df=reference_df,
        feature_columns=list(X_ref.columns),
        shap_explainer=shap_explainer,
    )


def _select_peer_cohort(prop: PropertyInput, reference_df: pd.DataFrame) -> pd.DataFrame:
    """Select similar Ames homes to derive realistic defaults for unexposed secondary fields."""
    same_nb = reference_df[reference_df["Neighborhood"] == prop.neighborhood]
    same_nb_qual = same_nb[(same_nb["Overall Qual"] - prop.overall_qual).abs() <= 1]
    if len(same_nb_qual) >= 8:
        return same_nb_qual
    if len(same_nb) >= 6:
        return same_nb
    same_qual = reference_df[(reference_df["Overall Qual"] - prop.overall_qual).abs() <= 1]
    if len(same_qual) >= 15:
        return same_qual
    return reference_df


def _quality_tier_code(overall_qual: int) -> str:
    if overall_qual >= 9:
        return "Ex"
    if overall_qual >= 7:
        return "Gd"
    if overall_qual >= 4:
        return "TA"
    return "Fa"


def _garage_area_for_cars(garage_cars: int) -> float:
    lookup = {0: 0.0, 1: 300.0, 2: 528.0, 3: 780.0, 4: 960.0}
    if garage_cars in lookup:
        return lookup[garage_cars]
    return float(min(1400, max(0, garage_cars) * 250))


def build_consistent_property_frame(
    prop: PropertyInput,
    reference_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Build a single-row DataFrame preserving physical & mathematical consistency across features."""
    X_ref, _ = make_xy(reference_df)
    target_cols = feature_columns if feature_columns is not None else list(X_ref.columns)
    cohort = _select_peer_cohort(prop, reference_df)

    # 1. Start from peer cohort median (numeric) / mode (categorical) — never zero-mode corruption
    row: dict[str, object] = {}
    for col in X_ref.columns:
        series = cohort[col].dropna()
        if series.empty:
            series = X_ref[col].dropna()
        if pd.api.types.is_numeric_dtype(X_ref[col]):
            row[col] = float(series.median()) if not series.empty else 0.0
        else:
            modes = series.mode()
            row[col] = str(modes.iloc[0]) if not modes.empty else "NoFeature"

    # 2. Apply explicit user inputs
    year_remod = prop.effective_year_remod
    row["Neighborhood"] = prop.neighborhood
    row["Overall Qual"] = int(prop.overall_qual)
    row["Overall Cond"] = int(prop.overall_cond)
    row["Gr Liv Area"] = float(prop.gr_liv_area_sqft)
    row["Total Bsmt SF"] = float(prop.total_bsmt_sf_sqft)
    row["Lot Area"] = float(prop.lot_area_sqft)
    row["Year Built"] = int(prop.year_built)
    row["Year Remod/Add"] = int(year_remod)
    row["Yr Sold"] = int(prop.yr_sold)
    row["Bedroom AbvGr"] = int(prop.bedrooms)
    row["Full Bath"] = int(prop.full_bath)
    row["Half Bath"] = int(prop.half_bath)
    row["Garage Cars"] = int(prop.garage_cars)
    row["Fireplaces"] = int(prop.fireplaces)
    row["Central Air"] = "Y" if prop.central_air else "N"
    row["Kitchen Qual"] = prop.kitchen_qual
    row["House Style"] = prop.house_style

    # 3. Harmonize physically coupled attributes
    # 3a. Floor areas sum cleanly to Gr Liv Area
    row["Low Qual Fin SF"] = 0.0
    if prop.house_style in ("1Story", "SFoyer"):
        row["1st Flr SF"] = float(prop.gr_liv_area_sqft)
        row["2nd Flr SF"] = 0.0
    elif prop.house_style in ("1.5Fin", "1.5Unf"):
        first = round(prop.gr_liv_area_sqft * 0.68, 1)
        row["1st Flr SF"] = first
        row["2nd Flr SF"] = round(prop.gr_liv_area_sqft - first, 1)
    else:
        first = round(prop.gr_liv_area_sqft * 0.55, 1)
        row["1st Flr SF"] = first
        row["2nd Flr SF"] = round(prop.gr_liv_area_sqft - first, 1)

    # 3b. Total rooms above grade coherent with bedrooms & living area
    est_rooms = max(prop.bedrooms + 2, int(round(prop.gr_liv_area_sqft / 240.0)))
    row["TotRms AbvGrd"] = int(np.clip(est_rooms, 3, 14))

    # 3c. Exterior quality aligned gently with Overall Qual
    qual_code = _quality_tier_code(prop.overall_qual)
    row["Exter Qual"] = qual_code

    # 3d. Basement coherence
    if prop.total_bsmt_sf_sqft <= 0:
        row["Total Bsmt SF"] = 0.0
        row["BsmtFin SF 1"] = 0.0
        row["BsmtFin SF 2"] = 0.0
        row["Bsmt Unf SF"] = 0.0
        row["Bsmt Full Bath"] = 0.0
        row["Bsmt Half Bath"] = 0.0
        row["Bsmt Qual"] = "NoFeature"
        row["Bsmt Cond"] = "NoFeature"
        row["Bsmt Exposure"] = "NoFeature"
        row["BsmtFin Type 1"] = "NoFeature"
        row["BsmtFin Type 2"] = "NoFeature"
    else:
        bsmt_peers = cohort[cohort["Total Bsmt SF"] > 0]
        if not bsmt_peers.empty:
            fin_ratio = float(
                np.clip(
                    (bsmt_peers["BsmtFin SF 1"] / bsmt_peers["Total Bsmt SF"]).median(),
                    0.0,
                    0.85,
                )
            )
        else:
            fin_ratio = 0.45
        fin1 = round(prop.total_bsmt_sf_sqft * fin_ratio, 1)
        row["BsmtFin SF 1"] = fin1
        row["BsmtFin SF 2"] = 0.0
        row["Bsmt Unf SF"] = round(max(0.0, prop.total_bsmt_sf_sqft - fin1), 1)
        row["Bsmt Qual"] = qual_code
        if row.get("Bsmt Cond") == "NoFeature":
            row["Bsmt Cond"] = "TA"
        if row.get("Bsmt Exposure") == "NoFeature":
            row["Bsmt Exposure"] = "No"
        if row.get("BsmtFin Type 1") == "NoFeature":
            row["BsmtFin Type 1"] = "GLQ" if prop.overall_qual >= 7 else "ALQ"

    # 3e. Garage coherence
    if prop.garage_cars <= 0:
        row["Garage Cars"] = 0
        row["Garage Area"] = 0.0
        row["Garage Yr Blt"] = int(prop.year_built)
        row["Garage Type"] = "NoFeature"
        row["Garage Finish"] = "NoFeature"
        row["Garage Qual"] = "NoFeature"
        row["Garage Cond"] = "NoFeature"
    else:
        row["Garage Area"] = _garage_area_for_cars(prop.garage_cars)
        row["Garage Yr Blt"] = int(min(prop.yr_sold, max(prop.year_built, year_remod)))
        if row.get("Garage Type") == "NoFeature":
            row["Garage Type"] = "Attchd"
        if row.get("Garage Finish") == "NoFeature":
            row["Garage Finish"] = "Fin" if prop.overall_qual >= 8 else "RFn"
        if row.get("Garage Qual") == "NoFeature":
            row["Garage Qual"] = "TA"
        if row.get("Garage Cond") == "NoFeature":
            row["Garage Cond"] = "TA"

    # 3f. Fireplace coherence
    if prop.fireplaces <= 0:
        row["Fireplace Qu"] = "NoFeature"
    elif row.get("Fireplace Qu") == "NoFeature":
        row["Fireplace Qu"] = "Gd" if prop.overall_qual >= 7 else "TA"

    # 4. Run exact same deterministic transformations used during training
    input_df = pd.DataFrame([row])
    input_df = handle_structural_missing(input_df)
    input_df = add_features(input_df)

    # Guarantee exact column ordering and types
    for col in target_cols:
        if col not in input_df.columns:
            input_df[col] = np.nan
    return input_df[target_cols]


def predict_valuation(prop: PropertyInput, bundle: ModelBundle) -> dict[str, object]:
    """Produce point prediction, calibrated P10/P90 interval, and market positioning metrics."""
    input_df = build_consistent_property_frame(
        prop, bundle.reference_df, bundle.feature_columns
    )

    pred_log = float(bundle.point_model.predict(input_df)[0])
    q10_log = float(bundle.q10_model.predict(input_df)[0])
    q90_log = float(bundle.q90_model.predict(input_df)[0])

    margin = float(bundle.metadata["conformal_intervals"]["conformal_margin_log"])
    point_price = float(np.expm1(pred_log))
    raw_p10 = float(np.expm1(q10_log - margin))
    raw_p90 = float(np.expm1(q90_log + margin))

    # Guard against quantile crossing on out-of-distribution extremes
    p10_price = min(raw_p10, point_price * 0.97)
    p90_price = max(raw_p90, point_price * 1.03)

    ref = bundle.reference_df
    nb_prices = ref.loc[ref["Neighborhood"] == prop.neighborhood, TARGET]
    all_prices = ref[TARGET]

    nb_median = float(nb_prices.median()) if not nb_prices.empty else float(all_prices.median())
    market_median = float(all_prices.median())
    nb_percentile = (
        float((nb_prices <= point_price).mean() * 100.0) if not nb_prices.empty else 50.0
    )
    market_percentile = float((all_prices <= point_price).mean() * 100.0)

    liv_sqm = sqft_to_sqm(prop.gr_liv_area_sqft)
    total_sqm = sqft_to_sqm(prop.total_sf_sqft)

    return {
        "input_df": input_df,
        "predicted_price": point_price,
        "p10_price": p10_price,
        "p90_price": p90_price,
        "spread_half_pct": ((p90_price - p10_price) / 2.0) / point_price * 100.0,
        "price_per_sqft_liv": point_price / prop.gr_liv_area_sqft,
        "price_per_sqm_liv": point_price / liv_sqm,
        "price_per_sqft_total": point_price / prop.total_sf_sqft,
        "price_per_sqm_total": point_price / total_sqm,
        "neighborhood_median": nb_median,
        "neighborhood_count": int(len(nb_prices)),
        "market_median": market_median,
        "delta_vs_nb_pct": (point_price - nb_median) / nb_median * 100.0,
        "delta_vs_market_pct": (point_price - market_median) / market_median * 100.0,
        "nb_percentile": nb_percentile,
        "market_percentile": market_percentile,
        "target_coverage_pct": float(
            bundle.metadata["conformal_intervals"]["target_coverage_pct"]
        ),
        "empirical_coverage_pct": float(
            bundle.metadata["conformal_intervals"]["empirical_coverage_holdout_pct"]
        ),
    }


def explain_prediction_shap(
    input_df: pd.DataFrame,
    bundle: ModelBundle,
    predicted_price: float,
    top_n: int = 8,
) -> dict[str, object]:
    """Compute exact grouped SHAP contributions reconciled to dollar delta from baseline."""
    prep = bundle.point_model.named_steps["prep"]
    X_trans = prep.transform(input_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    shap_raw = bundle.shap_explainer.shap_values(X_trans)[0]
    expected_val = bundle.shap_explainer.expected_value
    if isinstance(expected_val, (np.ndarray, list)):
        expected_val = float(np.asarray(expected_val).ravel()[0])
    else:
        expected_val = float(expected_val)

    feature_names = prep.named_steps["columns"].get_feature_names_out()
    known_cols = set(input_df.columns)

    # Aggregate one-hot columns back to their original feature
    grouped_phi: dict[str, float] = {}
    for idx, fname in enumerate(feature_names):
        orig = _extract_source_feature_name(str(fname), known_cols)
        grouped_phi[orig] = grouped_phi.get(orig, 0.0) + float(shap_raw[idx])

    base_price = float(np.expm1(expected_val))
    total_phi = sum(grouped_phi.values())
    total_dollar_delta = predicted_price - base_price

    # Exact path-average dollar conversion preserving sign and additive closure
    if abs(total_phi) > 1e-9:
        scale_factor = total_dollar_delta / total_phi
    else:
        scale_factor = predicted_price

    rows = []
    for feat, phi in grouped_phi.items():
        dollar_impact = phi * scale_factor
        pct_impact = (math.exp(phi) - 1.0) * 100.0
        rows.append(
            {
                "feature": feat,
                "label_pt": FEATURE_LABELS_PT.get(feat, feat),
                "shap_log": phi,
                "impact_dollar": dollar_impact,
                "abs_dollar": abs(dollar_impact),
                "impact_pct": pct_impact,
            }
        )

    df_shap = pd.DataFrame(rows).sort_values("abs_dollar", ascending=False).reset_index(drop=True)
    top_df = df_shap.head(top_n).copy()
    rest_df = df_shap.iloc[top_n:]
    other_dollar = float(rest_df["impact_dollar"].sum()) if not rest_df.empty else 0.0
    other_log = float(rest_df["shap_log"].sum()) if not rest_df.empty else 0.0

    return {
        "base_price": base_price,
        "predicted_price": predicted_price,
        "top_factors": top_df,
        "all_factors": df_shap,
        "other_factors_dollar": other_dollar,
        "other_factors_count": int(len(rest_df)),
        "other_factors_pct": (math.exp(other_log) - 1.0) * 100.0,
    }


def find_comparable_homes(
    prop: PropertyInput,
    reference_df: pd.DataFrame,
    predicted_price: float,
    k: int = 5,
) -> pd.DataFrame:
    """Retrieve the k most comparable real historical sales from Ames Housing."""
    df = reference_df.copy()

    # Standardized domain-weighted distance
    features_weights = [
        ("Overall Qual", float(prop.overall_qual), 2.4),
        ("Gr Liv Area", float(prop.gr_liv_area_sqft), 2.2),
        ("Total Bsmt SF", float(prop.total_bsmt_sf_sqft), 1.3),
        ("Year Built", float(prop.year_built), 1.4),
        ("Garage Cars", float(prop.garage_cars), 1.1),
        ("Full Bath", float(prop.full_bath), 0.9),
        ("Lot Area", float(prop.lot_area_sqft), 0.8),
    ]

    sq_dist = np.zeros(len(df), dtype=float)
    total_w = 0.0
    for col, target_val, weight in features_weights:
        std = float(df[col].std()) or 1.0
        z_diff = (df[col].to_numpy(dtype=float) - target_val) / std
        sq_dist += weight * (z_diff**2)
        total_w += weight

    # Neighborhood penalty when different (encourages local comps without forcing poor matches)
    nb_mismatch = (df["Neighborhood"] != prop.neighborhood).astype(float).to_numpy()
    sq_dist += 1.6 * nb_mismatch
    total_w += 1.6

    dist = np.sqrt(sq_dist / total_w)
    similarity = np.exp(-0.75 * dist) * 100.0

    df["Similarity"] = similarity
    top = df.sort_values("Similarity", ascending=False).head(k).copy()

    result = pd.DataFrame(
        {
            "Bairro": top["Neighborhood"].map(lambda c: NEIGHBORHOOD_NAMES.get(c, c)),
            "Código Bairro": top["Neighborhood"],
            "Similaridade (%)": top["Similarity"].round(1),
            "Preço Real (USD)": top[TARGET].astype(float),
            "Diferença vs Estimativa (%)": (
                (top[TARGET].astype(float) - predicted_price) / predicted_price * 100.0
            ).round(1),
            "Qualidade": top["Overall Qual"].astype(int),
            "Área Útil (ft²)": top["Gr Liv Area"].astype(float),
            "Área Útil (m²)": top["Gr Liv Area"].astype(float).map(sqft_to_sqm).round(1),
            "Porão (ft²)": top["Total Bsmt SF"].astype(float),
            "Porão (m²)": top["Total Bsmt SF"].astype(float).map(sqft_to_sqm).round(1),
            "Ano": top["Year Built"].astype(int),
            "Vagas": top["Garage Cars"].astype(int),
            "Ano Venda": top["Yr Sold"].astype(int),
        }
    ).reset_index(drop=True)
    return result


def simulate_what_if_scenarios(
    prop: PropertyInput,
    bundle: ModelBundle,
    base_price: float,
    unit: str = "m²",
) -> pd.DataFrame:
    """Simulate actionable upgrade scenarios using the full ML model to quantify value uplift."""
    scenarios: list[tuple[str, str, PropertyInput]] = []

    if prop.overall_qual < 10:
        scenarios.append(
            (
                f"Elevar qualidade geral ({prop.overall_qual} → {prop.overall_qual + 1})",
                "Acabamento e materiais",
                replace(prop, overall_qual=prop.overall_qual + 1),
            )
        )

    area_delta_label = "+20 m² na área útil" if unit == "m²" else "+215 ft² na área útil"
    scenarios.append(
        (
            f"Ampliação ({area_delta_label})",
            "Expansão estrutural",
            replace(prop, gr_liv_area_sqft=prop.gr_liv_area_sqft + sqm_to_sqft(20.0)),
        )
    )

    if prop.kitchen_qual != "Ex":
        next_kitchen = "Ex" if prop.kitchen_qual == "Gd" else "Gd"
        scenarios.append(
            (
                f"Reformar cozinha ({prop.kitchen_qual} → {next_kitchen})",
                "Upgrade de ambiente",
                replace(prop, kitchen_qual=next_kitchen),
            )
        )

    if prop.garage_cars < 4:
        scenarios.append(
            (
                f"Adicionar +1 vaga de garagem ({prop.garage_cars} → {prop.garage_cars + 1})",
                "Infraestrutura",
                replace(prop, garage_cars=prop.garage_cars + 1),
            )
        )

    if not prop.central_air:
        scenarios.append(
            (
                "Instalar ar-condicionado central",
                "Conforto térmico",
                replace(prop, central_air=True),
            )
        )
    elif prop.fireplaces < 3:
        scenarios.append(
            (
                f"Adicionar lareira ({prop.fireplaces} → {prop.fireplaces + 1})",
                "Conforto e apelo",
                replace(prop, fireplaces=prop.fireplaces + 1),
            )
        )

    if prop.effective_year_remod < prop.yr_sold - 2:
        scenarios.append(
            (
                f"Reforma geral recente (ano {prop.yr_sold})",
                "Modernização",
                replace(
                    prop,
                    year_remod=prop.yr_sold,
                    overall_cond=min(10, max(prop.overall_cond, 7)),
                ),
            )
        )

    if prop.total_bsmt_sf_sqft < 400:
        bsmt_lbl = "+50 m² de porão útil" if unit == "m²" else "+540 ft² de porão útil"
        scenarios.append(
            (
                f"Aproveitamento de porão ({bsmt_lbl})",
                "Expansão estrutural",
                replace(prop, total_bsmt_sf_sqft=prop.total_bsmt_sf_sqft + sqm_to_sqft(50.0)),
            )
        )

    rows = []
    for label, category, modified_prop in scenarios:
        mod_df = build_consistent_property_frame(
            modified_prop, bundle.reference_df, bundle.feature_columns
        )
        new_price = float(np.expm1(bundle.point_model.predict(mod_df)[0]))
        delta = new_price - base_price
        delta_pct = (delta / base_price) * 100.0
        rows.append(
            {
                "Cenário": label,
                "Categoria": category,
                "Novo Preço (USD)": round(new_price, 2),
                "Impacto (USD)": round(delta, 2),
                "Impacto (%)": round(delta_pct, 2),
            }
        )

    return pd.DataFrame(rows).sort_values("Impacto (USD)", ascending=False).reset_index(drop=True)


def build_appraisal_report_markdown(
    prop: PropertyInput,
    valuation: dict[str, object],
    shap_result: dict[str, object],
    comps_df: pd.DataFrame,
    what_if_df: pd.DataFrame,
    unit: str = "m²",
) -> str:
    """Generate a clean, downloadable Markdown appraisal report for the simulated property."""
    nb_label = NEIGHBORHOOD_NAMES.get(prop.neighborhood, prop.neighborhood)
    area_liv = (
        f"{sqft_to_sqm(prop.gr_liv_area_sqft):,.1f} m² ({prop.gr_liv_area_sqft:,.0f} ft²)"
        if unit == "m²"
        else f"{prop.gr_liv_area_sqft:,.0f} ft² ({sqft_to_sqm(prop.gr_liv_area_sqft):,.1f} m²)"
    )
    area_bsmt = (
        f"{sqft_to_sqm(prop.total_bsmt_sf_sqft):,.1f} m²"
        if unit == "m²"
        else f"{prop.total_bsmt_sf_sqft:,.0f} ft²"
    )
    area_lot = (
        f"{sqft_to_sqm(prop.lot_area_sqft):,.0f} m²"
        if unit == "m²"
        else f"{prop.lot_area_sqft:,.0f} ft²"
    )
    unit_price = (
        f"${valuation['price_per_sqm_liv']:,.0f}/m²"
        if unit == "m²"
        else f"${valuation['price_per_sqft_liv']:,.0f}/ft²"
    )

    lines = [
        "# Laudo Estimativo de Valor Imobiliário — Ames Valuation Studio",
        "",
        "## 1. Resumo da Avaliação",
        f"- **Valor Estimado (Ponto Central):** ${valuation['predicted_price']:,.0f}",
        f"- **Intervalo Calibrado (P10 – P90 | ~{valuation['empirical_coverage_pct']:.0f}% cobertura):** "
        f"${valuation['p10_price']:,.0f} a ${valuation['p90_price']:,.0f}",
        f"- **Preço por área útil:** {unit_price}",
        f"- **Posicionamento no bairro ({nb_label}):** {valuation['delta_vs_nb_pct']:+.1f}% "
        f"vs. mediana local (${valuation['neighborhood_median']:,.0f})",
        f"- **Percentil no mercado de Ames:** {valuation['market_percentile']:.0f}º percentil",
        "",
        "## 2. Ficha Técnica do Imóvel",
        f"- **Bairro:** {nb_label} (`{prop.neighborhood}`)",
        f"- **Estilo:** {HOUSE_STYLE_LABELS.get(prop.house_style, prop.house_style)}",
        f"- **Qualidade Geral / Conservação:** {prop.overall_qual}/10 | {prop.overall_cond}/10",
        f"- **Cozinha:** {KITCHEN_QUAL_LABELS.get(prop.kitchen_qual, prop.kitchen_qual)}",
        f"- **Área Útil:** {area_liv}",
        f"- **Porão:** {area_bsmt} | **Terreno:** {area_lot}",
        f"- **Construção / Reforma:** {prop.year_built} / {prop.effective_year_remod} "
        f"(idade de referência: {prop.house_age} anos)",
        f"- **Configuração:** {prop.bedrooms} quartos · {prop.full_bath} banheiros · "
        f"{prop.half_bath} lavabos · {prop.garage_cars} vagas · {prop.fireplaces} lareira(s)",
        f"- **Ar-Condicionado Central:** {'Sim' if prop.central_air else 'Não'}",
        "",
        "## 3. Principais Fatores de Valor (SHAP Reconciliado)",
        f"- **Base de Mercado (Ames):** ${shap_result['base_price']:,.0f}",
    ]

    for _, row in shap_result["top_factors"].iterrows():
        sign = "+" if row["impact_dollar"] >= 0 else "-"
        lines.append(
            f"- **{row['label_pt']}:** {sign}${abs(row['impact_dollar']):,.0f} "
            f"({row['impact_pct']:+.1f}%)"
        )

    lines.extend(["", "## 4. Imóveis Comparáveis Reais (Ames Housing)"])
    for _, row in comps_df.iterrows():
        lines.append(
            f"- **{row['Bairro']}** (Ano {row['Ano']}, Qual. {row['Qualidade']}/10, "
            f"{row['Área Útil (m²)']} m²): **${row['Preço Real (USD)']:,.0f}** "
            f"· Similaridade {row['Similaridade (%)']:.0f}%"
        )

    lines.extend(["", "## 5. Simulação de Valorização (What-If)"])
    for _, row in what_if_df.iterrows():
        sign = "+" if row["Impacto (USD)"] >= 0 else "-"
        lines.append(
            f"- **{row['Cenário']}:** {sign}${abs(row['Impacto (USD)']):,.0f} "
            f"({row['Impacto (%)']:+.1f}%)"
        )

    lines.extend(
        [
            "",
            "---",
            "*Nota metodológica: estimativa gerada por XGBoost Regressor com target log1p "
            "e intervalos calibrados via Conformalized Quantile Regression (CQR), treinado no "
            "dataset Ames Housing (vendas de 2006–2010 em Ames, Iowa, EUA). Valores expressos em USD.*",
        ]
    )
    return "\n".join(lines)


def detect_out_of_distribution(
    prop: PropertyInput,
    metadata: dict,
    unit: str = "m²",
) -> dict[str, object]:
    """Check whether property inputs fall outside empirical training bounds (P01–P99)."""
    dist = metadata.get("training_distribution", {})
    if not dist:
        return {"status": "normal", "n_alerts": 0, "alerts": []}

    alerts: list[dict[str, str]] = []

    def _fmt_area(sqft_val: float) -> str:
        if unit == "m²":
            return f"{sqft_to_sqm(sqft_val):,.0f} m²"
        return f"{sqft_val:,.0f} ft²"

    area_checks = [
        ("Gr Liv Area", "Área útil", prop.gr_liv_area_sqft, True, True),
        ("Total Bsmt SF", "Área do porão", prop.total_bsmt_sf_sqft, False, True),
        ("TotalSF", "Área construída total", prop.total_sf_sqft, True, True),
        ("Lot Area", "Área do terreno", prop.lot_area_sqft, True, True),
    ]
    for feat, label_pt, val, check_low, check_high in area_checks:
        stats = dist.get(feat)
        if not stats:
            continue
        if check_high and val > stats["p99"]:
            alerts.append(
                {
                    "feature": feat,
                    "label_pt": label_pt,
                    "severity": "high",
                    "message": (
                        f"{label_pt} ({_fmt_area(val)}) excede o P99 do treino "
                        f"({_fmt_area(stats['p99'])}) — estimativa em zona de extrapolação."
                    ),
                }
            )
        elif check_low and val < stats["p01"]:
            alerts.append(
                {
                    "feature": feat,
                    "label_pt": label_pt,
                    "severity": "medium",
                    "message": (
                        f"{label_pt} ({_fmt_area(val)}) está abaixo do P01 do treino "
                        f"({_fmt_area(stats['p01'])})."
                    ),
                }
            )

    yb_stats = dist.get("Year Built")
    if yb_stats and prop.year_built < yb_stats["p01"]:
        alerts.append(
            {
                "feature": "Year Built",
                "label_pt": "Ano de construção",
                "severity": "medium",
                "message": (
                    f"Ano de construção ({prop.year_built}) anterior ao P01 da base "
                    f"({int(yb_stats['p01'])})."
                ),
            }
        )

    ratio_stats = dist.get("bsmt_to_liv_ratio")
    if ratio_stats and prop.total_bsmt_sf_sqft > 0:
        ratio = prop.total_bsmt_sf_sqft / max(prop.gr_liv_area_sqft, 1.0)
        if ratio > max(1.35, float(ratio_stats["p99"])):
            alerts.append(
                {
                    "feature": "Total Bsmt SF",
                    "label_pt": "Proporção porão/área útil",
                    "severity": "high",
                    "message": (
                        f"Porão ({_fmt_area(prop.total_bsmt_sf_sqft)}) muito superior à área "
                        f"útil ({_fmt_area(prop.gr_liv_area_sqft)}), combinação rara na base Ames."
                    ),
                }
            )

    return {
        "status": "ood" if alerts else "normal",
        "n_alerts": len(alerts),
        "alerts": alerts,
    }


def compare_properties(
    prop_a: PropertyInput,
    val_a: dict[str, object],
    shap_a: dict[str, object],
    prop_b: PropertyInput,
    val_b: dict[str, object],
    shap_b: dict[str, object],
    unit: str = "m²",
    top_n: int = 8,
) -> dict[str, object]:
    """Compare Property A (reference) vs Property B (current) with exact SHAP delta bridge."""
    price_a = float(val_a["predicted_price"])
    price_b = float(val_b["predicted_price"])
    delta_price = price_b - price_a
    delta_pct = (delta_price / price_a * 100.0) if price_a > 0 else 0.0

    unit_a = float(val_a["price_per_sqm_liv"] if unit == "m²" else val_a["price_per_sqft_liv"])
    unit_b = float(val_b["price_per_sqm_liv"] if unit == "m²" else val_b["price_per_sqft_liv"])

    df_a = shap_a["all_factors"][["feature", "label_pt", "impact_dollar"]].rename(
        columns={"impact_dollar": "impact_a"}
    )
    df_b = shap_b["all_factors"][["feature", "label_pt", "impact_dollar"]].rename(
        columns={"impact_dollar": "impact_b"}
    )
    merged = pd.merge(df_a, df_b, on=["feature", "label_pt"], how="outer").fillna(0.0)
    merged["delta_dollar"] = merged["impact_b"] - merged["impact_a"]
    merged["abs_delta"] = merged["delta_dollar"].abs()
    merged = merged.sort_values("abs_delta", ascending=False).reset_index(drop=True)

    area_fmt = (
        (lambda sf: f"{sqft_to_sqm(sf):,.0f} m²")
        if unit == "m²"
        else (lambda sf: f"{sf:,.0f} ft²")
    )
    nb_a = NEIGHBORHOOD_NAMES.get(prop_a.neighborhood, prop_a.neighborhood)
    nb_b = NEIGHBORHOOD_NAMES.get(prop_b.neighborhood, prop_b.neighborhood)

    spec_rows = [
        ("Bairro", nb_a, nb_b),
        ("Qualidade geral", f"{prop_a.overall_qual}/10", f"{prop_b.overall_qual}/10"),
        ("Área útil", area_fmt(prop_a.gr_liv_area_sqft), area_fmt(prop_b.gr_liv_area_sqft)),
        ("Área do porão", area_fmt(prop_a.total_bsmt_sf_sqft), area_fmt(prop_b.total_bsmt_sf_sqft)),
        ("Área do terreno", area_fmt(prop_a.lot_area_sqft), area_fmt(prop_b.lot_area_sqft)),
        ("Ano de construção", str(prop_a.year_built), str(prop_b.year_built)),
        ("Cozinha", prop_a.kitchen_qual, prop_b.kitchen_qual),
        (
            "Quartos / Banheiros",
            f"{prop_a.bedrooms}q · {prop_a.full_bath}b · {prop_a.half_bath}l",
            f"{prop_b.bedrooms}q · {prop_b.full_bath}b · {prop_b.half_bath}l",
        ),
        ("Vagas / Lareiras", f"{prop_a.garage_cars} · {prop_a.fireplaces}", f"{prop_b.garage_cars} · {prop_b.fireplaces}"),
        (
            "Ar central",
            "Sim" if prop_a.central_air else "Não",
            "Sim" if prop_b.central_air else "Não",
        ),
    ]
    spec_diff = pd.DataFrame(
        spec_rows, columns=["Atributo", "Imóvel A (Referência)", "Imóvel B (Atual)"]
    )
    spec_diff["Alterado"] = spec_diff["Imóvel A (Referência)"] != spec_diff["Imóvel B (Atual)"]

    return {
        "price_a": price_a,
        "price_b": price_b,
        "delta_price_usd": delta_price,
        "delta_price_pct": delta_pct,
        "unit_price_a": unit_a,
        "unit_price_b": unit_b,
        "delta_unit_price": unit_b - unit_a,
        "top_delta_drivers": merged.head(top_n),
        "all_delta_drivers": merged,
        "spec_comparison": spec_diff,
    }


def generate_plain_summary(
    prop: PropertyInput,
    valuation: dict[str, object],
    shap_result: dict[str, object],
) -> str:
    """Generate a concise, plain-language PT-BR explanation for non-technical readers."""
    nb_label = NEIGHBORHOOD_NAMES.get(prop.neighborhood, prop.neighborhood)
    delta_nb = float(valuation["delta_vs_nb_pct"])
    p10 = float(valuation["p10_price"])
    p90 = float(valuation["p90_price"])
    cov = float(valuation["empirical_coverage_pct"])

    if delta_nb >= 4.0:
        pos_text = f"<strong>{delta_nb:+.1f}% acima</strong> da mediana de {nb_label}"
    elif delta_nb <= -4.0:
        pos_text = f"<strong>{abs(delta_nb):.1f}% abaixo</strong> da mediana de {nb_label}"
    else:
        pos_text = f"<strong>alinhado</strong> à mediana de {nb_label} ({delta_nb:+.1f}%)"

    top_df = shap_result["top_factors"]
    pos_drivers = top_df[top_df["impact_dollar"] > 0].head(2)
    neg_drivers = top_df[top_df["impact_dollar"] < 0].head(1)

    parts = [f"Este imóvel está avaliado {pos_text}."]
    if not pos_drivers.empty:
        up_list = " e ".join(
            f"<strong>{r['label_pt']}</strong> (+${r['impact_dollar']:,.0f})"
            for _, r in pos_drivers.iterrows()
        )
        parts.append(f"Os principais fatores de valorização foram {up_list}.")
    if not neg_drivers.empty:
        nr = neg_drivers.iloc[0]
        parts.append(
            f"O principal fator que puxou o valor para baixo foi "
            f"<strong>{nr['label_pt']}</strong> (-${abs(nr['impact_dollar']):,.0f})."
        )
    parts.append(
        f"A faixa realista de negociação vai de <strong>${p10:,.0f} a ${p90:,.0f}</strong> "
        f"(intervalo calibrado que acertou {cov:.0f}% das vendas reais no teste)."
    )
    return " ".join(parts)


def property_to_dict(prop: PropertyInput) -> dict[str, object]:
    return asdict(prop)
