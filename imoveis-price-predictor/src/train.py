"""End-to-end training, multi-model CV benchmarking, CQR calibration, and metadata export."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .config import (
    CONFORMAL_ALPHA,
    CV_FOLDS,
    FEATURE_LABELS_PT,
    HOLDOUT_EVAL_PATH,
    METADATA_PATH,
    MODEL_POINT_PATH,
    MODEL_Q10_PATH,
    MODEL_Q90_PATH,
    MODELS_DIR,
    ORDINAL_FEATURE_MAPS,
    RANDOM_STATE,
    TEST_SIZE,
)
from .data import (
    load_raw_data,
    make_xy,
    prepare_dataset,
    split_data,
)
from .transformers import GroupMedianImputer, OrdinalQualityEncoder, QuantileClipper


def build_preprocessor(
    X: pd.DataFrame, scale_numeric: bool = False, clip_numeric: bool = False
) -> Pipeline:
    """Create a leak-free preprocessing pipeline handling ordinal, numeric, and categorical cols."""
    ordinal_cols = [c for c in ORDINAL_FEATURE_MAPS if c in X.columns]
    numeric_cols = [
        c
        for c in X.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns
        if c not in ordinal_cols
    ]
    categorical_cols = [
        c
        for c in X.select_dtypes(include=["object", "category", "string"]).columns
        if c not in ordinal_cols
    ]

    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if clip_numeric:
        num_steps.append(("clip", QuantileClipper(lower_q=0.005, upper_q=0.995)))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps=num_steps)

    ord_steps: list[tuple[str, object]] = [
        ("ord_enc", OrdinalQualityEncoder()),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        ord_steps.append(("scaler", StandardScaler()))
    ordinal_pipe = Pipeline(steps=ord_steps)

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("ord", ordinal_pipe, ordinal_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("lot_imputer", GroupMedianImputer("Neighborhood", "Lot Frontage")),
            ("columns", column_transformer),
        ]
    )


def build_model_pipeline(X: pd.DataFrame, model_key: str) -> Pipeline:
    """Instantiate a full preprocessing + estimator pipeline by model key."""
    if model_key == "dummy_median":
        return Pipeline(
            steps=[
                ("prep", build_preprocessor(X, scale_numeric=False)),
                ("model", DummyRegressor(strategy="median")),
            ]
        )

    if model_key == "ridge":
        return Pipeline(
            steps=[
                ("prep", build_preprocessor(X, scale_numeric=True, clip_numeric=True)),
                ("model", Ridge(alpha=20.0)),
            ]
        )

    if model_key == "hist_gbdt":
        return Pipeline(
            steps=[
                ("prep", build_preprocessor(X, scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=500,
                        learning_rate=0.04,
                        max_depth=5,
                        min_samples_leaf=15,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    if model_key == "xgb_point":
        return Pipeline(
            steps=[
                ("prep", build_preprocessor(X, scale_numeric=False, clip_numeric=False)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=2000,
                        learning_rate=0.02,
                        max_depth=3,
                        min_child_weight=2,
                        subsample=0.75,
                        colsample_bytree=0.45,
                        reg_alpha=0.05,
                        reg_lambda=1.2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        objective="reg:squarederror",
                    ),
                ),
            ]
        )

    if model_key in ("xgb_q10", "xgb_q90"):
        alpha = 0.10 if model_key == "xgb_q10" else 0.90
        return Pipeline(
            steps=[
                ("prep", build_preprocessor(X, scale_numeric=False)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=700,
                        learning_rate=0.035,
                        max_depth=4,
                        min_child_weight=5,
                        subsample=0.8,
                        colsample_bytree=0.75,
                        reg_alpha=0.15,
                        reg_lambda=2.0,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        objective="reg:quantileerror",
                        quantile_alpha=alpha,
                    ),
                ),
            ]
        )

    raise ValueError(f"Modelo desconhecido: {model_key}")


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute comprehensive regression metrics on original dollar scale."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.clip(np.asarray(y_pred, dtype=float), a_min=1.0, a_max=None)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0)
    rmsle = float(
        np.sqrt(mean_squared_error(np.log1p(y_true_arr), np.log1p(y_pred_arr)))
    )
    median_ae = float(np.median(np.abs(y_true_arr - y_pred_arr)))

    return {
        "MAE": round(mae, 2),
        "MedianAE": round(median_ae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "RMSLE": round(rmsle, 4),
        "R2": round(r2, 4),
    }


def _cross_validate_log_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_key: str,
    n_splits: int = CV_FOLDS,
) -> dict[str, float]:
    """Run stratified K-Fold CV with outlier filtering strictly inside each training fold."""
    y_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics: list[dict[str, float]] = []
    for train_idx, val_idx in skf.split(X_train, y_bins):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        pipe = build_model_pipeline(X_tr, model_key)
        pipe.fit(X_tr, np.log1p(y_tr))
        preds = np.expm1(pipe.predict(X_val))
        fold_metrics.append(evaluate_predictions(y_val.to_numpy(), preds))

    summary: dict[str, float] = {}
    for metric in ["MAE", "MedianAE", "RMSE", "MAPE", "RMSLE", "R2"]:
        vals = [m[metric] for m in fold_metrics]
        summary[f"CV_{metric}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"CV_{metric}_std"] = round(float(np.std(vals)), 4)
    return summary


def calibrate_conformal_quantiles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha: float = CONFORMAL_ALPHA,
    n_splits: int = CV_FOLDS,
) -> tuple[float, Pipeline, Pipeline]:
    """Fit P10/P90 quantile models and compute out-of-fold CQR calibration margin in log-space."""
    y_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    oof_q10 = np.zeros(len(X_train), dtype=float)
    oof_q90 = np.zeros(len(X_train), dtype=float)
    y_log_all = np.log1p(y_train.to_numpy(dtype=float))

    for train_idx, val_idx in skf.split(X_train, y_bins):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr_log = np.log1p(y_tr)

        q10_pipe = build_model_pipeline(X_tr, "xgb_q10")
        q90_pipe = build_model_pipeline(X_tr, "xgb_q90")
        q10_pipe.fit(X_tr, y_tr_log)
        q90_pipe.fit(X_tr, y_tr_log)

        oof_q10[val_idx] = q10_pipe.predict(X_val)
        oof_q90[val_idx] = q90_pipe.predict(X_val)

    # Romano et al. (2019) Conformalized Quantile Regression nonconformity score
    scores = np.maximum(oof_q10 - y_log_all, y_log_all - oof_q90)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    conformal_margin = float(np.quantile(scores, q_level, method="higher"))

    # Refit final quantile models on full training set
    y_train_log = np.log1p(y_train)

    final_q10 = build_model_pipeline(X_train, "xgb_q10")
    final_q90 = build_model_pipeline(X_train, "xgb_q90")
    final_q10.fit(X_train, y_train_log)
    final_q90.fit(X_train, y_train_log)

    return conformal_margin, final_q10, final_q90


def _extract_source_feature_name(transformed_name: str, known_columns: set[str]) -> str:
    """Map ColumnTransformer output feature names (including one-hot) back to original feature."""
    clean = transformed_name
    for prefix in ("num__", "ord__", "cat__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break

    if clean in known_columns:
        return clean

    # Match longest original column name prefix followed by '_' (for OneHotEncoder outputs)
    best_match = clean
    best_len = -1
    for col in known_columns:
        if clean.startswith(f"{col}_") and len(col) > best_len:
            best_match = col
            best_len = len(col)
    return best_match


def compute_global_shap_importance(
    point_pipe: Pipeline,
    X_eval: pd.DataFrame,
    top_n: int = 18,
) -> list[dict[str, object]]:
    """Compute mean |SHAP| in log-price space aggregated by original feature name."""
    prep = point_pipe.named_steps["prep"]
    xgb_model = point_pipe.named_steps["model"]
    X_trans = prep.transform(X_eval)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    feature_names = prep.named_steps["columns"].get_feature_names_out()
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_trans)

    known_cols = set(X_eval.columns)
    grouped_shap: dict[str, np.ndarray] = {}
    for idx, fname in enumerate(feature_names):
        orig = _extract_source_feature_name(str(fname), known_cols)
        if orig not in grouped_shap:
            grouped_shap[orig] = np.zeros(len(X_eval), dtype=float)
        grouped_shap[orig] += shap_values[:, idx]

    rows = []
    for feat, vals in grouped_shap.items():
        mean_abs_log = float(np.mean(np.abs(vals)))
        # Approximate percentage effect per typical move: (exp(mean|phi|) - 1) * 100
        approx_pct = float((np.exp(mean_abs_log) - 1.0) * 100.0)
        rows.append(
            {
                "feature": feat,
                "label_pt": FEATURE_LABELS_PT.get(feat, feat),
                "mean_abs_shap_log": round(mean_abs_log, 5),
                "mean_impact_pct": round(approx_pct, 2),
            }
        )

    rows.sort(key=lambda r: r["mean_abs_shap_log"], reverse=True)
    return rows[:top_n]


def compute_slice_evaluation(
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
) -> dict[str, list[dict[str, object]]]:
    """Evaluate holdout performance and conformal coverage across domain segments."""
    eval_df = pd.DataFrame(
        {
            "actual": y_true,
            "pred": y_pred,
            "covered": (y_true >= p10) & (y_true <= p90),
            "year_built": X_test["Year Built"].to_numpy(dtype=float),
            "overall_qual": X_test["Overall Qual"].to_numpy(dtype=float),
        }
    )

    def _summarize(df_slice: pd.DataFrame, label: str) -> dict[str, object]:
        metrics = evaluate_predictions(df_slice["actual"].to_numpy(), df_slice["pred"].to_numpy())
        return {
            "segment": label,
            "count": int(len(df_slice)),
            "MAE": metrics["MAE"],
            "MedianAE": metrics["MedianAE"],
            "RMSE": metrics["RMSE"],
            "MAPE": metrics["MAPE"],
            "coverage_pct": round(float(df_slice["covered"].mean() * 100.0), 1),
        }

    price_slices = [
        ("Econômico (< $130k)", eval_df[eval_df["actual"] < 130_000]),
        (
            "Intermediário ($130k–$220k)",
            eval_df[(eval_df["actual"] >= 130_000) & (eval_df["actual"] <= 220_000)],
        ),
        ("Alto padrão (> $220k)", eval_df[eval_df["actual"] > 220_000]),
    ]

    era_slices = [
        ("Histórico (< 1960)", eval_df[eval_df["year_built"] < 1960]),
        (
            "Clássico (1960–1994)",
            eval_df[(eval_df["year_built"] >= 1960) & (eval_df["year_built"] <= 1994)],
        ),
        ("Moderno (≥ 1995)", eval_df[eval_df["year_built"] >= 1995]),
    ]

    qual_slices = [
        ("Básico (1–4)", eval_df[eval_df["overall_qual"] <= 4]),
        ("Padrão (5–6)", eval_df[(eval_df["overall_qual"] >= 5) & (eval_df["overall_qual"] <= 6)]),
        ("Superior (7–8)", eval_df[(eval_df["overall_qual"] >= 7) & (eval_df["overall_qual"] <= 8)]),
        ("Luxo (9–10)", eval_df[eval_df["overall_qual"] >= 9]),
    ]

    return {
        "by_price_tier": [_summarize(sub, lbl) for lbl, sub in price_slices if not sub.empty],
        "by_era": [_summarize(sub, lbl) for lbl, sub in era_slices if not sub.empty],
        "by_quality_band": [_summarize(sub, lbl) for lbl, sub in qual_slices if not sub.empty],
    }


def compute_training_distribution(X_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Record training feature quantiles strictly from X_train for runtime OOD detection."""
    tracked = [
        "Gr Liv Area",
        "Total Bsmt SF",
        "TotalSF",
        "Lot Area",
        "Year Built",
        "Overall Qual",
        "Overall Cond",
        "Garage Cars",
        "Bedroom AbvGr",
        "Full Bath",
    ]
    dist: dict[str, dict[str, float]] = {}
    for col in tracked:
        if col not in X_train.columns:
            continue
        s = pd.to_numeric(X_train[col], errors="coerce").dropna()
        dist[col] = {
            "min": round(float(s.min()), 2),
            "p01": round(float(s.quantile(0.01)), 2),
            "p05": round(float(s.quantile(0.05)), 2),
            "p50": round(float(s.quantile(0.50)), 2),
            "p95": round(float(s.quantile(0.95)), 2),
            "p99": round(float(s.quantile(0.99)), 2),
            "max": round(float(s.max()), 2),
        }

    bsmt_ratio = (
        X_train["Total Bsmt SF"].fillna(0.0) / X_train["Gr Liv Area"].clip(lower=1.0)
    )
    dist["bsmt_to_liv_ratio"] = {
        "p50": round(float(bsmt_ratio.quantile(0.50)), 3),
        "p99": round(float(bsmt_ratio.quantile(0.99)), 3),
    }
    return dist


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_row_count = len(load_raw_data())
    df = prepare_dataset(apply_domain_filter=True)
    n_domain_filtered = raw_row_count - len(df)
    X, y = make_xy(df)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidates = [
        ("dummy_median", "Baseline (Mediana)"),
        ("ridge", "Ridge Regression (Log)"),
        ("hist_gbdt", "HistGradientBoosting (Log)"),
        ("xgb_point", "XGBoost Otimizado (Log)"),
    ]

    benchmarks: list[dict[str, object]] = []
    final_point_pipe: Pipeline | None = None
    final_holdout_preds: np.ndarray | None = None

    print("=== Executando benchmark multi-modelo (5-Fold CV + Holdout 20%) ===")
    for key, display_name in candidates:
        cv_stats = _cross_validate_log_model(X_train, y_train, key, n_splits=CV_FOLDS)
        pipe = build_model_pipeline(X_train, key)
        pipe.fit(X_train, np.log1p(y_train))
        holdout_preds = np.expm1(pipe.predict(X_test))
        holdout_stats = evaluate_predictions(y_test.to_numpy(), holdout_preds)

        record = {
            "key": key,
            "name": display_name,
            "cv": cv_stats,
            "holdout": holdout_stats,
            "is_production": key == "xgb_point",
        }
        benchmarks.append(record)
        print(
            f"  {display_name:28s} | "
            f"CV MAE: ${cv_stats['CV_MAE_mean']:,.0f} (±${cv_stats['CV_MAE_std']:,.0f}) | "
            f"Holdout MAE: ${holdout_stats['MAE']:,.0f} | "
            f"RMSE: ${holdout_stats['RMSE']:,.0f} | "
            f"MAPE: {holdout_stats['MAPE']:.2f}% | "
            f"R²: {holdout_stats['R2']:.4f}"
        )

        if key == "xgb_point":
            final_point_pipe = pipe
            final_holdout_preds = holdout_preds

    assert final_point_pipe is not None and final_holdout_preds is not None

    print("\n=== Calibrando intervalos P10 / P90 (Conformalized Quantile Regression) ===")
    conformal_margin, q10_pipe, q90_pipe = calibrate_conformal_quantiles(
        X_train, y_train, alpha=CONFORMAL_ALPHA, n_splits=CV_FOLDS
    )

    test_q10_log = q10_pipe.predict(X_test) - conformal_margin
    test_q90_log = q90_pipe.predict(X_test) + conformal_margin
    test_p10 = np.expm1(test_q10_log)
    test_p90 = np.expm1(test_q90_log)

    # Guarantee coherent bounds around point estimate for reporting
    test_p10 = np.minimum(test_p10, final_holdout_preds)
    test_p90 = np.maximum(test_p90, final_holdout_preds)

    y_test_np = y_test.to_numpy(dtype=float)
    covered = (y_test_np >= test_p10) & (y_test_np <= test_p90)
    empirical_coverage = float(np.mean(covered) * 100.0)
    avg_interval_width = float(np.mean(test_p90 - test_p10))
    median_relative_half_width = float(
        np.median(((test_p90 - test_p10) / 2.0) / final_holdout_preds) * 100.0
    )

    print(
        f"  CQR Margin (log): {conformal_margin:.5f} | "
        f"Cobertura Empírica Holdout: {empirical_coverage:.1f}% (alvo: {(1-CONFORMAL_ALPHA)*100:.0f}%) | "
        f"Meia-largura mediana: ±{median_relative_half_width:.1f}%"
    )

    print("\n=== Calculando importância global SHAP (agrupada por feature original) ===")
    global_shap = compute_global_shap_importance(final_point_pipe, X_test, top_n=18)
    for item in global_shap[:8]:
        print(
            f"  {item['label_pt']:34s} | mean |SHAP|: {item['mean_abs_shap_log']:.4f} "
            f"(~{item['mean_impact_pct']:.1f}%)"
        )

    print("\n=== Calculando análise de erro por segmento (Slice Evaluation) ===")
    slice_eval = compute_slice_evaluation(
        X_test, y_test_np, final_holdout_preds, test_p10, test_p90
    )
    for item in slice_eval["by_price_tier"]:
        print(
            f"  {item['segment']:28s} (n={item['count']:3d}) | "
            f"MAE: ${item['MAE']:,.0f} | MAPE: {item['MAPE']:.2f}% | "
            f"Cobertura: {item['coverage_pct']:.1f}%"
        )

    training_distribution = compute_training_distribution(X_train)

    # Save trained artifacts
    joblib.dump(final_point_pipe, MODEL_POINT_PATH)
    joblib.dump(q10_pipe, MODEL_Q10_PATH)
    joblib.dump(q90_pipe, MODEL_Q90_PATH)

    prod_record = next(b for b in benchmarks if b["is_production"])
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Ames Housing Dataset (De Cock, 2011)",
            "raw_rows": int(raw_row_count),
            "total_rows": int(len(df)),
            "domain_scope_excluded": int(n_domain_filtered),
            "train_rows_used": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "raw_feature_count": int(df.shape[1] - len(["Order", "PID", "SalePrice"])),
            "engineered_feature_count": int(X.shape[1]),
            "neighborhood_count": int(df["Neighborhood"].nunique()),
            "sale_year_min": int(df["Yr Sold"].min()),
            "sale_year_max": int(df["Yr Sold"].max()),
            "price_min": float(df["SalePrice"].min()),
            "price_median": float(df["SalePrice"].median()),
            "price_max": float(df["SalePrice"].max()),
        },
        "production_model": {
            "name": "XGBoost Regressor + Conformalized Quantile Regression",
            "target_transform": "log1p / expm1",
            "cv_folds": CV_FOLDS,
            "holdout_ratio": TEST_SIZE,
            "metrics_holdout": prod_record["holdout"],
            "metrics_cv": prod_record["cv"],
        },
        "conformal_intervals": {
            "target_coverage_pct": round((1.0 - CONFORMAL_ALPHA) * 100.0, 1),
            "empirical_coverage_holdout_pct": round(empirical_coverage, 2),
            "conformal_margin_log": round(conformal_margin, 6),
            "avg_interval_width_usd": round(avg_interval_width, 2),
            "median_relative_half_width_pct": round(median_relative_half_width, 2),
        },
        "benchmarks": benchmarks,
        "slice_evaluation": slice_eval,
        "training_distribution": training_distribution,
        "global_shap": global_shap,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Save compact holdout predictions for interactive diagnostics in the Streamlit app
    holdout_records = []
    for idx in range(len(X_test)):
        actual = float(y_test_np[idx])
        pred = float(final_holdout_preds[idx])
        p10 = float(test_p10[idx])
        p90 = float(test_p90[idx])
        holdout_records.append(
            {
                "actual": round(actual, 2),
                "predicted": round(pred, 2),
                "p10": round(p10, 2),
                "p90": round(p90, 2),
                "residual": round(actual - pred, 2),
                "abs_pct_error": round(abs(actual - pred) / actual * 100.0, 2),
                "covered": bool(p10 <= actual <= p90),
                "neighborhood": str(X_test.iloc[idx]["Neighborhood"]),
                "overall_qual": int(X_test.iloc[idx]["Overall Qual"]),
                "gr_liv_area": float(X_test.iloc[idx]["Gr Liv Area"]),
                "year_built": int(X_test.iloc[idx]["Year Built"]),
            }
        )

    with open(HOLDOUT_EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(holdout_records, f, ensure_ascii=False)

    print(f"\nArtefatos salvos em {MODELS_DIR}")


if __name__ == "__main__":
    main()
