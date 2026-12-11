<div align="center">

# Ames Valuation Studio

### Automated home valuation with XGBoost, conformal calibration (P10–P90) and SHAP explanations

[![CI — Lint & Tests](https://github.com/marcoagalvao/House-Price-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/marcoagalvao/House-Price-Predictor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-0B5D6B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit Online](https://img.shields.io/badge/Streamlit-Open%20Live%20App-0B5D6B?style=flat-square&logo=streamlit&logoColor=white)](https://house-price-predictor-marcoagalvao.streamlit.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-157A5C?style=flat-square&logo=fastapi&logoColor=white)](#3-rest-api-fastapi)
[![Tests](https://img.shields.io/badge/Pytest-24%20Passed-157A5C?style=flat-square&logo=pytest&logoColor=white)](tests/)

**[Open the live app on Streamlit Cloud →](https://house-price-predictor-marcoagalvao.streamlit.app/)** &nbsp;·&nbsp; **[Explore the EDA and error audit (notebook) →](imoveis-price-predictor/notebooks/01_eda.ipynb)**

<br>

![Interactive demo of Ames Valuation Studio](docs/assets/demo.gif)

</div>

> The app interface is in Brazilian Portuguese; the code, model and this documentation are language-neutral.

---

## 30-second summary (for recruiters and reviewers)

| Area | What this project shows in practice |
| --- | --- |
| **Business problem** | Estimate a fair residential sale price (*Automated Valuation Model, AVM*) while being transparent about **why** the home is worth that amount and what the **realistic negotiation range** is. |
| **Modeling & uncertainty** | An **XGBoost regressor** on a `log1p` scale that beats the baselines in 5-fold CV (`MAE $12,328`) and on the holdout (`MAE $12,252`, `MAPE 7.57%`, `R² 0.9355`), combined with **Conformalized Quantile Regression (P10–P90)** reaching **79.7% empirical coverage** on the holdout (target: 80%). |
| **Explainability & reliability** | A **SHAP waterfall** grouped by original variable and reconciled exactly in dollars, **slice evaluation** by price band, era and quality, and an **out-of-distribution (OOD) detector** based on the training `P01–P99` quantiles. |
| **Product & engineering (MLOps)** | A **Streamlit** web app (quick guide, plain-language reading, `m² ↔ ft²` toggle, real comparable homes, *what-if* simulator, **A vs. B** comparison and report export), a **FastAPI REST API**, **24 automated tests (`pytest`)**, **Ruff**, **GitHub Actions CI** and a **Dockerfile**. |

---

## End-to-end architecture

```mermaid
flowchart LR
    A["Ames Housing CSV<br/>(2,930 sales)"] --> B["Scope filter<br/>(features only, zero leakage)"]
    B --> C["Structural cleaning<br/>+ 12 domain features"]
    C --> D["Leak-free pipeline<br/>GroupMedianImputer<br/>OrdinalQualityEncoder + OHE"]
    D --> E["XGBoost point estimate<br/>(log1p → expm1)"]
    D --> F["Quantile XGBoost<br/>P10 / P90 + out-of-fold CQR"]
    E --> G["SHAP TreeExplainer<br/>(grouped and reconciled in $)"]
    E & F & G --> H["Consistent inference engine<br/>src/inference.py + metadata JSON"]
    H --> I["Streamlit Valuation Studio<br/>(Valuation · Market · Model Card)"]
    H --> J["FastAPI REST service<br/>(/predict · /what-if · /docs)"]
```

---

## Visual tour

### 1. Real-time valuation, quick reading and SHAP bridge (waterfall)
One-click presets, automatic `m² ↔ ft²` switching, a plain-language explanation for non-technical users and a waterfall chart reconciled exactly in dollars, from the market baseline to the final estimate.

![Main valuation screen](docs/assets/01_avaliador_shap.png)

![Calibrated P10–P90 range and SHAP waterfall](docs/assets/01b_shap_waterfall.png)

### 2. Side-by-side comparison (home A vs. home B)
Pin any home as a reference and see exactly which attributes explain the price difference between two homes.

![A vs. B comparison](docs/assets/02_comparador_ab.png)

### 3. Market explorer (28 neighborhoods + where the simulated home sits)
Compare the median price or value per `m²`/`ft²` across Ames's 28 neighborhoods and see where the simulated home sits among 2,927 historical sales.

![Market explorer](docs/assets/03_explorador_mercado.png)

### 4. Engineering, multi-model benchmark and slice evaluation
A transparent model card generated entirely from the training artifacts (`model_metadata.json` and `holdout_eval.json`), with no metric hardcoded in the interface.

![Model card and benchmark](docs/assets/04_engenharia_modelo.png)

![Slice evaluation and holdout diagnostics](docs/assets/05_slice_diagnosticos.png)

---

## Results and performance audit

Every model was trained on `log1p(SalePrice)` and evaluated on the **original dollar scale** using the same 80/20 split stratified by price decile (`2,341` train / `586` untouched holdout):

| Model | CV MAE (5-fold) | CV R² | Holdout MAE | Holdout RMSE | Holdout MAPE | Holdout R² |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (median) | \$56,347 ± \$630 | -0.0676 | \$55,087 | \$79,900 | 32.49% | -0.0689 |
| HistGradientBoosting (log) | \$13,386 ± \$432 | 0.9313 | \$13,646 | \$21,794 | 8.39% | 0.9205 |
| Ridge regression (log) | \$13,030 ± \$673 | 0.9425 | \$12,534 | **\$18,626** | 7.98% | **0.9419** |
| **Tuned XGBoost (log) ★** | **\$12,328 ± \$665** | 0.9421 | **\$12,252** | \$19,629 | **7.57%** | 0.9355 |

- **Median absolute error (holdout):** `$7,953` &nbsp;|&nbsp; **RMSLE:** `0.1187`
- **Conformal calibration (CQR P10–P90):** **79.69%** empirical coverage on the holdout (target `80.0%`), with a median half-width of **±11.1%**.

### Error by segment (*slice evaluation*, holdout)

| Price band | Homes (N) | MAE | Median \|error\| | MAPE | P10–P90 coverage |
| --- | :---: | :---: | :---: | :---: | :---: |
| Entry level (< \$130k) | 147 | \$9,926 | \$7,223 | 11.93% | 71.4% |
| Mid-market (\$130k–\$220k) | 303 | \$9,524 | \$7,012 | **5.76%** | **84.5%** |
| High end (> \$220k) | 136 | \$20,844 | \$14,272 | **6.90%** | 77.9% |

> **Critical reading:** the model has a very low relative error in the **mid-market** (`5.76%`) and **high-end** (`6.90%`) bands. In the **entry-level band (`< $130k`)**, older homes and atypical sales raise the relative spread (`11.93%`). That is exactly why the app shows calibrated P10–P90 ranges and OOD warnings instead of promising false point precision.

---

## Key technical decisions (leakage prevention and consistency)

- **Leak-free scope filter:** removes only 3 partial non-residential sales (`Gr Liv Area > 4000` and `Sale Condition == 'Partial'`, documented by Dean De Cock, 2011) using input features only, never `SalePrice`.
- **Structural vs. real missing values:** all 15 categorical and 9 numeric attributes whose absence is structural are treated as `"NoFeature"` / `0`, while `Lot Frontage` is imputed with the neighborhood median through a `GroupMedianImputer` fitted only on each training fold.
- **Ordinal hierarchy preserved:** `OrdinalQualityEncoder` encodes 17 quality and finish scales (`Ex > Gd > TA > Fa > Po > NoFeature`) keeping their natural order.
- **Physically consistent inference (`src/inference.py`):** secondary attributes not shown in the form are initialized with the median or mode of peer homes (same neighborhood and quality band) and kept consistent across floors (`1st Flr SF + 2nd Flr SF == Gr Liv Area`), basement, garage, fireplaces and dates before the derived features are computed.
- **Exact, readable SHAP:** one-hot columns are merged back into the original variable and converted to dollars additively (`Base + Σ impacts == Estimated price`), with no `num__` or `cat__` jargon.

---

## Repository structure

```text
House-Price-Predictor/
├── .github/workflows/ci.yml            # Automated CI on GitHub Actions (Ruff + Pytest)
├── .streamlit/config.toml              # Custom visual theme
├── docs/assets/                        # Demo GIF and high-resolution screenshots
├── Dockerfile                          # Optional container, ready for cloud deployment
├── pyproject.toml                      # Pytest and Ruff configuration
├── requirements.txt                    # Production dependencies (app + API)
├── requirements-dev.txt                # Test and lint dependencies
├── tests/
│   ├── test_data.py                    # Cleaning, scope filter, features and transformers
│   ├── test_inference.py               # Inference regression, CQR, SHAP, OOD, A/B and what-if
│   ├── test_app.py                     # Presets, HTML components and 10 Plotly charts
│   └── test_api.py                     # Integration tests for the FastAPI endpoints
└── imoveis-price-predictor/
    ├── api/main.py                     # FastAPI REST API (/predict, /what-if, /model-info)
    ├── app/
    │   ├── streamlit_app.py            # Streamlit app (Valuation, Market, Engineering)
    │   ├── styles.py                   # Design system (CSS + HTML cards)
    │   └── charts.py                   # Interactive Plotly chart library
    ├── data/raw/train.csv              # Ames Housing dataset (2,930 records)
    ├── models/
    │   ├── xgb_final.pkl               # Main XGBoost pipeline
    │   ├── xgb_q10.pkl / xgb_q90.pkl   # P10 and P90 quantile pipelines
    │   ├── model_metadata.json         # CV/holdout metrics, CQR, slices, OOD and global SHAP
    │   └── holdout_eval.json           # Holdout predictions for diagnostics
    ├── notebooks/01_eda.ipynb          # Narrative EDA and error audit (executed)
    └── src/
        ├── config.py                   # Paths, constants, presets and PT-BR translations
        ├── data.py                     # Loading, structural cleaning and feature engineering
        ├── transformers.py             # GroupMedianImputer, OrdinalQualityEncoder, QuantileClipper
        ├── train.py                    # 5-fold CV benchmark, XGBoost training, CQR and export
        └── inference.py                # Inference engine, SHAP, OOD, comps, A/B and what-if
```

---

## Running locally

### 1. Virtual environment and dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. Run the Streamlit app

```bash
streamlit run imoveis-price-predictor/app/streamlit_app.py
```

### 3. REST API (FastAPI)

Start the service and explore the interactive **Swagger** docs at `http://127.0.0.1:8000/docs`:

```bash
uvicorn api.main:app --app-dir imoveis-price-predictor --reload
```

Example `POST /predict` call:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "unit": "m²",
    "neighborhood": "CollgCr",
    "overall_qual": 7,
    "gr_liv_area": 160,
    "total_bsmt_area": 90,
    "lot_area": 900,
    "year_built": 2003,
    "garage_cars": 2
  }'
```

### 4. Tests, lint, retraining and Docker (optional)

```bash
# Lint + 24 automated tests
ruff check imoveis-price-predictor/src imoveis-price-predictor/app imoveis-price-predictor/api tests
pytest

# Retrain every model and regenerate artifacts and metadata
cd imoveis-price-predictor && python -m src.train

# Optional: run in a Docker container
docker build -t ames-valuation-studio .
docker run -p 8501:8501 ames-valuation-studio
```

---

## Known limitations

- The data covers historical residential sales in **Ames, Iowa (USA)** between **2006 and 2010**, in **US dollars (USD)**.
- The model should not be used for commercial valuation in other markets or under different macroeconomic conditions without retraining on current local data.

---

## Author

Built by **Marco Galvão**: an end-to-end portfolio project in data science, machine learning and data product engineering. [Portfolio](https://www.marcogalvao.com.br/en) · [LinkedIn](https://www.linkedin.com/in/marcoagalvao/)
