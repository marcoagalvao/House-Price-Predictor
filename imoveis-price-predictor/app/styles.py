"""Design system tokens, editorial CSS, and semantic HTML components for the Valuation Studio."""

from __future__ import annotations

PALETTE = {
    "bg_canvas": "#F4F6F8",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#EBF0F4",
    "border": "#DCE3EA",
    "border_strong": "#C3CED9",
    "ink_primary": "#0F172A",
    "ink_secondary": "#475569",
    "ink_muted": "#64748B",
    "accent": "#0B5D6B",
    "accent_soft": "#E6F3F5",
    "accent_dark": "#08444F",
    "positive": "#157A5C",
    "positive_soft": "#E7F5F0",
    "negative": "#B83A2D",
    "negative_soft": "#FBECEB",
    "neutral_bar": "#94A3B8",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg-canvas: #F4F6F8;
    --bg-surface: #FFFFFF;
    --bg-subtle: #EBF0F4;
    --border-hairline: #DCE3EA;
    --border-strong: #C3CED9;
    --ink-primary: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --accent: #0B5D6B;
    --accent-soft: #E6F3F5;
    --accent-dark: #08444F;
    --pos: #157A5C;
    --pos-soft: #E7F5F0;
    --neg: #B83A2D;
    --neg-soft: #FBECEB;
}

/* Base layout & typography */
html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

.block-container {
    max-width: 1360px;
    padding-top: 2.25rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Hide default Streamlit chrome clutter while keeping clean layout */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] {
    background-color: transparent;
    height: 1.5rem;
}

h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
}

/* Top studio header */
.studio-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1.5rem;
    padding-bottom: 1.25rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-hairline);
}

.studio-brand {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}

.studio-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--accent);
}

.studio-dot {
    width: 8px;
    height: 8px;
    border-radius: 2px;
    background: var(--accent);
    display: inline-block;
}

.studio-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.03em;
    color: var(--ink-primary);
    margin: 0;
}

.studio-subtitle {
    font-size: 0.96rem;
    color: var(--ink-secondary);
    margin: 0;
    max-width: 66ch;
    line-height: 1.45;
}

.studio-badges {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    justify-content: flex-end;
}

.meta-pill {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.35rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ink-secondary);
    white-space: nowrap;
}

.meta-pill strong {
    font-family: 'JetBrains Mono', monospace;
    color: var(--ink-primary);
    font-weight: 600;
}

/* Valuation Hero Panel */
.valuation-hero {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-top: 3px solid var(--accent);
    border-radius: 10px;
    padding: 1.5rem 1.75rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.15rem;
}

.valuation-top-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    flex-wrap: wrap;
}

.valuation-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ink-secondary);
    margin-bottom: 0.25rem;
}

.valuation-price {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.75rem;
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1.05;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
}

.valuation-range-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: var(--accent-soft);
    color: var(--accent-dark);
    border-radius: 6px;
    padding: 0.42rem 0.8rem;
    font-size: 0.84rem;
    font-weight: 600;
    margin-top: 0.75rem;
}

.valuation-range-pill .mono {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
}

.delta-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.65rem;
    border-radius: 6px;
    font-size: 0.82rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

.delta-pos {
    background: var(--pos-soft);
    color: var(--pos);
}

.delta-neg {
    background: var(--neg-soft);
    color: var(--neg);
}

.delta-neu {
    background: var(--bg-subtle);
    color: var(--ink-secondary);
}

/* Strip of 4 crisp inline KPIs inside the valuation card */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-top: 1.25rem;
    padding-top: 1.15rem;
    border-top: 1px solid var(--border-hairline);
}

@media (max-width: 900px) {
    .kpi-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .studio-header {
        flex-direction: column;
        align-items: flex-start;
    }
}

.kpi-cell {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.kpi-cell-label {
    font-size: 0.78rem;
    color: var(--ink-muted);
    font-weight: 500;
}

.kpi-cell-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
}

.kpi-cell-sub {
    font-size: 0.76rem;
    color: var(--ink-secondary);
}

/* Surface panel container */
.surface-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}

.section-heading {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 0 0 0.25rem 0;
}

.section-caption {
    font-size: 0.86rem;
    color: var(--ink-secondary);
    margin: 0 0 0.85rem 0;
    line-height: 1.45;
}

/* Input rail panel styling */
.rail-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 0 0 0.15rem 0;
}

.rail-sub {
    font-size: 0.82rem;
    color: var(--ink-muted);
    margin: 0 0 0.9rem 0;
}

/* Model card metric grid */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
}

@media (max-width: 1024px) {
    .metric-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.metric-box {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 1rem 1.1rem;
}

.metric-box-accent {
    border-left: 3px solid var(--accent);
}

.metric-box-label {
    font-size: 0.78rem;
    color: var(--ink-muted);
    font-weight: 500;
    margin-bottom: 0.3rem;
}

.metric-box-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
}

.metric-box-note {
    font-size: 0.76rem;
    color: var(--ink-secondary);
    margin-top: 0.25rem;
}

/* Tabs refinement */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--border-hairline);
    background-color: transparent;
}

.stTabs [data-baseweb="tab"] {
    padding: 0.65rem 1.1rem;
    font-weight: 600;
    font-size: 0.92rem;
    color: var(--ink-secondary);
    border-radius: 6px 6px 0 0;
    transition: color 0.18s ease, background-color 0.18s ease;
}

.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    background-color: rgba(11, 93, 107, 0.06);
}

/* Buttons refinement */
.stButton > button {
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background-color: var(--bg-surface);
    color: var(--ink-primary);
    font-weight: 500;
    font-size: 0.85rem;
    transition: all 0.16s ease;
}

.stButton > button:hover {
    border-color: var(--accent);
    color: var(--accent);
    background-color: var(--accent-soft);
}

.stButton > button:active {
    transform: translateY(1px);
}

.stDownloadButton > button {
    border-radius: 7px;
    background-color: var(--accent);
    color: #FFFFFF;
    border: 1px solid var(--accent);
    font-weight: 600;
    transition: all 0.16s ease;
}

.stDownloadButton > button:hover {
    background-color: var(--accent-dark);
    border-color: var(--accent-dark);
    color: #FFFFFF;
}

/* Styled callout note */
.method-note {
    background: var(--bg-subtle);
    border-left: 3px solid var(--accent);
    border-radius: 0 7px 7px 0;
    padding: 0.85rem 1.05rem;
    font-size: 0.85rem;
    color: var(--ink-secondary);
    line-height: 1.5;
    margin-top: 0.75rem;
}

.method-note strong {
    color: var(--ink-primary);
}

/* Out-of-distribution alert callout */
.ood-banner {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 3px solid #B45309;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    color: #78350F;
    font-size: 0.86rem;
    line-height: 1.45;
}

.ood-banner-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.92rem;
    color: #92400E;
    margin-bottom: 0.3rem;
}

.ood-banner ul {
    margin: 0.25rem 0 0 1.15rem;
    padding: 0;
}

/* A/B side-by-side comparison header */
.ab-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1rem;
}

@media (max-width: 900px) {
    .ab-grid {
        grid-template-columns: 1fr;
    }
}

.ab-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.95rem 1.1rem;
}

.ab-card-highlight {
    border-top: 3px solid var(--accent);
}

.ab-card-tag {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ink-muted);
    margin-bottom: 0.25rem;
}

.ab-card-price {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
}

.ab-card-sub {
    font-size: 0.78rem;
    color: var(--ink-secondary);
    margin-top: 0.2rem;
}
</style>
"""


def render_studio_header(metadata: dict) -> str:
    """Render the clean architectural studio masthead with real holdout metrics."""
    holdout = metadata["production_model"]["metrics_holdout"]
    cqr = metadata["conformal_intervals"]
    ds = metadata["dataset"]

    return f"""
    <div class="studio-header">
        <div class="studio-brand">
            <div class="studio-kicker">
                <span class="studio-dot"></span>
                <span>Avaliação Imobiliária Automatizada · Ames Housing</span>
            </div>
            <h1 class="studio-title">Ames Valuation Studio</h1>
            <p class="studio-subtitle">
                Precificação residencial com XGBoost em escala logarítmica, intervalos calibrados
                via Conformalized Quantile Regression (P10–P90), explicabilidade SHAP reconciliada
                e busca de imóveis comparáveis reais.
            </p>
        </div>
        <div class="studio-badges">
            <div class="meta-pill">Base <strong>{ds['total_rows']:,}</strong> imóveis</div>
            <div class="meta-pill">Holdout R² <strong>{holdout['R2']:.4f}</strong></div>
            <div class="meta-pill">MAE <strong>${holdout['MAE']:,.0f}</strong></div>
            <div class="meta-pill">Cobertura P10–P90 <strong>{cqr['empirical_coverage_holdout_pct']:.1f}%</strong></div>
        </div>
    </div>
    """


def render_valuation_hero(
    valuation: dict,
    neighborhood_label: str,
    unit: str,
    area_liv_display: float,
    total_area_display: float,
) -> str:
    """Render the primary valuation appraisal card with calibrated range and KPI strip."""
    price = valuation["predicted_price"]
    p10 = valuation["p10_price"]
    p90 = valuation["p90_price"]
    delta_nb = valuation["delta_vs_nb_pct"]
    cov = valuation["empirical_coverage_pct"]
    nb_med = valuation["neighborhood_median"]
    nb_count = valuation["neighborhood_count"]
    mkt_pct = valuation["market_percentile"]

    if delta_nb >= 3.0:
        badge_cls = "delta-pos"
        badge_txt = f"{delta_nb:+.1f}% vs. mediana de {neighborhood_label}"
    elif delta_nb <= -3.0:
        badge_cls = "delta-neg"
        badge_txt = f"{delta_nb:+.1f}% vs. mediana de {neighborhood_label}"
    else:
        badge_cls = "delta-neu"
        badge_txt = f"Alinhado à mediana de {neighborhood_label} ({delta_nb:+.1f}%)"

    unit_price = (
        valuation["price_per_sqm_liv"] if unit == "m²" else valuation["price_per_sqft_liv"]
    )
    unit_suffix = "/m²" if unit == "m²" else "/ft²"

    return f"""
    <div class="valuation-hero">
        <div class="valuation-top-row">
            <div>
                <div class="valuation-label">Valor de mercado estimado (USD)</div>
                <div class="valuation-price">${price:,.0f}</div>
                <div class="valuation-range-pill">
                    <span>Faixa calibrada P10–P90 ({cov:.0f}% cobertura empírica):</span>
                    <span class="mono">${p10:,.0f} – ${p90:,.0f}</span>
                </div>
            </div>
            <div>
                <span class="delta-badge {badge_cls}">{badge_txt}</span>
            </div>
        </div>
        <div class="kpi-strip">
            <div class="kpi-cell">
                <span class="kpi-cell-label">Preço por área útil</span>
                <span class="kpi-cell-value">${unit_price:,.0f}{unit_suffix}</span>
                <span class="kpi-cell-sub">{area_liv_display:,.0f} {unit} úteis · {total_area_display:,.0f} {unit} totais</span>
            </div>
            <div class="kpi-cell">
                <span class="kpi-cell-label">Mediana do bairro</span>
                <span class="kpi-cell-value">${nb_med:,.0f}</span>
                <span class="kpi-cell-sub">{nb_count} vendas em {neighborhood_label}</span>
            </div>
            <div class="kpi-cell">
                <span class="kpi-cell-label">Amplitude de incerteza</span>
                <span class="kpi-cell-value">±{valuation['spread_half_pct']:.1f}%</span>
                <span class="kpi-cell-sub">Calibração conformal individual</span>
            </div>
            <div class="kpi-cell">
                <span class="kpi-cell-label">Posição no mercado</span>
                <span class="kpi-cell-value">P{mkt_pct:.0f}</span>
                <span class="kpi-cell-sub">Acima de {mkt_pct:.0f}% dos imóveis de Ames</span>
            </div>
        </div>
    </div>
    """


def render_model_kpi_grid(metadata: dict) -> str:
    """Render the 5-metric holdout & conformal performance strip on the Engineering tab."""
    h = metadata["production_model"]["metrics_holdout"]
    cv = metadata["production_model"]["metrics_cv"]
    cqr = metadata["conformal_intervals"]

    return f"""
    <div class="metric-grid">
        <div class="metric-box metric-box-accent">
            <div class="metric-box-label">MAE (Holdout)</div>
            <div class="metric-box-val">${h['MAE']:,.0f}</div>
            <div class="metric-box-note">CV 5-fold: ${cv['CV_MAE_mean']:,.0f} ± ${cv['CV_MAE_std']:,.0f}</div>
        </div>
        <div class="metric-box">
            <div class="metric-box-label">RMSE (Holdout)</div>
            <div class="metric-box-val">${h['RMSE']:,.0f}</div>
            <div class="metric-box-note">Erro mediano: ${h['MedianAE']:,.0f}</div>
        </div>
        <div class="metric-box">
            <div class="metric-box-label">R² (Holdout)</div>
            <div class="metric-box-val">{h['R2']:.4f}</div>
            <div class="metric-box-note">CV 5-fold: {cv['CV_R2_mean']:.4f}</div>
        </div>
        <div class="metric-box">
            <div class="metric-box-label">MAPE (Erro %)</div>
            <div class="metric-box-val">{h['MAPE']:.2f}%</div>
            <div class="metric-box-note">RMSLE: {h['RMSLE']:.4f}</div>
        </div>
        <div class="metric-box metric-box-accent">
            <div class="metric-box-label">Cobertura P10–P90</div>
            <div class="metric-box-val">{cqr['empirical_coverage_holdout_pct']:.1f}%</div>
            <div class="metric-box-note">Alvo {cqr['target_coverage_pct']:.0f}% · ±{cqr['median_relative_half_width_pct']:.1f}% med.</div>
        </div>
    </div>
    """


def render_ood_banner(ood: dict) -> str:
    """Render an amber extrapolation notice when user inputs exceed P01–P99 training bounds."""
    if ood.get("status") != "ood" or not ood.get("alerts"):
        return ""
    items = "".join(f"<li>{a['message']}</li>" for a in ood["alerts"])
    return f"""
    <div class="ood-banner">
        <div class="ood-banner-title">Aviso de extrapolação (Out-of-Distribution)</div>
        <div>Um ou mais parâmetros estão fora da faixa típica (P01–P99) observada no treino de Ames. A estimativa e a faixa P10–P90 têm menor confiabilidade estatística nesta região:</div>
        <ul>{items}</ul>
    </div>
    """


def render_ab_comparison_cards(
    comp: dict,
    nb_a: str,
    nb_b: str,
    unit: str,
) -> str:
    """Render the 3-column summary comparing Reference Property A vs Current Property B."""
    delta = comp["delta_price_usd"]
    delta_pct = comp["delta_price_pct"]
    delta_sign = "+" if delta >= 0 else "-"
    delta_color = "#157A5C" if delta >= 0 else "#B83A2D"
    u_suffix = "/m²" if unit == "m²" else "/ft²"

    return f"""
    <div class="ab-grid">
        <div class="ab-card">
            <div class="ab-card-tag">Imóvel A · Referência fixada</div>
            <div class="ab-card-price">${comp['price_a']:,.0f}</div>
            <div class="ab-card-sub">{nb_a} · ${comp['unit_price_a']:,.0f}{u_suffix}</div>
        </div>
        <div class="ab-card ab-card-highlight">
            <div class="ab-card-tag">Imóvel B · Simulação atual</div>
            <div class="ab-card-price">${comp['price_b']:,.0f}</div>
            <div class="ab-card-sub">{nb_b} · ${comp['unit_price_b']:,.0f}{u_suffix}</div>
        </div>
        <div class="ab-card">
            <div class="ab-card-tag">Diferença líquida (B − A)</div>
            <div class="ab-card-price" style="color:{delta_color};">{delta_sign}${abs(delta):,.0f}</div>
            <div class="ab-card-sub">{delta_pct:+.1f}% no valor total · {comp['delta_unit_price']:+,.0f} USD{u_suffix}</div>
        </div>
    </div>
    """
