"""Interactive Plotly chart builders harmonized with the Valuation Studio palette."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import NEIGHBORHOOD_NAMES, TARGET
from src.inference import sqft_to_sqm
from .styles import PALETTE

BASE_FONT = dict(family="DM Sans, -apple-system, sans-serif", color=PALETTE["ink_primary"], size=12)
MONO_FONT = dict(family="JetBrains Mono, monospace", color=PALETTE["ink_primary"], size=12)


def _apply_clean_layout(fig: go.Figure, height: int = 360, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=24, r=28, t=34, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=BASE_FONT,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family="DM Sans, sans-serif", size=12, color="#FFFFFF"),
        ),
    )
    fig.update_xaxes(automargin=True, title_standoff=10)
    fig.update_yaxes(automargin=True, title_standoff=12)
    return fig


def make_valuation_range_chart(valuation: dict, neighborhood_label: str) -> go.Figure:
    """Horizontal precision appraisal gauge showing P10–Estimate–P90 and market medians."""
    p10 = valuation["p10_price"]
    est = valuation["predicted_price"]
    p90 = valuation["p90_price"]
    nb_med = valuation["neighborhood_median"]
    mkt_med = valuation["market_median"]

    low_bound = min(p10, nb_med, mkt_med) * 0.82
    high_bound = max(p90, nb_med, mkt_med) * 1.12

    fig = go.Figure()

    # Background scale track
    fig.add_trace(
        go.Scatter(
            x=[low_bound, high_bound],
            y=[0, 0],
            mode="lines",
            line=dict(color=PALETTE["border"], width=8),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Calibrated P10-P90 interval bar
    fig.add_trace(
        go.Scatter(
            x=[p10, p90],
            y=[0, 0],
            mode="lines+markers",
            line=dict(color=PALETTE["accent"], width=12),
            marker=dict(size=10, color=PALETTE["accent"], symbol="line-ns-open"),
            name="Faixa P10–P90",
            hovertemplate="Limite da faixa: $%{x:,.0f}<extra></extra>",
        )
    )

    # Market median marker
    fig.add_trace(
        go.Scatter(
            x=[mkt_med],
            y=[0],
            mode="markers",
            marker=dict(size=11, color=PALETTE["neutral_bar"], symbol="diamond"),
            name="Mediana Ames",
            hovertemplate="Mediana de Ames: $%{x:,.0f}<extra></extra>",
        )
    )

    # Neighborhood median marker
    fig.add_trace(
        go.Scatter(
            x=[nb_med],
            y=[0],
            mode="markers",
            marker=dict(
                size=12,
                color="#FFFFFF",
                line=dict(color=PALETTE["ink_primary"], width=2.5),
                symbol="circle",
            ),
            name=f"Mediana {neighborhood_label}",
            hovertemplate=f"Mediana de {neighborhood_label}: $%{{x:,.0f}}<extra></extra>",
        )
    )

    # Point estimate focal marker
    fig.add_trace(
        go.Scatter(
            x=[est],
            y=[0],
            mode="markers+text",
            marker=dict(
                size=16,
                color=PALETTE["accent"],
                line=dict(color="#FFFFFF", width=3),
            ),
            text=[f"<b>${est:,.0f}</b>"],
            textposition="top center",
            textfont=dict(family="JetBrains Mono, monospace", size=13, color=PALETTE["ink_primary"]),
            name="Estimativa central",
            hovertemplate="Estimativa central: $%{x:,.0f}<extra></extra>",
        )
    )

    fig.add_annotation(
        x=p10,
        y=-0.34,
        text=f"P10: ${p10:,.0f}",
        showarrow=False,
        font=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.add_annotation(
        x=p90,
        y=-0.34,
        text=f"P90: ${p90:,.0f}",
        showarrow=False,
        font=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )

    fig.update_xaxes(
        range=[low_bound, high_bound],
        tickprefix="$",
        tickformat=",.0f",
        showgrid=True,
        gridcolor="#EDF2F7",
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(visible=False, range=[-0.65, 0.72])
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11.5, color=PALETTE["ink_secondary"]),
        )
    )
    return _apply_clean_layout(fig, height=168, margin=dict(l=12, r=12, t=34, b=22))


def make_shap_waterfall_chart(shap_result: dict) -> go.Figure:
    """Exact dollar-reconciled SHAP valuation bridge from market baseline to estimate."""
    base_price = shap_result["base_price"]
    top_df = shap_result["top_factors"]
    other_dollar = shap_result["other_factors_dollar"]
    other_count = shap_result["other_factors_count"]
    other_pct = shap_result["other_factors_pct"]
    pred_price = shap_result["predicted_price"]

    labels = ["Base de mercado (Ames)"]
    measures = ["absolute"]
    values = [base_price]
    texts = [f"${base_price:,.0f}"]
    hover_texts = [f"<b>Base do modelo (valor médio log)</b><br>${base_price:,.0f}"]

    for _, row in top_df.iterrows():
        val = float(row["impact_dollar"])
        pct = float(row["impact_pct"])
        labels.append(str(row["label_pt"]))
        measures.append("relative")
        values.append(val)
        sign = "+" if val >= 0 else "-"
        texts.append(f"{sign}${abs(val):,.0f}")
        hover_texts.append(
            f"<b>{row['label_pt']}</b><br>"
            f"Impacto reconciliado: {sign}${abs(val):,.0f}<br>"
            f"Efeito multiplicativo: {pct:+.1f}%"
        )

    if other_count > 0 and abs(other_dollar) >= 1.0:
        labels.append(f"Demais {other_count} variáveis")
        measures.append("relative")
        values.append(other_dollar)
        sign = "+" if other_dollar >= 0 else "-"
        texts.append(f"{sign}${abs(other_dollar):,.0f}")
        hover_texts.append(
            f"<b>Soma de outras {other_count} variáveis</b><br>"
            f"Impacto líquido: {sign}${abs(other_dollar):,.0f}<br>"
            f"Efeito multiplicativo: {other_pct:+.1f}%"
        )

    labels.append("Estimativa final")
    measures.append("total")
    values.append(pred_price)
    texts.append(f"${pred_price:,.0f}")
    hover_texts.append(f"<b>Preço final estimado</b><br>${pred_price:,.0f}")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5),
            hovertext=hover_texts,
            hoverinfo="text",
            connector=dict(line=dict(color=PALETTE["border_strong"], width=1, dash="dot")),
            increasing=dict(marker=dict(color=PALETTE["positive"])),
            decreasing=dict(marker=dict(color=PALETTE["negative"])),
            totals=dict(marker=dict(color=PALETTE["accent"])),
        )
    )

    y_min = min(base_price, pred_price) * 0.55
    y_max = max(base_price, pred_price) * 1.18
    # Expand range slightly if cumulative peaks exceed bounds
    cum = np.cumsum([base_price] + [v for v, m in zip(values[1:], measures[1:]) if m == "relative"])
    if len(cum) > 0:
        y_max = max(y_max, float(np.max(cum)) * 1.14)
        y_min = min(y_min, float(np.min(cum)) * 0.85)
    y_min = max(0.0, y_min)

    fig.update_yaxes(
        tickprefix="$",
        tickformat=",.0f",
        gridcolor="#EDF2F7",
        range=[y_min, y_max],
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_xaxes(tickangle=-25, tickfont=dict(size=11, color=PALETTE["ink_secondary"]))
    return _apply_clean_layout(fig, height=400, margin=dict(l=20, r=16, t=22, b=95))


def make_what_if_chart(what_if_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart quantifying predicted dollar uplift per renovation scenario."""
    df = what_if_df.sort_values("Impacto (USD)", ascending=True)
    colors = [
        PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in df["Impacto (USD)"]
    ]
    labels = [
        f"+${v:,.0f} ({p:+.1f}%)" if v >= 0 else f"-${abs(v):,.0f} ({p:+.1f}%)"
        for v, p in zip(df["Impacto (USD)"], df["Impacto (%)"])
    ]

    fig = go.Figure(
        go.Bar(
            x=df["Impacto (USD)"],
            y=df["Cenário"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=labels,
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_primary"]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Impacto estimado: $%{x:+,.0f}<br>"
                "Novo preço estimado: $%{customdata[0]:,.0f}<extra></extra>"
            ),
            customdata=df[["Novo Preço (USD)"]].to_numpy(),
        )
    )

    max_abs = max(float(df["Impacto (USD)"].abs().max()), 1000.0)
    min_val = min(0.0, float(df["Impacto (USD)"].min()) * 1.35)
    fig.update_xaxes(
        range=[min_val, max_abs * 1.35],
        tickprefix="$",
        tickformat="+,.0f",
        gridcolor="#EDF2F7",
        zeroline=True,
        zerolinecolor=PALETTE["border_strong"],
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(tickfont=dict(size=11.5, color=PALETTE["ink_primary"]), automargin=True)
    return _apply_clean_layout(fig, height=max(270, len(df) * 46 + 68), margin=dict(l=18, r=56, t=16, b=38))


def make_market_neighborhood_chart(
    reference_df: pd.DataFrame,
    selected_nb: str,
    metric_mode: str = "median_price",
    unit: str = "m²",
) -> go.Figure:
    """Rank all Ames neighborhoods by median price or price per area, highlighting active selection."""
    df = reference_df.copy()
    area_col = df["Gr Liv Area"].map(sqft_to_sqm) if unit == "m²" else df["Gr Liv Area"]
    df["unit_price"] = df[TARGET] / area_col.clip(lower=1.0)

    grouped = (
        df.groupby("Neighborhood", as_index=False)
        .agg(
            median_price=(TARGET, "median"),
            median_unit_price=("unit_price", "median"),
            count=(TARGET, "count"),
        )
    )
    grouped["label"] = grouped["Neighborhood"].map(
        lambda c: f"{NEIGHBORHOOD_NAMES.get(c, c)} ({c})"
    )

    val_col = "median_price" if metric_mode == "median_price" else "median_unit_price"
    grouped = grouped.sort_values(val_col, ascending=True)

    colors = [
        PALETTE["accent"] if code == selected_nb else "#CBD5E1"
        for code in grouped["Neighborhood"]
    ]

    unit_suffix = "" if metric_mode == "median_price" else (f"/{unit}")
    fig = go.Figure(
        go.Bar(
            x=grouped[val_col],
            y=grouped["label"],
            orientation="h",
            marker=dict(color=colors),
            customdata=grouped[["count"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Mediana: $%{{x:,.0f}}{unit_suffix}<br>"
                "Vendas registradas: %{customdata[0]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(
        tickprefix="$",
        tickformat=",.0f",
        gridcolor="#EDF2F7",
        title="Mediana do preço de venda (USD)"
        if metric_mode == "median_price"
        else f"Mediana por área útil (USD/{unit})",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(tickfont=dict(size=11, color=PALETTE["ink_primary"]), automargin=True)
    return _apply_clean_layout(fig, height=660, margin=dict(l=18, r=28, t=14, b=50))


def make_market_scatter_chart(
    reference_df: pd.DataFrame,
    prop_area_display: float,
    predicted_price: float,
    unit: str = "m²",
) -> go.Figure:
    """Area vs SalePrice market landscape showing exactly where the simulated home lands."""
    df = reference_df.copy()
    x_vals = df["Gr Liv Area"].map(sqft_to_sqm) if unit == "m²" else df["Gr Liv Area"]
    nb_names = df["Neighborhood"].map(lambda c: NEIGHBORHOOD_NAMES.get(c, c))

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=x_vals,
            y=df[TARGET],
            mode="markers",
            marker=dict(
                size=6,
                color=df["Overall Qual"],
                colorscale=[
                    [0.0, "#CBD5E1"],
                    [0.45, "#64748B"],
                    [0.75, "#2C7A88"],
                    [1.0, "#08444F"],
                ],
                opacity=0.65,
                colorbar=dict(
                    title="Qualidade",
                    thickness=12,
                    len=0.75,
                    tickfont=dict(size=10),
                ),
            ),
            customdata=np.column_stack([nb_names, df["Overall Qual"], df["Year Built"]]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Área útil: %{{x:,.0f}} {unit}<br>"
                "Preço real: $%{y:,.0f}<br>"
                "Qualidade: %{customdata[1]}/10 · Ano: %{customdata[2]}<extra></extra>"
            ),
            name="Vendas históricas (Ames)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[prop_area_display],
            y=[predicted_price],
            mode="markers+text",
            marker=dict(
                size=16,
                color="#B83A2D",
                symbol="star",
                line=dict(color="#FFFFFF", width=2),
            ),
            text=["Imóvel simulado"],
            textposition="top center",
            textfont=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#B83A2D"),
            hovertemplate=(
                "<b>Imóvel simulado</b><br>"
                f"Área útil: %{{x:,.0f}} {unit}<br>"
                "Valor estimado: $%{y:,.0f}<extra></extra>"
            ),
            name="Imóvel simulado",
        )
    )

    fig.update_xaxes(
        title=f"Área útil acima do solo ({unit})",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(
        title="Preço de venda (USD)",
        tickprefix="$",
        tickformat="~s",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return _apply_clean_layout(fig, height=450, margin=dict(l=20, r=20, t=38, b=50))


def make_actual_vs_predicted_chart(holdout_df: pd.DataFrame) -> go.Figure:
    """Holdout diagnostic scatter colored by conformal interval coverage."""
    covered = holdout_df[holdout_df["covered"]]
    outside = holdout_df[~holdout_df["covered"]]

    max_val = float(max(holdout_df["actual"].max(), holdout_df["predicted"].max())) * 1.05

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color=PALETTE["ink_muted"], width=1.5, dash="dash"),
            name="Previsão perfeita (y = x)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=covered["actual"],
            y=covered["predicted"],
            mode="markers",
            marker=dict(size=6.5, color=PALETTE["accent"], opacity=0.72),
            name=f"Dentro do intervalo P10–P90 ({len(covered)})",
            customdata=covered[["abs_pct_error", "neighborhood"]].to_numpy(),
            hovertemplate=(
                "Real: $%{x:,.0f}<br>Previsto: $%{y:,.0f}<br>"
                "Erro abs.: %{customdata[0]:.1f}% · Bairro: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=outside["actual"],
            y=outside["predicted"],
            mode="markers",
            marker=dict(size=7, color=PALETTE["negative"], symbol="x", opacity=0.85),
            name=f"Fora do intervalo ({len(outside)})",
            customdata=outside[["abs_pct_error", "neighborhood"]].to_numpy(),
            hovertemplate=(
                "Real: $%{x:,.0f}<br>Previsto: $%{y:,.0f}<br>"
                "Erro abs.: %{customdata[0]:.1f}% · Bairro: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(
        title="Preço real de venda (USD)",
        tickprefix="$",
        tickformat="~s",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(
        title="Preço previsto pelo modelo (USD)",
        tickprefix="$",
        tickformat="~s",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return _apply_clean_layout(fig, height=410, margin=dict(l=20, r=20, t=40, b=50))


def make_residuals_chart(holdout_df: pd.DataFrame) -> go.Figure:
    """Distribution of percentage prediction residuals on untouched holdout data."""
    pct_err = ((holdout_df["predicted"] - holdout_df["actual"]) / holdout_df["actual"]) * 100.0
    clipped = pct_err.clip(-40, 40)

    fig = go.Figure(
        go.Histogram(
            x=clipped,
            nbinsx=38,
            marker=dict(color=PALETTE["accent"], line=dict(color="#FFFFFF", width=0.6)),
            opacity=0.85,
            hovertemplate="Erro relativo: %{x:.1f}%<br>Imóveis: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.8, line_dash="dash", line_color=PALETTE["ink_primary"])

    fig.update_xaxes(
        title="Erro percentual relativo: (Previsto − Real) / Real (%)",
        ticksuffix="%",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(
        title="Frequência (imóveis no holdout)",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    return _apply_clean_layout(fig, height=400, margin=dict(l=16, r=16, t=22, b=46))


def make_global_shap_chart(global_shap: list[dict]) -> go.Figure:
    """Clean horizontal ranking of top global SHAP drivers aggregated by source feature."""
    df = pd.DataFrame(global_shap).head(14).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=df["mean_impact_pct"],
            y=df["label_pt"],
            orientation="h",
            marker=dict(color=PALETTE["accent"]),
            text=[f"~{v:.1f}%" for v in df["mean_impact_pct"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_primary"]),
            customdata=df[["mean_abs_shap_log", "feature"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[1]})<br>"
                "Impacto médio aproximado: %{x:.2f}% no preço<br>"
                "Mean |SHAP| (log): %{customdata[0]:.4f}<extra></extra>"
            ),
        )
    )
    max_x = float(df["mean_impact_pct"].max()) * 1.25
    fig.update_xaxes(
        range=[0, max_x],
        ticksuffix="%",
        title="Impacto médio aproximado no preço (via Mean |SHAP| agrupado)",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(tickfont=dict(size=11.5, color=PALETTE["ink_primary"]))
    return _apply_clean_layout(fig, height=450, margin=dict(l=16, r=36, t=14, b=46))


def make_ab_delta_chart(comp: dict) -> go.Figure:
    """Horizontal diverging bar chart showing exact SHAP dollar deltas (Property B minus A)."""
    df = comp["top_delta_drivers"].copy()
    df = df[df["abs_delta"] >= 50.0].sort_values("delta_dollar", ascending=True)
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="Imóvel A e Imóvel B possuem a mesma configuração.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=13, color=PALETTE["ink_muted"]),
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return _apply_clean_layout(fig, height=220)

    colors = [
        PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in df["delta_dollar"]
    ]
    labels = [
        f"+${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}" for v in df["delta_dollar"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df["delta_dollar"],
            y=df["label_pt"],
            orientation="h",
            marker=dict(color=colors),
            text=labels,
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_primary"]),
            hovertemplate="<b>%{y}</b><br>Diferença atribuída (B − A): $%{x:+,.0f}<extra></extra>",
        )
    )
    max_abs = max(float(df["abs_delta"].max()), 1000.0)
    fig.update_xaxes(
        range=[-max_abs * 1.35, max_abs * 1.35],
        tickprefix="$",
        tickformat="+,.0f",
        gridcolor="#EDF2F7",
        zeroline=True,
        zerolinecolor=PALETTE["ink_muted"],
        title="Diferença atribuída pelo modelo (USD: Imóvel B − Imóvel A)",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_yaxes(tickfont=dict(size=11.5, color=PALETTE["ink_primary"]), automargin=True)
    return _apply_clean_layout(
        fig, height=max(270, len(df) * 44 + 70), margin=dict(l=20, r=48, t=16, b=50)
    )


def make_slice_evaluation_chart(slices: list[dict], target_coverage: float = 80.0) -> go.Figure:
    """Grouped bar chart showing MAPE (%) and P10-P90 empirical coverage (%) across segments."""
    df = pd.DataFrame(slices)
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Cobertura P10–P90 (%)",
            x=df["segment"],
            y=df["coverage_pct"],
            marker=dict(color=PALETTE["accent"]),
            text=[f"{v:.1f}%" for v in df["coverage_pct"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            customdata=df[["count", "MAE"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b> (n=%{customdata[0]})<br>"
                "Cobertura P10–P90: %{y:.1f}%<br>"
                "MAE do segmento: $%{customdata[1]:,.0f}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Bar(
            name="MAPE — Erro percentual (%)",
            x=df["segment"],
            y=df["MAPE"],
            marker=dict(color="#94A3B8"),
            text=[f"{v:.1f}%" for v in df["MAPE"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            customdata=df[["count", "MAE"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b> (n=%{customdata[0]})<br>"
                "MAPE: %{y:.2f}%<br>"
                "MAE do segmento: $%{customdata[1]:,.0f}<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=target_coverage,
        line_dash="dash",
        line_color=PALETTE["ink_primary"],
        line_width=1.4,
        annotation_text=f"Meta cobertura ({target_coverage:.0f}%)",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color=PALETTE["ink_secondary"]),
    )

    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_yaxes(
        range=[0, 108],
        ticksuffix="%",
        gridcolor="#EDF2F7",
        tickfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["ink_muted"]),
    )
    fig.update_xaxes(tickfont=dict(size=11.5, color=PALETTE["ink_primary"]))
    return _apply_clean_layout(fig, height=340, margin=dict(l=16, r=16, t=38, b=36))
