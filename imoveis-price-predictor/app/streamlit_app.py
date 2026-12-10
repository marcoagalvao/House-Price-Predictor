"""Ames Valuation Studio — Interactive Real Estate Valuation & ML Explainability App."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pandas as pd
import streamlit as st

# Ensure `src` and `app` resolve cleanly whether launched from repo root or subproject
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.charts import (  # noqa: E402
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
from app.styles import (  # noqa: E402
    CUSTOM_CSS,
    render_ab_comparison_cards,
    render_model_kpi_grid,
    render_ood_banner,
    render_studio_header,
    render_valuation_hero,
)
from src.config import (  # noqa: E402
    HOUSE_STYLE_LABELS,
    KITCHEN_QUAL_LABELS,
    NEIGHBORHOOD_NAMES,
    PROPERTY_PRESETS,
    REFERENCE_SALE_YEAR,
    TARGET,
)
from src.inference import (  # noqa: E402
    ModelBundle,
    PropertyInput,
    build_appraisal_report_markdown,
    compare_properties,
    detect_out_of_distribution,
    explain_prediction_shap,
    find_comparable_homes,
    generate_plain_summary,
    load_model_bundle,
    predict_valuation,
    property_to_dict,
    simulate_what_if_scenarios,
    sqft_to_sqm,
    sqm_to_sqft,
)

# =============================================================================
# Page config & CSS injection
# =============================================================================
st.set_page_config(
    page_title="Ames Valuation Studio · Preditor de Preços Imobiliários",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Carregando modelos calibrados e explicador SHAP...")
def get_bundle() -> ModelBundle:
    return load_model_bundle()


QUAL_DESCRIPTIONS = {
    1: "Muito precária",
    2: "Precária",
    3: "Básica / simples",
    4: "Abaixo da média",
    5: "Padrão médio",
    6: "Acima da média",
    7: "Boa qualidade",
    8: "Muito boa / superior",
    9: "Excelente / alto padrão",
    10: "Excepcional / luxo",
}


# =============================================================================
# Session State initialization & safe callbacks
# =============================================================================
def _area_from_sqft(sqft: float, unit: str) -> int:
    return int(round(sqft_to_sqm(sqft))) if unit == "m²" else int(round(sqft))


def _area_to_sqft(val: float, unit: str) -> float:
    return sqm_to_sqft(val) if unit == "m²" else float(val)


def init_state() -> None:
    if "unit_system" not in st.session_state:
        st.session_state["unit_system"] = "m²"
        st.session_state["_prev_unit"] = "m²"
        apply_preset("familiar")


def apply_preset(preset_key: str) -> None:
    preset = PROPERTY_PRESETS[preset_key]
    unit = st.session_state.get("unit_system", "m²")
    st.session_state["active_preset"] = preset_key
    st.session_state["w_neighborhood"] = preset["neighborhood"]
    st.session_state["w_overall_qual"] = preset["overall_qual"]
    st.session_state["w_overall_cond"] = preset["overall_cond"]
    st.session_state["w_liv_area"] = _area_from_sqft(preset["gr_liv_area_sqft"], unit)
    st.session_state["w_bsmt_area"] = _area_from_sqft(preset["total_bsmt_sf_sqft"], unit)
    st.session_state["w_lot_area"] = _area_from_sqft(preset["lot_area_sqft"], unit)
    st.session_state["w_year_built"] = preset["year_built"]
    st.session_state["w_year_remod"] = preset["year_remod"]
    st.session_state["w_bedrooms"] = preset["bedrooms"]
    st.session_state["w_full_bath"] = preset["full_bath"]
    st.session_state["w_half_bath"] = preset["half_bath"]
    st.session_state["w_garage_cars"] = preset["garage_cars"]
    st.session_state["w_fireplaces"] = preset["fireplaces"]
    st.session_state["w_central_air"] = preset["central_air"]
    st.session_state["w_kitchen_qual"] = preset["kitchen_qual"]
    st.session_state["w_house_style"] = preset["house_style"]


def handle_unit_change() -> None:
    old_unit = st.session_state.get("_prev_unit", "m²")
    new_unit = st.session_state.get("unit_system", "m²")
    if old_unit == new_unit:
        return
    for key, min_sqm, max_sqm, min_ft, max_ft in [
        ("w_liv_area", 35, 450, 380, 4800),
        ("w_bsmt_area", 0, 350, 0, 3800),
        ("w_lot_area", 140, 5000, 1500, 55000),
    ]:
        curr = float(st.session_state.get(key, 100))
        sqft_val = _area_to_sqft(curr, old_unit)
        converted = _area_from_sqft(sqft_val, new_unit)
        lo, hi = (min_sqm, max_sqm) if new_unit == "m²" else (min_ft, max_ft)
        st.session_state[key] = max(lo, min(hi, converted))
    st.session_state["_prev_unit"] = new_unit


# =============================================================================
# Load artifacts & render Masthead
# =============================================================================
bundle = get_bundle()
init_state()

st.markdown(render_studio_header(bundle.metadata), unsafe_allow_html=True)

with st.expander("Como usar e interpretar este avaliador (guia rápido em 30 segundos)", expanded=False):
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.markdown(
            "**1. Escolha ou personalize o imóvel**\n\n"
            "Clique em um dos 3 perfis prontos (Compacta, Familiar ou Alto padrão) ou ajuste bairro, "
            "área, qualidade e ano de construção no painel esquerdo. Alterne livremente entre **m²** e **ft²**."
        )
    with g2:
        st.markdown(
            "**2. Entenda o preço e a faixa P10–P90**\n\n"
            "O valor principal é a melhor estimativa em dólares (mercado histórico de Ames, EUA). "
            "A faixa P10–P90 não é uma margem fixa: ela é calibrada estatisticamente para conter cerca de **8 em cada 10** vendas reais."
        )
    with g3:
        st.markdown(
            "**3. Veja o porquê e simule cenários**\n\n"
            "Explore **Composição do preço** para ver quanto cada característica somou ou descontou, "
            "confira **5 casas reais parecidas**, simule **reformas** ou **fixe um imóvel A** para comparar lado a lado."
        )

tab_val, tab_market, tab_eng = st.tabs(
    ["Avaliador de imóveis", "Explorador de mercado", "Engenharia e modelo"]
)

# =============================================================================
# TAB 1 — AVALIADOR DE IMÓVEIS
# =============================================================================
with tab_val:
    st.caption(
        "Comece com um perfil pronto ou ajuste os dados do imóvel abaixo — o preço e os gráficos atualizam automaticamente:"
    )
    # Top utility bar: Quick presets + unit switch
    u_col1, u_col2 = st.columns([2.2, 1.0], gap="medium")
    with u_col1:
        p_cols = st.columns([1.0, 1.0, 1.0], gap="small")
        for col, (p_key, p_cfg) in zip(p_cols, PROPERTY_PRESETS.items()):
            with col:
                st.button(
                    f"{p_cfg['label']} · {p_cfg['subtitle'].split('·')[1].strip()}",
                    key=f"btn_preset_{p_key}",
                    on_click=apply_preset,
                    args=(p_key,),
                    width="stretch",
                )
    with u_col2:
        st.radio(
            "Sistema de medidas",
            options=["m²", "ft²"],
            format_func=lambda u: "Métrico (m²)" if u == "m²" else "Imperial (ft²)",
            horizontal=True,
            key="unit_system",
            on_change=handle_unit_change,
            label_visibility="collapsed",
        )

    unit = st.session_state["unit_system"]
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    # Asymmetric 2-column studio layout (38% control rail / 62% appraisal canvas)
    rail_col, canvas_col = st.columns([1.05, 1.75], gap="large")

    neighborhood_codes = sorted(bundle.reference_df["Neighborhood"].unique())

    with rail_col:
        with st.container(border=True):
            st.markdown(
                "<div class='rail-title'>Especificações do imóvel</div>"
                "<div class='rail-sub'>Altere os campos para recalcular preço, faixa P10–P90, SHAP e comparáveis em tempo real.</div>",
                unsafe_allow_html=True,
            )

            nb_code = st.selectbox(
                "Bairro (Ames, Iowa)",
                options=neighborhood_codes,
                format_func=lambda c: f"{NEIGHBORHOOD_NAMES.get(c, c)} ({c})",
                key="w_neighborhood",
            )

            overall_qual = st.slider(
                "Qualidade geral de construção e acabamento",
                min_value=1,
                max_value=10,
                key="w_overall_qual",
                help="Escala oficial do Ames Housing: 1 (muito precária) a 10 (excelência construtiva).",
            )
            st.caption(f"Nível {overall_qual}/10 — {QUAL_DESCRIPTIONS[overall_qual]}")

            a1, a2 = st.columns(2)
            liv_min, liv_max, liv_step = (35, 450, 5) if unit == "m²" else (380, 4800, 50)
            bsmt_min, bsmt_max, bsmt_step = (0, 350, 5) if unit == "m²" else (0, 3800, 50)

            with a1:
                liv_area_disp = st.number_input(
                    f"Área útil ({unit})",
                    min_value=liv_min,
                    max_value=liv_max,
                    step=liv_step,
                    key="w_liv_area",
                    help="Área habitável acima do solo (Gr Liv Area). Convertida automaticamente para ft² na inferência.",
                )
            with a2:
                bsmt_area_disp = st.number_input(
                    f"Área do porão ({unit})",
                    min_value=bsmt_min,
                    max_value=bsmt_max,
                    step=bsmt_step,
                    key="w_bsmt_area",
                    help="Informe 0 se o imóvel não possuir porão/subsolo.",
                )

            y1, y2 = st.columns(2)
            with y1:
                year_built = st.slider(
                    "Ano de construção",
                    min_value=1880,
                    max_value=REFERENCE_SALE_YEAR,
                    key="w_year_built",
                )
            with y2:
                garage_cars = st.slider(
                    "Vagas de garagem",
                    min_value=0,
                    max_value=4,
                    key="w_garage_cars",
                )

            r1, r2, r3 = st.columns(3)
            with r1:
                bedrooms = st.number_input("Quartos", min_value=1, max_value=7, key="w_bedrooms")
            with r2:
                full_bath = st.number_input("Banheiros", min_value=1, max_value=4, key="w_full_bath")
            with r3:
                half_bath = st.number_input("Lavabos", min_value=0, max_value=3, key="w_half_bath")

            central_air = st.toggle(
                "Possui ar-condicionado central",
                key="w_central_air",
            )

            with st.expander("Refinamentos estruturais (opcional)", expanded=False):
                lot_min, lot_max, lot_step = (140, 5000, 25) if unit == "m²" else (1500, 55000, 250)
                lot_area_disp = st.number_input(
                    f"Área do terreno ({unit})",
                    min_value=lot_min,
                    max_value=lot_max,
                    step=lot_step,
                    key="w_lot_area",
                )

                kitchen_qual = st.selectbox(
                    "Padrão da cozinha",
                    options=["Ex", "Gd", "TA", "Fa", "Po"],
                    format_func=lambda k: KITCHEN_QUAL_LABELS[k],
                    key="w_kitchen_qual",
                )

                house_style = st.selectbox(
                    "Estilo arquitetônico",
                    options=list(HOUSE_STYLE_LABELS.keys()),
                    format_func=lambda k: HOUSE_STYLE_LABELS[k],
                    key="w_house_style",
                )

                c_adv1, c_adv2 = st.columns(2)
                with c_adv1:
                    overall_cond = st.slider(
                        "Estado de conservação",
                        min_value=1,
                        max_value=10,
                        key="w_overall_cond",
                    )
                with c_adv2:
                    fireplaces = st.slider(
                        "Lareiras",
                        min_value=0,
                        max_value=3,
                        key="w_fireplaces",
                    )

                year_remod = st.slider(
                    "Ano da última reforma",
                    min_value=1950,
                    max_value=REFERENCE_SALE_YEAR,
                    key="w_year_remod",
                    help="Se anterior ao ano de construção, considera-se sem reforma posterior.",
                )

    # Assemble canonical PropertyInput (converted cleanly to sq ft internally)
    prop = PropertyInput(
        neighborhood=nb_code,
        overall_qual=int(overall_qual),
        overall_cond=int(overall_cond),
        gr_liv_area_sqft=_area_to_sqft(liv_area_disp, unit),
        total_bsmt_sf_sqft=_area_to_sqft(bsmt_area_disp, unit),
        lot_area_sqft=_area_to_sqft(lot_area_disp, unit),
        year_built=int(year_built),
        year_remod=max(int(year_built), int(year_remod)),
        bedrooms=int(bedrooms),
        full_bath=int(full_bath),
        half_bath=int(half_bath),
        garage_cars=int(garage_cars),
        fireplaces=int(fireplaces),
        central_air=bool(central_air),
        kitchen_qual=kitchen_qual,
        house_style=house_style,
        yr_sold=REFERENCE_SALE_YEAR,
    )

    t0 = time.perf_counter()
    valuation = predict_valuation(prop, bundle)
    ood_check = detect_out_of_distribution(prop, bundle.metadata, unit=unit)
    shap_result = explain_prediction_shap(
        valuation["input_df"], bundle, valuation["predicted_price"], top_n=8
    )
    comps_df = find_comparable_homes(
        prop, bundle.reference_df, valuation["predicted_price"], k=5
    )
    what_if_df = simulate_what_if_scenarios(
        prop, bundle, valuation["predicted_price"], unit=unit
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Allow pinning current property as Reference A inside left rail
    with rail_col:
        pin_c1, pin_c2 = st.columns([1.4, 1.0], gap="small")
        with pin_c1:
            if st.button(
                "Fixar como Imóvel A (referência)",
                key="btn_pin_ref_a",
                width="stretch",
                help="Salva a configuração atual como Imóvel A para comparar lado a lado com alterações futuras.",
            ):
                st.session_state["pinned_prop_a"] = prop
                st.rerun()
        with pin_c2:
            if st.button(
                "Limpar A",
                key="btn_clear_ref_a",
                disabled="pinned_prop_a" not in st.session_state,
                width="stretch",
            ):
                st.session_state.pop("pinned_prop_a", None)
                st.rerun()
        if "pinned_prop_a" in st.session_state:
            pa = st.session_state["pinned_prop_a"]
            pa_nb = NEIGHBORHOOD_NAMES.get(pa.neighborhood, pa.neighborhood)
            st.caption(
                f"Referência A ativa: {pa_nb} · Qual. {pa.overall_qual}/10 · "
                f"{sqft_to_sqm(pa.gr_liv_area_sqft):,.0f} m²."
            )

    nb_label = NEIGHBORHOOD_NAMES.get(prop.neighborhood, prop.neighborhood)
    total_area_disp = float(liv_area_disp) + float(bsmt_area_disp)

    with canvas_col:
        # 1. Primary Valuation Appraisal Hero Card
        st.markdown(
            render_valuation_hero(
                valuation=valuation,
                neighborhood_label=nb_label,
                unit=unit,
                area_liv_display=float(liv_area_disp),
                total_area_display=total_area_disp,
            ),
            unsafe_allow_html=True,
        )

        # 1a. Plain-language executive takeaway for quick non-technical reading
        plain_summary = generate_plain_summary(prop, valuation, shap_result)
        st.markdown(
            f"<div class='method-note' style='margin-top:0; margin-bottom:1rem;'>"
            f"<strong>Leitura rápida:</strong> {plain_summary}</div>",
            unsafe_allow_html=True,
        )

        # 1b. Out-of-Distribution alert (only when inputs exceed P01-P99 bounds)
        if ood_check["status"] == "ood":
            st.markdown(render_ood_banner(ood_check), unsafe_allow_html=True)

        # 2. Horizontal Calibrated Range Gauge
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Posicionamento da faixa calibrada</div>"
                "<div class='section-caption'>Intervalo P10–P90 obtido via Conformalized Quantile Regression comparado às medianas local e do mercado.</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_valuation_range_chart(valuation, nb_label),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

        # 3. Analytical Sub-tabs (SHAP Bridge | Real Comps | What-If Upgrades | A vs B)
        sub_shap, sub_comps, sub_whatif, sub_ab = st.tabs(
            [
                "Composição do preço (SHAP)",
                "Imóveis comparáveis reais",
                "Simulador de valorização",
                "Comparar A vs. B",
            ]
        )

        with sub_shap:
            st.markdown(
                "<div class='section-caption'>"
                "<strong>Como ler este gráfico:</strong> começamos no preço base médio de Ames (barra azul à esquerda). "
                "Barras <strong>verdes</strong> mostram o que valorizou este imóvel e barras <strong>vermelhas</strong> o que descontou, "
                "fechando exatamente na estimativa final à direita."
                "</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_shap_waterfall_chart(shap_result),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

            top_tbl = pd.DataFrame(
                {
                    "Variável": shap_result["top_factors"]["label_pt"],
                    "Impacto estimado (USD)": shap_result["top_factors"]["impact_dollar"].map(
                        lambda v: f"+${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}"
                    ),
                    "Efeito multiplicativo (%)": shap_result["top_factors"]["impact_pct"].map(
                        lambda p: f"{p:+.1f}%"
                    ),
                }
            )
            st.dataframe(
                top_tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "Impacto estimado (USD)": st.column_config.TextColumn(alignment="right"),
                    "Efeito multiplicativo (%)": st.column_config.TextColumn(alignment="right"),
                },
            )

        with sub_comps:
            st.markdown(
                "<div class='section-caption'>"
                "Os 5 imóveis reais mais semelhantes já vendidos em Ames (por área útil, porão, qualidade, ano, garagem, banheiros e bairro)."
                "</div>",
                unsafe_allow_html=True,
            )
            area_col_name = "Área Útil (m²)" if unit == "m²" else "Área Útil (ft²)"
            bsmt_col_name = "Porão (m²)" if unit == "m²" else "Porão (ft²)"
            display_comps = comps_df[
                [
                    "Bairro",
                    "Similaridade (%)",
                    "Preço Real (USD)",
                    "Diferença vs Estimativa (%)",
                    "Qualidade",
                    area_col_name,
                    bsmt_col_name,
                    "Ano",
                    "Vagas",
                    "Ano Venda",
                ]
            ].copy()
            display_comps["Diferença vs Estimativa (%)"] = display_comps[
                "Diferença vs Estimativa (%)"
            ].map(lambda p: f"{p:+.1f}%")
            st.dataframe(
                display_comps,
                width="stretch",
                hide_index=True,
                column_config={
                    "Similaridade (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.0f%%"
                    ),
                    "Preço Real (USD)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Diferença vs Estimativa (%)": st.column_config.TextColumn(alignment="right"),
                    area_col_name: st.column_config.NumberColumn(format="%,.0f"),
                    bsmt_col_name: st.column_config.NumberColumn(format="%,.0f"),
                },
            )
            avg_comp_price = float(comps_df["Preço Real (USD)"].mean())
            st.markdown(
                f"<div class='method-note'><strong>Leitura dos comparáveis:</strong> "
                f"a média das 5 vendas reais mais próximas é <strong>${avg_comp_price:,.0f}</strong> "
                f"({(avg_comp_price - valuation['predicted_price']) / valuation['predicted_price'] * 100:+.1f}% em relação à estimativa do modelo).</div>",
                unsafe_allow_html=True,
            )

        with sub_whatif:
            st.markdown(
                "<div class='section-caption'>"
                "Simulação contrafactual executada no modelo completo (XGBoost) para estimar o retorno potencial "
                "de reformas e upgrades aplicados sobre a configuração atual."
                "</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_what_if_chart(what_if_df),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            what_if_display = what_if_df.copy()
            what_if_display["Impacto (USD)"] = what_if_display["Impacto (USD)"].map(
                lambda v: f"+${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}"
            )
            what_if_display["Impacto (%)"] = what_if_display["Impacto (%)"].map(
                lambda p: f"{p:+.2f}%"
            )
            st.dataframe(
                what_if_display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Novo Preço (USD)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Impacto (USD)": st.column_config.TextColumn(alignment="right"),
                    "Impacto (%)": st.column_config.TextColumn(alignment="right"),
                },
            )

        with sub_ab:
            if "pinned_prop_a" not in st.session_state:
                st.markdown(
                    "<div class='method-note'><strong>Compare dois imóveis lado a lado:</strong> "
                    "fixe a simulação atual como <strong>Imóvel A (referência)</strong> ou compare "
                    "diretamente contra a residência familiar padrão para visualizar quais fatores "
                    "SHAP explicam a diferença de preço entre ambos.</div>",
                    unsafe_allow_html=True,
                )
                ab_cta1, ab_cta2 = st.columns(2, gap="small")
                with ab_cta1:
                    if st.button(
                        "Fixar imóvel atual como A",
                        key="btn_ab_pin_here",
                        width="stretch",
                    ):
                        st.session_state["pinned_prop_a"] = prop
                        st.rerun()
                with ab_cta2:
                    if st.button(
                        "Usar Residência Familiar como A",
                        key="btn_ab_pin_familiar",
                        width="stretch",
                    ):
                        fam = PROPERTY_PRESETS["familiar"]
                        st.session_state["pinned_prop_a"] = PropertyInput(
                            **{k: v for k, v in fam.items() if k not in ("label", "subtitle")}
                        )
                        st.rerun()
            else:
                prop_a = st.session_state["pinned_prop_a"]
                val_a = predict_valuation(prop_a, bundle)
                shap_a = explain_prediction_shap(
                    val_a["input_df"], bundle, val_a["predicted_price"], top_n=8
                )
                comp = compare_properties(
                    prop_a, val_a, shap_a, prop, valuation, shap_result, unit=unit, top_n=8
                )
                nb_a_label = NEIGHBORHOOD_NAMES.get(prop_a.neighborhood, prop_a.neighborhood)

                st.markdown(
                    render_ab_comparison_cards(comp, nb_a_label, nb_label, unit=unit),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='section-caption'>Decomposição SHAP da diferença de valor entre Imóvel A (referência) e Imóvel B (atual):</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    make_ab_delta_chart(comp),
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )
                st.dataframe(
                    comp["spec_comparison"][
                        ["Atributo", "Imóvel A (Referência)", "Imóvel B (Atual)", "Alterado"]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Alterado": st.column_config.CheckboxColumn("Alterado", disabled=True),
                    },
                )

        # 4. Export actions + latency caption
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        exp_c1, exp_c2, exp_c3 = st.columns([1.2, 1.2, 1.6])
        report_md = build_appraisal_report_markdown(
            prop, valuation, shap_result, comps_df, what_if_df, unit=unit
        )
        export_json = json.dumps(
            {
                "property": property_to_dict(prop),
                "valuation": {
                    k: v for k, v in valuation.items() if k != "input_df"
                },
                "top_shap": shap_result["top_factors"].to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        )
        with exp_c1:
            st.download_button(
                "Baixar laudo completo (.md)",
                data=report_md,
                file_name=f"laudo_ames_{prop.neighborhood.lower()}.md",
                mime="text/markdown",
                width="stretch",
            )
        with exp_c2:
            st.download_button(
                "Exportar simulação (.json)",
                data=export_json,
                file_name=f"simulacao_ames_{prop.neighborhood.lower()}.json",
                mime="application/json",
                width="stretch",
            )
        with exp_c3:
            st.caption(
                f"Inferência + CQR + SHAP + Comps + What-If em {elapsed_ms:.0f} ms · "
                f"Referência histórica Ames (2006–2010, USD)."
            )


# =============================================================================
# TAB 2 — EXPLORADOR DE MERCADO
# =============================================================================
with tab_market:
    ref_df = bundle.reference_df
    nb_stats = ref_df.groupby("Neighborhood")[TARGET].median()
    top_nb_code = str(nb_stats.idxmax())
    low_nb_code = str(nb_stats.idxmin())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mediana geral (Ames)", f"${ref_df[TARGET].median():,.0f}")
    m2.metric(
        "Faixa central (P25–P75)",
        f"${ref_df[TARGET].quantile(0.25)/1000:.0f}k – ${ref_df[TARGET].quantile(0.75)/1000:.0f}k",
    )
    m3.metric(
        "Bairro mais valorizado",
        NEIGHBORHOOD_NAMES.get(top_nb_code, top_nb_code),
        f"Mediana ${nb_stats.max():,.0f}",
        delta_color="off",
    )
    m4.metric(
        "Bairro mais acessível",
        NEIGHBORHOOD_NAMES.get(low_nb_code, low_nb_code),
        f"Mediana ${nb_stats.min():,.0f}",
        delta_color="off",
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    mk_left, mk_right = st.columns([1.1, 1.15], gap="large")

    with mk_left:
        with st.container(border=True):
            st.markdown(
                f"<div class='section-heading'>Ranking de bairros — destaque para {nb_label}</div>"
                "<div class='section-caption'>Compare a mediana de preço total ou o valor por unidade de área em todos os 28 bairros de Ames.</div>",
                unsafe_allow_html=True,
            )
            metric_mode = st.radio(
                "Métrica do ranking",
                options=["median_price", "unit_price"],
                format_func=lambda m: (
                    "Preço mediano do imóvel (USD)"
                    if m == "median_price"
                    else f"Valor mediano por área útil (USD/{unit})"
                ),
                horizontal=True,
                label_visibility="collapsed",
            )
            st.plotly_chart(
                make_market_neighborhood_chart(
                    ref_df, selected_nb=prop.neighborhood, metric_mode=metric_mode, unit=unit
                ),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

    with mk_right:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Mapa de preço × área útil</div>"
                "<div class='section-caption'>Todas as vendas históricas coloridas pela qualidade construtiva, marcando onde seu imóvel simulado se posiciona.</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_market_scatter_chart(
                    ref_df,
                    prop_area_display=float(liv_area_disp),
                    predicted_price=valuation["predicted_price"],
                    unit=unit,
                ),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

        with st.container(border=True):
            st.markdown(
                f"<div class='section-heading'>Resumo estatístico de {nb_label}</div>",
                unsafe_allow_html=True,
            )
            nb_df = ref_df[ref_df["Neighborhood"] == prop.neighborhood]
            nb_area_vals = (
                nb_df["Gr Liv Area"].map(sqft_to_sqm) if unit == "m²" else nb_df["Gr Liv Area"]
            )
            s1, s2, s3 = st.columns(3)
            s1.metric("Vendas no bairro", f"{len(nb_df)}")
            s2.metric("Qualidade mediana", f"{nb_df['Overall Qual'].median():.1f} / 10")
            s3.metric(f"Área útil mediana ({unit})", f"{nb_area_vals.median():,.0f} {unit}")


# =============================================================================
# TAB 3 — ENGENHARIA E MODELO (MODEL CARD & DIAGNOSTICS)
# =============================================================================
with tab_eng:
    h_prod = bundle.metadata["production_model"]["metrics_holdout"]
    cqr_meta = bundle.metadata["conformal_intervals"]
    st.markdown(
        f"<div class='method-note' style='margin-top:0; margin-bottom:1rem;'>"
        f"<strong>Resumo executivo de desempenho (para leitura rápida):</strong> "
        f"em 586 vendas reais nunca vistas durante o treino, o modelo acertou o preço com erro médio de "
        f"<strong>${h_prod['MAE']:,.0f}</strong> (ou <strong>{h_prod['MAPE']:.1f}%</strong>, explicando "
        f"<strong>{h_prod['R2']*100:.1f}%</strong> da variação dos preços). A faixa P10–P90 conteve o preço "
        f"real de venda em <strong>{cqr_meta['empirical_coverage_holdout_pct']:.1f}%</strong> dos casos (meta: 80%)."
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(render_model_kpi_grid(bundle.metadata), unsafe_allow_html=True)

    # Multi-model Benchmark Table
    with st.container(border=True):
        st.markdown(
            "<div class='section-heading'>Benchmark comparativo (Validação Cruzada 5-Fold + Holdout 20%)</div>"
            "<div class='section-caption'>Todos os modelos foram avaliados exatamente nos mesmos splits estratificados por decis de preço, na escala original em dólares após inversão expm1.</div>",
            unsafe_allow_html=True,
        )
        bench_rows = []
        for b in bundle.metadata["benchmarks"]:
            cv = b["cv"]
            ho = b["holdout"]
            bench_rows.append(
                {
                    "Modelo": f"{b['name']} ★" if b["is_production"] else b["name"],
                    "CV MAE (média)": cv["CV_MAE_mean"],
                    "CV MAE (±dp)": cv["CV_MAE_std"],
                    "CV R²": cv["CV_R2_mean"],
                    "Holdout MAE": ho["MAE"],
                    "Holdout RMSE": ho["RMSE"],
                    "Holdout MAPE (%)": ho["MAPE"],
                    "Holdout RMSLE": ho["RMSLE"],
                    "Holdout R²": ho["R2"],
                }
            )
        st.dataframe(
            pd.DataFrame(bench_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "CV MAE (média)": st.column_config.NumberColumn(format="$%,.0f"),
                "CV MAE (±dp)": st.column_config.NumberColumn(format="±$%,.0f"),
                "CV R²": st.column_config.NumberColumn(format="%.4f"),
                "Holdout MAE": st.column_config.NumberColumn(format="$%,.0f"),
                "Holdout RMSE": st.column_config.NumberColumn(format="$%,.0f"),
                "Holdout MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Holdout RMSLE": st.column_config.NumberColumn(format="%.4f"),
                "Holdout R²": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    # Slice Evaluation (Error Analysis by Segment)
    if "slice_evaluation" in bundle.metadata:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Análise de erro por segmento (Slice Evaluation)</div>"
                "<div class='section-caption'>Auditoria do erro relativo (MAPE) e da calibração P10–P90 em subgrupos do holdout, expondo onde o modelo tem maior precisão e onde a dispersão aumenta.</div>",
                unsafe_allow_html=True,
            )
            slice_key = st.radio(
                "Dimensão de segmentação",
                options=["by_price_tier", "by_era", "by_quality_band"],
                format_func=lambda k: {
                    "by_price_tier": "Por faixa de preço",
                    "by_era": "Por era construtiva",
                    "by_quality_band": "Por banda de qualidade",
                }[k],
                horizontal=True,
                label_visibility="collapsed",
            )
            slices_data = bundle.metadata["slice_evaluation"][slice_key]
            sl_c1, sl_c2 = st.columns([1.15, 1.15], gap="large")
            with sl_c1:
                st.plotly_chart(
                    make_slice_evaluation_chart(
                        slices_data,
                        target_coverage=bundle.metadata["conformal_intervals"][
                            "target_coverage_pct"
                        ],
                    ),
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )
            with sl_c2:
                sl_df = pd.DataFrame(slices_data)[
                    ["segment", "count", "MAE", "MedianAE", "MAPE", "coverage_pct"]
                ]
                sl_df.columns = [
                    "Segmento",
                    "N",
                    "MAE",
                    "Med. |Erro|",
                    "MAPE",
                    "Cobert. (%)",
                ]
                st.dataframe(
                    sl_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "MAE": st.column_config.NumberColumn(format="$%,.0f"),
                        "Med. |Erro|": st.column_config.NumberColumn(format="$%,.0f"),
                        "MAPE": st.column_config.NumberColumn(format="%.2f%%"),
                        "Cobert. (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )

    # Diagnostic Charts (Actual vs Predicted + Residuals)
    d_col1, d_col2 = st.columns(2, gap="large")
    with d_col1:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Real vs. Previsto e cobertura P10–P90 (Holdout)</div>"
                "<div class='section-caption'>Cada ponto representa um imóvel não visto no treino; marcações em vermelho indicam observações fora da faixa calibrada de 80%.</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_actual_vs_predicted_chart(bundle.holdout_eval),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
    with d_col2:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Distribuição dos erros percentuais (Holdout)</div>"
                "<div class='section-caption'>Resíduos centrados em 0% confirmam ausência de viés sistemático de super ou subestimação.</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_residuals_chart(bundle.holdout_eval),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

    # Global SHAP + Model Card Notes
    g_col1, g_col2 = st.columns([1.25, 1.0], gap="large")
    with g_col1:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Importância global das variáveis (SHAP agrupado)</div>"
                "<div class='section-caption'>Média do impacto absoluto no conjunto de teste (variáveis categóricas one-hot consolidadas por atributo original).</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_global_shap_chart(bundle.metadata["global_shap"]),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

    with g_col2:
        ds = bundle.metadata["dataset"]
        cqr = bundle.metadata["conformal_intervals"]
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Model Card e decisões de engenharia</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
- **Dataset:** {ds['name']} ({ds['total_rows']:,} vendas válidas de {ds['sale_year_min']}–{ds['sale_year_max']}; {ds['domain_scope_excluded']} vendas parciais não-residenciais com área > 4.000 ft² excluídas estritamente por regra de domínio nas features, conforme De Cock, 2011).
- **Prevenção de vazamento (leakage):** imputação por mediana de bairro (`GroupMedianImputer`), codificação ordinal de qualidade (`OrdinalQualityEncoder`), mediana/moda e one-hot encoding ajustados exclusivamente dentro de `Pipeline` / `ColumnTransformer` por fold.
- **Target logarítmico:** treino em `log1p(SalePrice)` estabiliza heterocedasticidade entre imóveis populares e alto padrão; retorno via `expm1`.
- **Incerteza calibrada (CQR):** dois modelos quantílicos (`P10` e `P90` com `reg:quantileerror`) calibrados via Conformalized Quantile Regression out-of-fold (`margem = {cqr['conformal_margin_log']:.4f}` em log), atingindo **{cqr['empirical_coverage_holdout_pct']:.1f}%** de cobertura empírica no holdout (alvo: {cqr['target_coverage_pct']:.0f}%).
- **Coerência na inferência:** variáveis secundárias não preenchidas no formulário são sintetizadas a partir de imóveis pares do mesmo bairro e faixa de qualidade, mantendo consistência física entre áreas de pavimentos, porão, garagem, lareiras e datas de construção/reforma.
- **Limitações explícitas:** os preços refletem o mercado residencial de Ames (Iowa, EUA) entre 2006 e 2010 em dólares americanos (USD) e não devem ser usados para avaliação comercial direta em outros mercados ou períodos sem retreinamento.
"""
            )
