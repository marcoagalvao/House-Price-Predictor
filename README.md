# Ames Valuation Studio — Predição Imobiliária, Calibração Conformal e Explicabilidade

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0B5D6B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Online-0B5D6B?style=flat-square&logo=streamlit&logoColor=white)](https://house-price-predictor-marcoagalvao.streamlit.app/)
[![XGBoost](https://img.shields.io/badge/XGBoost-CQR%20P10--P90-157A5C?style=flat-square)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP%20Waterfall-157A5C?style=flat-square)](https://shap.readthedocs.io/)

Aplicação end-to-end de **Ciência de Dados e Engenharia de Machine Learning** para avaliação automatizada de imóveis residenciais (*Automated Valuation Model — AVM*) baseada no **Ames Housing Dataset** (De Cock, 2011).

**App online:** [house-price-predictor-marcoagalvao.streamlit.app](https://house-price-predictor-marcoagalvao.streamlit.app/)

---

## Principais Recursos do Produto

- **Avaliação em tempo real com alternância Métrico (`m²`) ↔ Imperial (`ft²`):** conversão exata para `ft²` na camada de inferência, mantendo consistência física entre área útil, pavimentos, porão, garagem, lareiras e datas de construção/reforma.
- **Incerteza estatisticamente calibrada (P10–P90):** em vez de margens fixas arbitrárias, utiliza **Conformalized Quantile Regression (CQR)** com dois modelos quantílicos (`reg:quantileerror`) calibrados *out-of-fold*, atingindo **79,7% de cobertura empírica no holdout** (alvo: 80%).
- **Explicabilidade SHAP reconciliada em Waterfall:** contribuições *one-hot* são agregadas por atributo original e reconciliadas exatamente em dólares da base de mercado até a estimativa final, acompanhadas do efeito multiplicativo em `%`.
- **Busca de imóveis comparáveis reais (*Comps*):** recupera as 5 vendas históricas mais similares em Ames com pontuação de similaridade e desvio percentual frente à estimativa.
- **Simulador contrafactual de valorização (*What-If*):** estima o impacto financeiro de upgrades práticos (acabamento, ampliação, reforma de cozinha, garagem, modernização) diretamente no pipeline completo.
- **Explorador de mercado e Model Card técnico:** ranking interativo dos 28 bairros, mapa de dispersão com a posição do imóvel simulado, benchmark multi-modelo, diagnósticos de holdout e exportação de laudo em `.md` e `.json`.

---

## Resultados e Benchmark (5-Fold CV + Holdout 20%)

Avaliação na escala original de preço (`USD`, após inversão `expm1`) sobre 2.927 transações residenciais (split estratificado 80/20 por decis de `SalePrice`):

| Modelo | CV MAE (5-Fold) | CV R² | Holdout MAE | Holdout RMSE | Holdout MAPE | Holdout R² |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Mediana) | $56,347 ± $630 | -0.0676 | $55,087 | $79,900 | 32.49% | -0.0689 |
| HistGradientBoosting (Log) | $13,386 ± $432 | 0.9313 | $13,646 | $21,794 | 8.39% | 0.9205 |
| Ridge Regression (Log) | $13,030 ± $673 | 0.9425 | $12,534 | **$18,626** | 7.98% | **0.9419** |
| **XGBoost Otimizado (Log) ★** | **$12,328 ± $665** | 0.9421 | **$12,252** | $19,629 | **7.57%** | 0.9355 |

- **Erro absoluto mediano (Holdout):** `$7,953` | **RMSLE:** `0.1187`
- **Intervalos P10–P90 (CQR):** cobertura empírica de **79,69%** no holdout (alvo 80,0%) com meia-largura mediana de **±11,1%**.

> *Nota sobre escolha do modelo de produção:* o **XGBoost Otimizado** entrega o menor MAE tanto em validação cruzada (`$12,328`) quanto em holdout (`$12,252`), menor MAPE (`7.57%`) e permite explicabilidade local exata e sub-segundo via `TreeExplainer` (SHAP), além de integrar nativamente regressão quantílica para os intervalos CQR.

---

## Decisões de Engenharia e Prevenção de Leakage

1. **Filtro de escopo estritamente por features (zero target leakage):** exclusão de 3 vendas parciais não-residenciais (`Gr Liv Area > 4000` e `Sale Condition == 'Partial'`), conforme recomendação de Dean De Cock (2011), sem consultar `SalePrice`.
2. **Tratamento completo de nulos estruturais:** diferenciação entre ausências estruturais (sem porão, garagem, lareira ou piscina → `"NoFeature"` / `0`) e ausências reais (`Lot Frontage` imputada por mediana de bairro dentro de `GroupMedianImputer` ajustado exclusivamente no treino).
3. **Codificação ordinal dedicada (`OrdinalQualityEncoder`):** preserva a hierarquia natural de 17 atributos qualitativos (`Ex > Gd > TA > Fa > Po > NoFeature`) em vez de fragmentá-los em dummies sem ordem.
4. **Síntese coerente na inferência (`src/inference.py`):** atributos secundários não preenchidos pelo usuário são inicializados pela mediana/moda de imóveis pares (mesmo bairro e faixa de qualidade) e harmonizados fisicamente antes de gerar features derivadas (`TotalSF`, `HouseAge`, `TotalBath`).
5. **Reprodutibilidade e qualidade:** métricas do app são lidas dinamicamente de `models/model_metadata.json`, com cobertura de testes automatizados (`pytest`), lint (`ruff`), `Dockerfile` e pipeline de CI no GitHub Actions.

---

## Estrutura do Projeto

```text
House-Price-Predictor/
├── .github/workflows/ci.yml        # CI automatizado (Ruff + Pytest)
├── .streamlit/config.toml          # Tema customizado da aplicação
├── Dockerfile                      # Container pronto para produção
├── pyproject.toml                  # Configuração de Pytest e Ruff
├── requirements.txt                # Dependências enxutas de produção
├── requirements-dev.txt            # Dependências de desenvolvimento/testes
├── tests/
│   ├── test_data.py                # Testes de limpeza, features e transformers
│   └── test_inference.py           # Testes de consistência, CQR, SHAP, comps e what-if
└── imoveis-price-predictor/
    ├── app/
    │   ├── streamlit_app.py        # Interface principal (Avaliador, Mercado, Engenharia)
    │   ├── styles.py               # Sistema visual (CSS + componentes HTML)
    │   └── charts.py               # Gráficos interativos em Plotly
    ├── data/raw/train.csv          # Ames Housing Dataset (2.930 registros)
    ├── models/
    │   ├── xgb_final.pkl           # Pipeline principal XGBoost (ponto central)
    │   ├── xgb_q10.pkl             # Pipeline quantílico P10
    │   ├── xgb_q90.pkl             # Pipeline quantílico P90
    │   ├── model_metadata.json     # Benchmark CV/Holdout, CQR e SHAP global
    │   └── holdout_eval.json       # Diagnósticos do conjunto de teste
    ├── notebooks/01_eda.ipynb      # Análise exploratória inicial
    └── src/
        ├── config.py               # Caminhos, constantes e dicionários PT-BR
        ├── data.py                 # Carregamento, limpeza estrutural e features
        ├── transformers.py         # GroupMedianImputer, OrdinalQualityEncoder, QuantileClipper
        ├── train.py                # Benchmark CV, treino XGBoost, calibração CQR e exportação
        └── inference.py            # Motor de inferência, SHAP reconciliado, Comps e What-If
```

---

## Como Executar Localmente

### 1. Criar ambiente virtual e instalar dependências

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. Executar o aplicativo Streamlit

```bash
streamlit run imoveis-price-predictor/app/streamlit_app.py
```

### 3. Re-treinar os modelos e gerar artefatos (opcional)

```bash
cd imoveis-price-predictor
python -m src.train
```

### 4. Rodar testes e linter

```bash
ruff check imoveis-price-predictor/src imoveis-price-predictor/app tests
pytest
```

### 5. Executar via Docker

```bash
docker build -t ames-valuation-studio .
docker run -p 8501:8501 ames-valuation-studio
```

---

## Limitações Conhecidas

- Os dados representam transações residenciais reais de **Ames, Iowa (EUA)** ocorridas entre **2006 e 2010**, expressas em **dólares americanos (USD)**.
- O modelo não deve ser usado para precificação direta no mercado brasileiro ou em períodos macroeconômicos distintos sem retreinamento com dados locais atualizados.

---

## Autor

Desenvolvido por **Marco Galvão** como projeto de portfólio em Ciência de Dados e Engenharia de Machine Learning.
