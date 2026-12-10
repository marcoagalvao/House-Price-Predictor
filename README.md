<div align="center">

# Ames Valuation Studio

### Avaliação Automatizada de Imóveis com XGBoost, Calibração Conformal (P10–P90) e Explicabilidade SHAP

[![CI — Lint & Tests](https://github.com/marcoagalvao/House-Price-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/marcoagalvao/House-Price-Predictor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-0B5D6B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit Online](https://img.shields.io/badge/Streamlit-Abrir%20App%20Online-0B5D6B?style=flat-square&logo=streamlit&logoColor=white)](https://house-price-predictor-marcoagalvao.streamlit.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-157A5C?style=flat-square&logo=fastapi&logoColor=white)](#api-rest-fastapi)
[![Tests](https://img.shields.io/badge/Pytest-24%20Passed-157A5C?style=flat-square&logo=pytest&logoColor=white)](tests/)

**[Acessar aplicação ao vivo no Streamlit Cloud →](https://house-price-predictor-marcoagalvao.streamlit.app/)** &nbsp;·&nbsp; **[Explorar EDA e Auditoria de Erros (Notebook) →](imoveis-price-predictor/notebooks/01_eda.ipynb)**

<br>

![Demonstração interativa do Ames Valuation Studio](docs/assets/demo.gif)

</div>

---

## Resumo em 30 segundos (para recrutadores e avaliadores)

| Dimensão | O que este projeto demonstra na prática |
| --- | --- |
| **Problema de negócio** | Estimar o preço justo de venda residencial (*Automated Valuation Model — AVM*) com transparência sobre **por que** o imóvel vale aquele valor e qual a **faixa realista de negociação**. |
| **Modelagem & Incerteza** | **XGBoost Regressor** em escala `log1p` superando baselines em 5-Fold CV (`MAE $12,328`) e Holdout (`MAE $12,252`, `MAPE 7.57%`, `R² 0.9355`), combinado a **Conformalized Quantile Regression (P10–P90)** com **79,7% de cobertura empírica** no holdout (alvo: 80%). |
| **Explicabilidade & Confiabilidade** | **SHAP Waterfall** agrupado por variável original e reconciliado exatamente em dólares, **Slice Evaluation** por faixa de preço/era/qualidade e **detector Out-of-Distribution (OOD)** baseado nos quantis `P01–P99` do treino. |
| **Produto & Engenharia (MLOps)** | Interface web intuitiva em **Streamlit** (guia rápido, leitura em linguagem natural, alternância `m² ↔ ft²`, imóveis comparáveis reais, simulador *What-If*, comparador **A vs. B** e exportação de laudo), **API REST em FastAPI**, **24 testes automatizados (`pytest`)**, **Ruff**, **GitHub Actions CI** e **Dockerfile**. |

---

## Arquitetura End-to-End

```mermaid
flowchart LR
    A["Ames Housing CSV<br/>(2.930 vendas)"] --> B["Filtro de Escopo<br/>(apenas features, zero leakage)"]
    B --> C["Limpeza Estrutural<br/>+ 12 Features de Domínio"]
    C --> D["Pipeline Leak-Free<br/>GroupMedianImputer<br/>OrdinalQualityEncoder + OHE"]
    D --> E["XGBoost Ponto Central<br/>(log1p → expm1)"]
    D --> F["XGBoost Quantílico<br/>P10 / P90 + CQR Out-of-Fold"]
    E --> G["SHAP TreeExplainer<br/>(agrupado e reconciliado em $)"]
    E & F & G --> H["Motor de Inferência Coerente<br/>src/inference.py + Metadata JSON"]
    H --> I["Streamlit Valuation Studio<br/>(Avaliador · Mercado · Model Card)"]
    H --> J["FastAPI REST Service<br/>(/predict · /what-if · /docs)"]
```

---

## Tour Visual da Aplicação

### 1. Avaliador em tempo real, leitura rápida e ponte SHAP (Waterfall)
Perfis prontos em 1 clique, alternância automática `m² ↔ ft²`, explicação em linguagem natural para usuários não técnicos e gráfico Waterfall reconciliado exatamente em dólares da base de mercado até a estimativa final.

![Avaliador principal](docs/assets/01_avaliador_shap.png)

![Faixa calibrada P10-P90 e Waterfall SHAP](docs/assets/01b_shap_waterfall.png)

### 2. Comparador lado a lado (Imóvel A vs. Imóvel B)
Fixe qualquer imóvel como referência e visualize exatamente quais atributos explicam a diferença de preço entre dois imóveis.

![Comparador A vs B](docs/assets/02_comparador_ab.png)

### 3. Explorador de Mercado (28 bairros + posição do imóvel simulado)
Compare mediana de preço ou valor por `m²`/`ft²` nos 28 bairros de Ames e enxergue onde o imóvel simulado se posiciona frente às 2.927 transações históricas.

![Explorador de Mercado](docs/assets/03_explorador_mercado.png)

### 4. Engenharia, Benchmark Multi-Modelo e Slice Evaluation
Model Card transparente gerado 100% a partir dos artefatos de treino (`model_metadata.json` e `holdout_eval.json`), sem nenhuma métrica hardcoded na interface.

![Model Card e Benchmark](docs/assets/04_engenharia_modelo.png)

![Slice Evaluation e Diagnósticos de Holdout](docs/assets/05_slice_diagnosticos.png)

---

## Resultados e Auditoria de Desempenho

Todos os modelos foram treinados em `log1p(SalePrice)` e avaliados na **escala original em dólares** sobre o mesmo split estratificado 80/20 por decis de preço (`2.341` treino / `586` holdout intocado):

| Modelo | CV MAE (5-Fold) | CV R² | Holdout MAE | Holdout RMSE | Holdout MAPE | Holdout R² |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Mediana) | \$56,347 ± \$630 | -0.0676 | \$55,087 | \$79,900 | 32.49% | -0.0689 |
| HistGradientBoosting (Log) | \$13,386 ± \$432 | 0.9313 | \$13,646 | \$21,794 | 8.39% | 0.9205 |
| Ridge Regression (Log) | \$13,030 ± \$673 | 0.9425 | \$12,534 | **\$18,626** | 7.98% | **0.9419** |
| **XGBoost Otimizado (Log) ★** | **\$12,328 ± \$665** | 0.9421 | **\$12,252** | \$19,629 | **7.57%** | 0.9355 |

- **Erro absoluto mediano (Holdout):** `\$7,953` &nbsp;|&nbsp; **RMSLE:** `0.1187`
- **Calibração Conformal (CQR P10–P90):** cobertura empírica real de **79,69%** no holdout (alvo `80,0%`), com meia-largura mediana de **±11,1%**.

### Análise de Erro por Segmento (*Slice Evaluation* — Holdout)

| Faixa de Preço | Imóveis (N) | MAE | Mediana \|Erro\| | MAPE | Cobertura P10–P90 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Econômico (< \$130k) | 147 | \$9,926 | \$7,223 | 11.93% | 71.4% |
| Intermediário (\$130k–\$220k) | 303 | \$9,524 | \$7,012 | **5.76%** | **84.5%** |
| Alto padrão (> \$220k) | 136 | \$20,844 | \$14,272 | **6.90%** | 77.9% |

> **Leitura crítica:** o modelo entrega erro relativo muito baixo nas faixas **Intermediária** (`5,76%`) e **Alto padrão** (`6,90%`). No segmento **Econômico (`< $130k`)**, imóveis antigos e vendas atípicas elevam a dispersão relativa (`11,93%`) — exatamente por isso a aplicação comunica faixas calibradas P10–P90 e alertas OOD em vez de prometer precisão pontual artificial.

---

## Principais Decisões Técnicas (Prevenção de Leakage e Coerência)

- **Filtro de escopo sem vazamento:** exclui apenas 3 vendas parciais não-residenciais (`Gr Liv Area > 4000` e `Sale Condition == 'Partial'`, documentadas por Dean De Cock, 2011) usando estritamente features de entrada, sem consultar `SalePrice`.
- **Nulos estruturais vs. reais:** trata todos os 15 atributos categóricos e 9 numéricos de ausência estrutural como `"NoFeature"` / `0`, enquanto `Lot Frontage` é imputada por mediana do bairro via `GroupMedianImputer` ajustado somente em cada fold de treino.
- **Hierarquia ordinal preservada:** `OrdinalQualityEncoder` codifica 17 escalas de qualidade/acabamento (`Ex > Gd > TA > Fa > Po > NoFeature`) mantendo a ordenação natural.
- **Inferência fisicamente consistente (`src/inference.py`):** atributos secundários não exibidos no formulário são inicializados por mediana/moda de imóveis pares (mesmo bairro e faixa de qualidade) e harmonizados entre pavimentos (`1st Flr SF + 2nd Flr SF == Gr Liv Area`), porão, garagem, lareiras e datas antes do cálculo das features derivadas.
- **SHAP exato e legível:** colunas *one-hot* são consolidadas na variável original e convertidas em dólares de forma aditiva reconciliada (`Base + Σ impactos == Preço Estimado`), sem jargões `num__` ou `cat__`.

---

## Estrutura do Repositório

```text
House-Price-Predictor/
├── .github/workflows/ci.yml            # CI automatizado no GitHub Actions (Ruff + Pytest)
├── .streamlit/config.toml              # Tema visual customizado
├── docs/assets/                        # GIF de demonstração e capturas em alta resolução
├── Dockerfile                          # Container opcional pronto para deploy em cloud
├── pyproject.toml                      # Configuração de Pytest e Ruff
├── requirements.txt                    # Dependências de produção (App + API)
├── requirements-dev.txt                # Dependências de testes e lint
├── tests/
│   ├── test_data.py                    # Limpeza, filtro de escopo, features e transformers
│   ├── test_inference.py               # Regressão de inferência, CQR, SHAP, OOD, A/B e What-If
│   ├── test_app.py                     # Presets, componentes HTML e 10 gráficos Plotly
│   └── test_api.py                     # Testes de integração dos endpoints FastAPI
└── imoveis-price-predictor/
    ├── api/main.py                     # API REST em FastAPI (/predict, /what-if, /model-info)
    ├── app/
    │   ├── streamlit_app.py            # Aplicação Streamlit (Avaliador, Mercado, Engenharia)
    │   ├── styles.py                   # Sistema de design (CSS + cards HTML)
    │   └── charts.py                   # Biblioteca de gráficos interativos Plotly
    ├── data/raw/train.csv              # Ames Housing Dataset (2.930 registros)
    ├── models/
    │   ├── xgb_final.pkl               # Pipeline principal XGBoost
    │   ├── xgb_q10.pkl / xgb_q90.pkl   # Pipelines quantílicos P10 e P90
    │   ├── model_metadata.json         # Métricas CV/Holdout, CQR, slices, OOD e SHAP global
    │   └── holdout_eval.json           # Predições de holdout para diagnósticos
    ├── notebooks/01_eda.ipynb          # EDA narrativa e auditoria de erros (executado)
    └── src/
        ├── config.py                   # Caminhos, constantes, presets e traduções PT-BR
        ├── data.py                     # Carregamento, limpeza estrutural e engenharia de features
        ├── transformers.py             # GroupMedianImputer, OrdinalQualityEncoder, QuantileClipper
        ├── train.py                    # Benchmark 5-Fold CV, treino XGBoost, CQR e exportação
        └── inference.py                # Motor de inferência, SHAP, OOD, Comps, A/B e What-If
```

---

## Como Executar Localmente

### 1. Ambiente virtual e dependências

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. Executar o app Streamlit

```bash
streamlit run imoveis-price-predictor/app/streamlit_app.py
```

### 3. API REST (FastAPI)

Inicie o microsserviço e explore a documentação interativa **Swagger** em `http://127.0.0.1:8000/docs`:

```bash
uvicorn api.main:app --app-dir imoveis-price-predictor --reload
```

Exemplo de chamada em `POST /predict`:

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

### 4. Testes, Lint, Retreino e Docker (opcional)

```bash
# Lint + 24 testes automatizados
ruff check imoveis-price-predictor/src imoveis-price-predictor/app imoveis-price-predictor/api tests
pytest

# Re-treinar todos os modelos e gerar artefatos/metadados
cd imoveis-price-predictor && python -m src.train

# Opcional: rodar em container Docker
docker build -t ames-valuation-studio .
docker run -p 8501:8501 ames-valuation-studio
```

---

## Limitações Conhecidas

- Os dados representam vendas residenciais históricas de **Ames, Iowa (EUA)** ocorridas entre **2006 e 2010**, em **dólares americanos (USD)**.
- O modelo não deve ser usado para avaliação comercial direta no mercado brasileiro ou em períodos macroeconômicos distintos sem retreinamento em dados locais atualizados.

---

## Autor

Desenvolvido por **Marco Galvão** — projeto completo de portfólio em Ciência de Dados, Machine Learning e Engenharia de Produto de Dados.
