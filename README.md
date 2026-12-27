# SensingBee v2

**Uncertainty-aware spatial interpolation of urban IoT sensor networks with Machine Learning, Geostatistics, and Geohunter KDE geographic density layers.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#requisitos)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.md)

SensingBee transforma leituras esparsas de sensores urbanos (como qualidade do ar e microclima do [Newcastle Urban Observatory](https://newcastle.urbanobservatory.ac.uk/)) em **superfícies contínuas com incerteza calibrada**, **avaliação espacial sem vazamento de dados (*zero data leakage*)**, **teste de controle de mapa falso (*spatial placebo*)** para camadas geográficas do OpenStreetMap, e **recomendações de onde instalar novos sensores**.

![SensingBee 3D Unified Grid Stack](docs/images/pipeline_3d_layers.png)

> **Guia Técnico Ilustrado (com diagramas e visões 3D):** leia [`docs/GUIDE.md`](docs/GUIDE.md) para entender em detalhes a metodologia, a formulação de densidade KDE em pontos/km², o teste de mapa falso, o protocolo anti-leakage e o cálculo de incerteza/AoA.

---

## Principais Recursos

- **Projeção métrica automática (UTM):** converte automaticamente coordenadas `EPSG:4326` para a zona UTM local em metros antes de calcular distâncias, grids, variogramas ou kernels.
- **5 modelos espaciais unificados:** `IDW`, `Ordinary Kriging` (variograma empírico + ajuste esférico/exponencial), `RFSI` (*Random Forest Spatial Interpolation*), `HistGradientBoosting` e **`Regression-Kriging`** (tendência ML + Krigagem nos resíduos).
- **Motor Geohunter KDE (`sensingbee.kde`):**
  - Intensidade KDE real em **pontos/km²** (vetorizada com `cKDTree`, não normalizada para soma 1);
  - **Margem de borda obrigatória** (`margin_m >= 3.5 × h_max`) nos POIs do OpenStreetMap;
  - **Nested Spatial CV** para selecionar a largura do kernel ($h \in \{100, 300, 1000\}$ m) estritamente nos sensores de treino;
  - **Controle de Mapa Falso (*Spatial Placebo*)** (`rotate_shift` e `toroidal_shift`) comparando `Sem geografia` vs. `Contagem por célula` vs. `KDE real (pts/km²)` vs. `Mapa Falso`.
- **Validação rigorosa anti-leakage:** `Leave-One-Sensor-Out (LOSO)` e `Spatial Block CV` (com ablação automática contra `Random K-Fold` e cálculo de **Moran's I** nos resíduos).
- **Incerteza calibrada & Expansão de rede:** intervalos de predição por *Split Conformal Prediction*, máscara de *Area of Applicability (AoA)* e recomendação gulosa de novos pontos para sensores.
- **Interface Web Científica (UI Interativa):** dashboard 100% offline (FastAPI + HTML5 Canvas) para subir dados, auditar qualidade, explorar mapas interativos e exportar GeoJSON para QGIS.

---

## Passo a Passo: Como Rodar a UI Interativa Localmente

### 1. Pré-requisitos
- **Python 3.11+** (recomendado ambiente Conda ou `venv`).
- Git (para clonar o repositório).

### 2. Clonar o repositório e trocar para o branch `refactor/v2-core-and-ui`

```bash
git clone https://github.com/adaj/sensingbee.git
cd sensingbee
git checkout refactor/v2-core-and-ui
```

### 3. Criar ambiente e instalar as dependências

Com `venv` + `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[ui,osm,dev]"
```

> **Se você já tem Conda com `numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `scikit-learn`, `pydantic`, `fastapi` e `uvicorn` instalados**, nem precisa reinstalar nada — pode rodar direto usando `PYTHONPATH=src` (passo 4B abaixo).

### 4. Iniciar o servidor da UI

**Opção 4A — Se instalou via `pip install -e ".[ui]"`:**
```bash
sensingbee-ui
```

**Opção 4B — Rodando direto do código-fonte (sem precisar instalar o pacote):**
```bash
PYTHONPATH=src python3 -m sensingbee.api.app
```

*(Para mudar a porta ou host: `SENSINGBEE_HOST=127.0.0.1 SENSINGBEE_PORT=8080 PYTHONPATH=src python3 -m sensingbee.api.app`.)*

### 5. Abrir no navegador e explorar a interface

Acesse **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.

Ao abrir, a UI já carrega automaticamente o benchmark de **Newcastle upon Tyne** (`newcastle-demo`, 38 sensores, `EPSG:32630`) e executa a primeira interpolação. A partir daí, você pode:

1. **Inspecionar a Qualidade dos Dados (barra lateral esquerda → *Data Diagnostics*):**
   - Conferir número de sensores, CRS métrico automático (`EPSG:32630`), espaçamento mediano entre sensores, leituras suspeitas e outliers detectados.
2. **Subir seus próprios dados (botão *Upload Dataset* no topo):**
   - Aceita `samples.csv` (colunas `Variable, Sensor Name, Timestamp, Value`), `sensors.csv` (ou `sensors.geojson`) e opcionalmente `city.geojson` (se omitido, gera automaticamente o polígono de contorno com margem).
3. **Configurar o Experimento (barra lateral esquerda → *Experiment Configuration*):**
   - Escolher variável (`NO2`, `PM2.5`, `Temperature`, `Humidity`), modelos (`IDW`, `Ordinary Kriging`, `RFSI`, `HistGB`, `Regression-Kriging`), estratégia de CV (`LOSO`, `Spatial Block`, `Random K-Fold`) e resolução do grid em metros.
   - Na seção **Geohunter Geography & KDE**, alternar entre `KDE Density (points/km²)`, `Cell Count (sjoin)`, `Fake Map Control (Placebo)` e `No Geography`, definir os *bandwidths* candidatos (ex.: `100, 300, 1000` m) e manter ligado **Nested Spatial CV** e **Run Geo Ablation**.
   - Ativar opcionalmente **Sparsity Stress-Test** (simula remoção progressiva de sensores: 100% → 75% → 50% → 25%).
4. **Explorar o Mapa Interativo (painel central):**
   - Usar a rodinha do mouse para **zoom**, arrastar para **pan** e passar o cursor sobre qualquer célula ou sensor para ver predição, IC 90%, AoA e densidade KDE exata.
   - Alternar entre as 4 camadas principais:
     - **Predicted Surface** (superfície interpolada)
     - **Uncertainty Width (CI)** (largura do intervalo conformal)
     - **Area of Applicability (AoA)** (hachura regiões marginais não confiáveis)
     - **KDE Density (pts/km²)** (densidade geográfica de cada categoria OSM no mesmo grid)
   - Ligar/desligar sobreposições de **Sensores**, **Máscara AoA**, **Novos Sensores Recomendados (#1–#5)** e **Polígono da Cidade**.
5. **Analisar Resultados Científicos (abas abaixo do mapa):**
   - **Model Benchmark:** RMSE, MAE, $R^2$, viés, Moran's I dos resíduos, PICP, MPIW e alerta automático comparando **Spatial CV vs. Random K-Fold (Data Leakage)**.
   - **Geo Ablation (Geohunter Control):** veredito visual verificando se o **KDE real** superou tanto **Sem Geografia** quanto o **Mapa Falso (Placebo)** (com média ± desvio-padrão das réplicas).
   - **Feature Importance**, **Sparsity Curve** e **Sensor Placement** (clicar numa linha destaca o ponto recomendado no mapa).
6. **Exportar Resultados (botões no cabeçalho):**
   - **Export GeoJSON:** baixa um `FeatureCollection` RFC 7946 contendo células do grid (predição, incerteza, AoA e `kde_<cat>_km2`), sensores e locais sugeridos — pronto para abrir no **QGIS**.
   - **Export JSON / Spec:** salva o resultado completo + especificação reproduzível do experimento.

---

## Publicar o Dashboard no GitHub Pages (`https://adaj.github.io/sensingbee/`)

O dashboard funciona em **Modo Híbrido**:
- **No GitHub Pages (estático, grátis e instantâneo):** carrega automaticamente um pacote pré-computado de Newcastle (`NO2`, `PM2.5`, `Temperature`, `Humidity` × `Spatial Block` / `LOSO` × `KDE` / `Cell Count` / `Fake Map` / `No Geography`) com mapa interativo, camadas KDE/Incerteza/AoA, ablação de mapa falso e exportação GeoJSON no navegador.
- **Conexão opcional a um backend ao vivo:** basta clicar no botão **`Static Demo`** no topo do dashboard e informar a URL de um servidor FastAPI local (`http://127.0.0.1:8000`) ou hospedado (ex.: Hugging Face Spaces) para liberar upload de CSVs próprios e re-treino sob demanda.

### Como habilitar no próprio repositório `adaj/sensingbee` (3 cliques)
O GitHub serve automaticamente qualquer *Project Site* habilitado em `adaj/sensingbee` na URL **`https://adaj.github.io/sensingbee/`** — **sem precisar copiar arquivos para `adaj/adaj.github.io`**:

1. Abra **[https://github.com/adaj/sensingbee/settings/pages](https://github.com/adaj/sensingbee/settings/pages)**.
2. Em **Build and deployment → Source**, selecione **`GitHub Actions`**.
3. O workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) já está pronto!
   - Se quiser publicar **antes de fazer merge em `master`**, vá em **Settings → Environments → `github-pages` → Deployment branches and tags** e adicione `refactor/v2-core-and-ui` (ou selecione *All branches*), depois rode o workflow em **Actions → Deploy SensingBee Dashboard to GitHub Pages → Run workflow**.
   - Após o merge em `master`, todo `git push` atualiza `https://adaj.github.io/sensingbee/` automaticamente.

Para gerar e testar o bundle estático localmente antes de subir:
```bash
PYTHONPATH=src python3 scripts/build_static_site.py --out site
python3 -m http.server 8080 --directory site
# Abra http://127.0.0.1:8080 (iniciará em modo "Static Demo")
```

---

## Jupyter Notebook: Ingestão Real (UO API + OpenStreetMap) e `GeoDataFrame` Unificado

Para baixar dados reais da **API do Newcastle Urban Observatory** + **POIs do OpenStreetMap** com margem de borda e inspecionar o **`GeoDataFrame` unificado** (mesmas células do grid contendo variáveis de sensores interpoladas + densidades KDE em pontos/km²):

```bash
jupyter notebook notebooks/01_newcastle_uo_osm_ingestion.ipynb
```

Veja o notebook em [`notebooks/01_newcastle_uo_osm_ingestion.ipynb`](notebooks/01_newcastle_uo_osm_ingestion.ipynb) — ele inclui cache local em `data/newcastle_real/`, fallback automático se estiver offline e exportação em `.gpkg` e `.geojson`.

---

## Experimentos Reprodutíveis & Testes

```bash
# Rodar toda a suíte de testes (55 testes: anti-leakage por perturbação, KDE pts/km², mapa falso, CRS, API & UI)
PYTHONPATH=src pytest -v

# Executar estudo completo de Newcastle (RQ1 Geo Ablation, RQ2 Sparsity, RQ3 Leakage) gerando CSVs e tabelas LaTeX
PYTHONPATH=src python3 scripts/run_newcastle_study.py --out outputs/newcastle_study
```

---

## Estrutura do Repositório

```text
sensingbee/
├── pyproject.toml
├── README.md
├── docs/
│   ├── GUIDE.md                       # Guia ilustrado completo (diagramas + visões 3D)
│   ├── architecture_contract.md       # Contratos técnicos Core / API / UI / QA
│   └── images/                        # Ilustrações 3D geradas a partir do pipeline
├── notebooks/
│   └── 01_newcastle_uo_osm_ingestion.ipynb  # Ingestão UO API + OSM + GeoDataFrame unificado
├── scripts/
│   ├── run_newcastle_study.py         # Runner reproduzível das RQs (JSON/CSV/LaTeX)
│   └── generate_guide_figures.py      # Gerador das ilustrações 3D
├── src/sensingbee/
│   ├── schemas.py                     # Contratos Pydantic compartilhados
│   ├── geo.py                         # Auto-UTM e grid métrico
│   ├── kde.py                         # Motor Geohunter KDE (pts/km²), margem de borda & Mapa Falso
│   ├── dataset.py                     # SensorDataset, QA, loaders UO/CSV/GeoJSON e demo Newcastle
│   ├── features.py                    # cKDTree vetorizado anti-leakage (IDW, kNN, RFSI, cross-sensor)
│   ├── models.py                      # IDW, Ordinary Kriging, RFSI, HistGB, Regression-Kriging
│   ├── uncertainty.py                 # Split Conformal Prediction & Area of Applicability (AoA)
│   ├── evaluation.py                  # LOSO, SpatialBlockCV, Nested CV, Geo Ablation, Sparsity, Moran's I
│   ├── placement.py                   # Recomendação de novos sensores guiada por incerteza
│   ├── pipeline.py                    # Orquestração de experimentos reproduzíveis
│   ├── api/                           # Backend FastAPI + exportação GeoJSON
│   └── ui/static/                     # Dashboard web interativo (100% offline)
└── tests/                             # 55 testes científicos e E2E (pytest)
```

---

## Referências & Licença

- **Geohunter:** Araujo, A., Valle, J. M., & Cacho, N. (2020). *Geographic Feature Engineering with Points-of-Interest from OpenStreetMap*. KDIR 2020, pp. 116–123.
- **Autor:** [Adelson de Araujo](https://adaj.github.io) · Licença MIT ([LICENSE.md](LICENSE.md)).
