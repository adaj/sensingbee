# SensingBee

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-adaj.github.io%2Fsensingbee-0f766e?style=for-the-badge)](https://adaj.github.io/sensingbee/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#passo-a-passo-como-usar-e-rodar-a-ui-interativa)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.md)

**Transforme leituras esparsas de sensores urbanos em mapas contínuos de qualidade do ar e microclima — com margem de erro calibrada, validação espacial sem vazamento de dados e recomendações de onde instalar novos sensores.** Usando dados abertos do OpenStreetMap e um teste automático de mapa deslocado (placebo), o SensingBee comprova quando o contexto da cidade realmente melhora as previsões em bairros sem sensores.

> **Experimente agora no navegador (sem instalar nada):** acesse o dashboard interativo em **[https://adaj.github.io/sensingbee/](https://adaj.github.io/sensingbee/)**.

![Como o SensingBee transforma poucos sensores em um mapa completo da cidade](docs/images/how_it_works_overview.png)

> **Guia Ilustrado Completo (com visões 3D e explicação passo a passo):** leia [`docs/GUIDE.md`](docs/GUIDE.md) para ver como as 4 camadas se alinham no grid da cidade, como funciona o teste do mapa deslocado (placebo), por que a validação aleatória engana e todos os detalhes matemáticos e técnicos.

---

## Como o SensingBee Funciona em 4 Passos

1. **Sensores esparsos na cidade:** parte de medições reais de redes IoT urbanas (como os 38 sensores de qualidade do ar e microclima do [Newcastle Urban Observatory](https://newcastle.urbanobservatory.ac.uk/)), projetando tudo automaticamente para coordenadas métricas em metros.
2. **Contexto contínuo do mapa urbano:** transforma vias e locais relevantes do OpenStreetMap (com margem externa além da borda da cidade) em mapas suaves de densidade urbana (pontos/km²) — e executa o **Teste do Mapa Deslocado (placebo)** para provar que o ganho vem da geografia real e não de memorização.
3. **Interpolação testada em bairros escondidos:** compara 5 modelos espaciais escondendo sensores e bairros inteiros durante o teste (zero vazamento de dados), combinando aprendizado de máquina e geoestatística.
4. **Confiança e expansão da rede:** calcula a faixa de confiança calibrada de 90%, destaca zonas onde o modelo está extrapolando (*Area of Applicability — AoA*) e sugere passo a passo os **5 melhores locais para novos sensores**.

---

## Principais Recursos

- **Projeção métrica automática (UTM):** converte coordenadas `EPSG:4326` para a zona UTM local em metros antes de gerar grids, distâncias, variogramas ou superfícies de densidade.
- **5 modelos espaciais unificados (`sensingbee.models`):** `IDW`, `Ordinary Kriging`, `RFSI` (*Random Forest Spatial Interpolation*), `HistGB Spatial` (*HistGradientBoosting*) e **`Regression Kriging`** (tendência de aprendizado de máquina + Krigagem nos resíduos).
- **Densidade urbana do OpenStreetMap + Teste de Placebo (`sensingbee.kde`):**
  - Intensidade contínua em **pontos/km²** com **margem externa obrigatória** além do limite da cidade;
  - Escolha automática do raio de suavização (`100 m`, `300 m`, `1000 m`) estritamente nos sensores de treino (*Nested Spatial CV*);
  - Comparação automática entre **densidade suave real**, **contagem simples por quadrado**, **mapa deslocado (placebo)** e **sem mapa** (em Newcastle, o mapa real reduz o erro em ~43% frente ao placebo).
- **Validação espacial anti-leakage (`sensingbee.evaluation`):** `Spatial Block CV` e `LOSO` (*Leave-One-Sensor-Out*) com comparação automática contra `Random K-Fold` e diagnóstico de correlação espacial nos resíduos (**Moran's I**).
- **Incerteza calibrada & expansão inteligente (`sensingbee.uncertainty`, `sensingbee.placement`):** intervalos conformais (*Split Conformal Prediction*), máscara de confiabilidade (*AoA*) e seleção gulosa dos próximos locais para sensores com espaçamento mínimo garantido.
- **Dashboard Web Map-First:** interface interativa 100% offline/estática no navegador ou conectada a backend local FastAPI, com exportação direta de GeoJSON para **QGIS**.

---

## Passo a Passo: Como Usar e Rodar a UI Interativa

Você pode explorar o SensingBee **instantaneamente no navegador** (sem instalar nada) ou **rodar o servidor local** para subir seus próprios arquivos CSV/GeoJSON e treinar modelos sob demanda.

### Opção A — Acesso Instantâneo no Navegador (Static Demo, zero instalação)

Abra **[https://adaj.github.io/sensingbee/](https://adaj.github.io/sensingbee/)**.

O dashboard abre imediatamente em modo **`Static Demo`** com cenários pré-computados de **Newcastle upon Tyne** (`NO2`, `PM2.5`, `Temperature`, `Humidity` × estratégias espaciais e testes de placebo), mantendo toda a exploração interativa do mapa, abas de relatório e exportação de GeoJSON funcionando direto no navegador.

### Opção B — Rodar Localmente (Live API com FastAPI)

**1. Pré-requisitos:** Python **3.11+** e Git.

**2. Clonar o repositório e instalar as dependências:**
```bash
git clone https://github.com/adaj/sensingbee.git
cd sensingbee

python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[ui,osm,dev]"
```

> **Já usa Conda?** Se o seu ambiente já possui `numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `scikit-learn`, `pydantic`, `fastapi` e `uvicorn`, você pode rodar direto do código-fonte com `PYTHONPATH=src` sem reinstalar nada.

**3. Iniciar o servidor local:**
```bash
# Se instalou via pip install -e ".[ui]"
sensingbee-ui

# Ou direto do código-fonte (sem instalar o pacote)
PYTHONPATH=src python3 -m sensingbee.api.app
```
*(Para trocar host/porta: `SENSINGBEE_HOST=127.0.0.1 SENSINGBEE_PORT=8080 PYTHONPATH=src python3 -m sensingbee.api.app`.)*

**4. Abrir no navegador:** acesse **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (modo **`Live API`**).
*(Você também pode usar a página hospedada em `https://adaj.github.io/sensingbee/`, clicar em **`Static Demo`** no canto superior direito e informar `http://127.0.0.1:8000` para conectar ao seu servidor local.)*

---

### Tour pela Interface Map-First

Ao abrir o SensingBee, o mapa ocupa toda a largura da tela sem painéis fixos disputando espaço:

![Tela principal do dashboard: mapa de contorno NO₂, faixa editorial e veredito do teste placebo](docs/images/ui_overview_contour.png)

1. **Barra superior minimalista (52 px):**
   - **Esquerda — Seletor rápido de Dataset / Variável:** alterne em 1 clique entre `NO2`, `PM2.5`, `Temperature` e `Humidity` (ou entre datasets carregados) para atualizar o mapa imediatamente.
   - **Direita — Ações sob demanda:**
     - **`Configure`**: abre a gaveta lateral para ajustar modelos, validação, contexto urbano e parâmetros do grid.
     - **`Data`**: abre a gaveta lateral na aba **`Data Quality`** para inspecionar diagnósticos da rede ou subir novos dados.
     - **`Export ▾`**: baixa **`Download GeoJSON`** (células do grid, resíduos, sensores e locais sugeridos prontos para **QGIS**) ou **`Download Spec / JSON`** (especificação reproduzível + resultado completo).
     - **`Static Demo` / `Live API`**: mostra o modo atual e permite conectar/desconectar um servidor FastAPI.
2. **Faixa editorial de resumo (1 linha):** logo abaixo do cabeçalho, apresenta em uma frase o melhor modelo, o desempenho em validação espacial, o resultado do teste do mapa real vs. placebo e eventuais alertas de qualidade.
3. **Palco principal do mapa em largura total:**
   - **Seletor de superfície (canto superior esquerdo):** alterne entre **`Interpolation`** (mapa previsto), **`Uncertainty`** (largura da faixa de confiança), **`Reliability`** (confiabilidade / AoA) e **`Urban KDE`** (densidade urbana do OpenStreetMap, abrindo o seletor de categoria ao lado).
   - **Estilo de renderização e sobreposições (canto superior direito):**
     - Alternância **`Contour | Grid`** (contornos suaves preenchidos recortados no limite da cidade ou células discretas do grid);
     - Menu **`Layers ▾`** para ligar/desligar **`Isolines`**, **`Sensors`**, **`AoA Mask`**, **`New Sensors`** e **`City Boundary`**;
     - Controles de zoom (**`+`**, **`−`** e centralizar).
   - **Interação direta:** use a rolagem do mouse para zoom, arraste para navegar e passe o cursor sobre qualquer ponto para ver valor estimado, faixa de 90%, confiabilidade e densidade urbana.
4. **Relatório científico em 3 abas abaixo do mapa:**
   - **`Geography Check`** *(aba padrão)*: veredito claro mostrando se a densidade real do mapa superou o **mapa deslocado (placebo)** e o modo sem mapa, lado a lado com as principais variáveis explicativas (*Top Drivers*).
   - **`Model Benchmark`**: tabela comparativa de RMSE, MAE, $R^2$, Moran's I, cobertura real (**PICP**), largura média (**MPIW**) e tempo de execução — com nota automática caso `Random K-Fold` apresente vazamento espacial relevante.
   - **`Sensor Expansion`**: tabela ranqueada dos melhores locais para novos sensores (clicar em qualquer linha centraliza e destaca o pino no mapa) lado a lado com a curva de degradação por escassez de sensores (*Sparsity Degradation Curve*).

![Camada de densidade urbana (Urban KDE) e relatório Geography Check com teste de mapa placebo e Top Drivers](docs/images/ui_urban_kde_report.png)

5. **Gaveta lateral deslizante (Slide-Over Drawer — fechada por padrão):**
   - **Aba `Configure`:** escolha o `Timestamp`, os modelos (`IDW`, `Ordinary Kriging`, `RFSI`, `HistGB Spatial`, `Regression Kriging`), a estratégia de validação (`Spatial Block CV`, `LOSO (Spatial)`, `Random K-Fold (Ablation)`), o modo geográfico (`KDE Density (points/km²)`, `Cell Count (sjoin)`, `Fake Map Control (Placebo)`, `No Geography`), `Bandwidths (m)`, resolução do grid (`Grid Res. (m)`), nível de confiança (`Confidence (%)`), quantidade de **`New Sensors`** e clique em **`Run Experiment`**.
   - **Aba `Data Quality`:** clique em **`Upload CSV / GeoJSON`** (requer **`Live API`**; aceita `samples.csv`, `sensors.csv`/`sensors.geojson` e `city.geojson` opcional) ou **`Reset Newcastle Demo`**, e audite métricas como número de sensores, espaçamento mediano, maior lacuna (`Max Gap`), leituras suspeitas e outliers.

![Camada de incerteza (faixa de 90%) com os 5 pontos sugeridos e gaveta lateral Configure aberta](docs/images/ui_configure_drawer.png)

---

## Publicação no GitHub Pages

O workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) gera e publica automaticamente a versão estática do dashboard em **`https://adaj.github.io/sensingbee/`** (basta manter **Settings → Pages → Source: `GitHub Actions`** ativo no repositório).

Para gerar e testar o pacote estático localmente:
```bash
PYTHONPATH=src python3 scripts/build_static_site.py --out site
python3 -m http.server 8080 --directory site
# Abra http://127.0.0.1:8080
```

---

## Jupyter Notebook: Dados Reais (UO API + OpenStreetMap) e `GeoDataFrame` Unificado

Para baixar dados reais da **API do Newcastle Urban Observatory** e pontos/vias do **OpenStreetMap** (com margem de borda) e inspecionar o **`GeoDataFrame` unificado** combinando variáveis interpoladas + densidades urbanas no mesmo grid:

```bash
jupyter notebook notebooks/01_newcastle_uo_osm_ingestion.ipynb
```

O notebook [`notebooks/01_newcastle_uo_osm_ingestion.ipynb`](notebooks/01_newcastle_uo_osm_ingestion.ipynb) inclui cache local em `data/newcastle_real/`, fallback automático caso esteja offline e exportação em `.gpkg` e `.geojson`.

---

## Experimentos Reprodutíveis & Testes

```bash
# Rodar toda a suíte de testes (102 testes, 90% de cobertura: anti-leakage, KDE pts/km², placebo, CRS, API, UI e site estático)
PYTHONPATH=src pytest -v

# Executar o estudo reproduzível completo de Newcastle (RQ1 Ablação Geográfica, RQ2 Escassez, RQ3 Vazamento)
PYTHONPATH=src python3 scripts/run_newcastle_study.py --out outputs/newcastle_study

# Regenerar as 4 figuras ilustrativas em docs/images/
MPLCONFIGDIR=/tmp/mpl_sensingbee PYTHONPATH=src python3 scripts/generate_guide_figures.py
```

---

## Estrutura do Repositório

```text
sensingbee/
├── pyproject.toml
├── README.md
├── docs/
│   ├── GUIDE.md                       # Guia ilustrado completo (visão em 4 passos + visões 3D + detalhes técnicos)
│   ├── architecture_contract.md       # Contratos técnicos Core / API / UI / QA
│   └── images/                        # 4 figuras (visão geral 2D + 3 visões 3D geradas do pipeline real)
├── notebooks/
│   └── 01_newcastle_uo_osm_ingestion.ipynb  # Ingestão UO API + OSM + GeoDataFrame unificado
├── scripts/
│   ├── build_static_site.py           # Gerador do bundle estático para GitHub Pages
│   ├── generate_guide_figures.py      # Gerador das 4 figuras do guia e do README
│   └── run_newcastle_study.py         # Runner reproduzível das RQs (JSON/CSV/LaTeX)
├── src/sensingbee/
│   ├── schemas.py                     # Contratos Pydantic compartilhados
│   ├── geo.py                         # Auto-UTM e grid métrico
│   ├── kde.py                         # Densidade urbana KDE (pts/km²), margem de borda & Mapa Deslocado (Placebo)
│   ├── dataset.py                     # SensorDataset, QA, loaders UO/CSV/GeoJSON e demo Newcastle
│   ├── features.py                    # cKDTree vetorizado anti-leakage (IDW, kNN, RFSI, cross-sensor)
│   ├── models.py                      # IDW, Ordinary Kriging, RFSI, HistGB, Regression-Kriging
│   ├── uncertainty.py                 # Split Conformal Prediction & Area of Applicability (AoA)
│   ├── evaluation.py                  # LOSO, SpatialBlockCV, Nested CV, Geo Ablation, Sparsity, Moran's I
│   ├── placement.py                   # Recomendação de novos sensores guiada por incerteza
│   ├── pipeline.py                    # Orquestração de experimentos reproduzíveis
│   ├── api/                           # Backend FastAPI + exportação GeoJSON
│   └── ui/static/                     # Dashboard web map-first (100% offline / modo híbrido)
└── tests/                             # 102 testes unitários, científicos e E2E (pytest, 90% cobertura)
```

---

## Referências & Licença

- **Representação contínua de densidade urbana com OpenStreetMap (*Geohunter*):** Araujo, A., Valle, J. M., & Cacho, N. (2020). *Geographic Feature Engineering with Points-of-Interest from OpenStreetMap*. Proceedings of KDIR 2020, pp. 116–123.
- **Domínio de aplicabilidade espacial (*Area of Applicability — AoA*):** Meyer, H., & Pebesma, E. (2021). *Predicting into unknown space? Estimating the area of applicability of spatial prediction models*. Methods in Ecology and Evolution, 12(9), 1620–1633.
- **Autor:** [Adelson de Araujo](https://adaj.github.io) · Licença MIT ([LICENSE.md](LICENSE.md)).
