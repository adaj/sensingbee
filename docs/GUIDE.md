# SensingBee v2 — Guia Ilustrado da Abordagem e Pipeline de Análise

Este guia explica em profundidade **como o SensingBee v2 funciona**, combinando interpolação espacial com aprendizado de máquina, geoestatística clássica, camadas de densidade geográfica inspiradas no **geohunter** (*pontos/km²* + controle de **mapa falso**), quantificação de incerteza calibrada e suporte à expansão de redes de sensores em **Smart Cities**.

---

## 1. Visão Geral: Do Sensor Esparso ao `GeoDataFrame` Unificado no Grid

Redes IoT urbanas (como o *Urban Observatory* de Newcastle upon Tyne) concentram sensores no centro e deixam bairros periféricos descobertos. O SensingBee v2 resolve dois problemas simultaneamente sobre um **mesmo grid métrico** (UTM automático, ex.: `EPSG:32630`):

1. **Estimar superfícies contínuas** das variáveis medidas pelos sensores ($\text{NO}_2$, $\text{PM}_{2.5}$, Temperatura, Umidade) junto com sua **incerteza calibrada** e **domínio de aplicabilidade (*Area of Applicability — AoA*)**.
2. **Alinhar no mesmo `GeoDataFrame` do grid** tanto as **variáveis de sensores interpoladas** quanto as **densidades geográficas KDE em pontos/km²** derivadas do OpenStreetMap — testando rigorosamente se a geografia ajuda de verdade ou se é apenas memorização espacial.

![Visão Tridimensional em Camadas do Pipeline SensingBee](images/pipeline_3d_layers.png)

> **Como ler a visão 3D acima:** cada linha vertical pontilhada conecta a **mesma célula `cell_id`** do `GeoDataFrame` unificado através de 4 planos empilhados:
> - **Layer 0 (Base):** sensores IoT ativos (`▲`), polígono da cidade e POIs do OpenStreetMap coletados **com margem de borda externa** (`margin_m >= 3.5 × h_max`).
> - **Layer 1 (Contexto Geográfico — Geohunter):** superfície de intensidade KDE em **pontos/km²** (ex.: `primary_roads` na largura $h^*$ escolhida no treino).
> - **Layer 2 (Interpolação Espacial):** superfície estimada da variável-alvo ($\text{NO}_2$) pelo modelo vencedor sob validação espacial rigorosa.
> - **Layer 3 (Decisão & Incerteza):** terreno 3D da largura do intervalo conformal de 90%, células fora do domínio de aplicabilidade (`×`) e hastes verticais dos **top-5 locais recomendados para novos sensores** (`★`).

---

## 2. Arquitetura Ponta a Ponta do Pipeline

```mermaid
flowchart LR
    subgraph IN["1. Ingestão & QA (CRS Métrico)"]
        D1["Leituras de Sensores (UO API / CSV)"]
        D2["Geometria dos Sensores + Cidade (GeoJSON)"]
        D3["POIs OpenStreetMap (+ Margem de Borda >= 3.5h)"]
        QA["Auditoria QA: Outliers MAD/IQR, Suspect Flag, Auto-UTM"]
        D1 --> QA
        D2 --> QA
    end

    subgraph FEAT["2. Engenharia Espacial Sem Leakage"]
        SP["cKDTree Vetorizado (IDW, kNN-RFSI, Cross-Sensor)"]
        KDE["Geohunter KDE (pontos/km²) nas Coordenadas Exatas dos Sensores"]
        FAKE["Controle de Mapa Falso (rotate_shift / toroidal_shift)"]
        D3 --> KDE
        D3 --> FAKE
    end

    subgraph CV["3. Validação Espacial Aninhada"]
        OUTER["Split Externo: LOSO ou Spatial Block CV"]
        INNER["Split Interno (Só Treino): Seleciona h* em {100, 300, 1000} m"]
        MOD["Modelos: IDW | Ordinary Kriging | RFSI | HistGB | Regression-Kriging"]
        OUTER --> INNER --> MOD
    end

    subgraph OUT["4. Incerteza, Decisão & Grid Unificado"]
        CONF["Split Conformal (90% CI) + Area of Applicability (AoA)"]
        PLC["Posicionamento de Novos Sensores (Greedy Uncertainty + Distance)"]
        GDF["GeoDataFrame Unificado do Grid (Predições + Incerteza + KDE pts/km²)"]
        UI["UI Interativa / Exportação GeoJSON & GeoPackage"]
        CONF --> GDF --> UI
        CONF --> PLC --> UI
    end

    QA --> SP --> OUTER
    KDE --> OUTER
    FAKE --> OUTER
    MOD --> CONF
```

---

## 3. A Ideia do Geohunter no SensingBee: Por que Densidade (pontos/km²) e Mapa Falso?

Em vez de contar pontos por célula (o que corta a influência de um POI a 10 m da borda e gera muitos zeros), calculamos a **intensidade KDE em pontos/km²** no CRS métrico (em metros):

$$\hat{\lambda}_h(x) = \frac{10^6}{2\pi h^2} \sum_{j:\,\|x - p_j\| \le r_{\max}} \exp\!\left(-\frac{\|x - p_j\|^2}{2h^2}\right)$$

Diferenças cruciais em relação a uma implementação ingênua:

1. **Intensidade em pontos/km², não PDF normalizada:** `scipy.stats.gaussian_kde` normaliza a integral para 1 e apaga a magnitude absoluta (10 pontos ou 100 pontos no mesmo padrão teriam a mesma escala). No `sensingbee.kde`, dobrar os POIs dobra exatamente `pontos/km²`.
2. **Margem de borda (*Edge-Effect Buffer*):** os POIs do OSM são buscados numa faixa externa maior que $3.5 \times h_{\max}$ ao redor do polígono da cidade. Sem essa margem, bairros periféricos ficam artificialmente subestimados.
3. **Cálculo exato no treino vs. mesma função no grid:** no treino, $\hat{\lambda}_h$ é calculado diretamente nas **coordenadas métricas exatas de cada sensor** (sem erro de discretização pelo grid). Na predição, aplicamos a **mesma função e o mesmo $h^*$** nos centróides das células do grid.
4. **Poucas categorias guiadas por mecanismo físico:** com $N$ sensores (ex.: 38 em Newcastle), cada camada estática assume no máximo $N$ valores distintos mesmo com milhões de timestamps. Por isso, o módulo usa conjuntos enxutos por mecanismo (`primary_roads`, `traffic_signals`, `bus_stops`, `commercial` para $\text{NO}_2$/$\text{PM}_{2.5}$; `parks_green`, `water_bodies`, `commercial` para Temperatura/Umidade) e dispara alerta quando `n_categories / n_sensors > 0.20`.

### O Teste do Mapa Falso (*Spatial Placebo Control*)

Adicionar camadas geográficas com poucos sensores pode gerar **ganho ilusório** (o modelo usa as camadas como "coordenadas disfarçadas" para memorizar os sensores). Para separar **geografia real** de **memorização espacial**, geramos $B$ réplicas de um **Mapa Falso** deslocando/rotacionando os POIs (`rotate_shift` preserva exatamente a contagem total e todas as distâncias internas entre POIs, mas quebra o alinhamento geográfico com os sensores):

![Comparação 3D Real KDE vs Mapa Falso e Ablação de RMSE](images/kde_vs_fake_map_3d.png)

```mermaid
flowchart TD
    POI["POIs Reais do OSM (com margem de borda)"]
    POI --> REAL["Modo 1: Real KDE (pts/km²) — Geografia Alinhada"]
    POI --> CNT["Modo 2: Cell Count (gpd.sjoin em polígonos)"]
    POI --> ROT["Modo 3: Fake Map Control (rotate_shift × B réplicas)"]
    NONE["Modo 4: No Geography (somente vizinhos/sensores)"]

    REAL --> EVAL["Avaliação em Spatial Block CV / LOSO"]
    CNT --> EVAL
    ROT --> EVAL
    NONE --> EVAL

    EVAL --> CHECK{"RMSE(Real KDE) < RMSE(Fake Map) E < RMSE(None)?"}
    CHECK -->|"Sim (Δ < 0)"| PASS["Sinal Geográfico Real Verificado"]
    CHECK -->|"Não"| WARN["Alerta: Sem Ganho Acima do Placebo (Risco de Memorização Espacial)"]
```

---

## 4. Protocolo Anti-Leakage: Por que `Random K-Fold` Engana

No protótipo antigo, embaralhar observações e usar `KFold` aleatório permitia que **o mesmo sensor** (em outros horários) ou **sensores vizinhos** vazassem entre treino e teste — inflando artificialmente o $R^2$ e fazendo até features irrelevantes parecerem boas.

No SensingBee v2, **toda operação espacial e de ajuste de hiperparâmetros acontece estritamente dentro de cada fold de treino**:

```mermaid
sequenceDiagram
    participant Data as Sensores Únicos (CRS Métrico UTM)
    participant Outer as Split Externo (LOSO / Spatial Block)
    participant Inner as Nested Spatial CV (Apenas Sensores de Treino)
    participant Model as Modelo Espacial (cKDTree + Regression-Kriging)
    participant Eval as Fold de Teste Isolado (Sensores Inteiros)

    Data->>Outer: Particiona por sensores inteiros / blocos espaciais
    loop Para cada Fold Externo k
        Outer->>Inner: Envia SOMENTE sensores de treino (T_k)
        Inner->>Inner: Avalia h em {100m, 300m, 1000m} sem ver Eval
        Inner-->>Model: Retorna h*_k selecionado + KDE(T_k, h*_k)
        Model->>Model: Ajusta cKDTree(T_k) com auto-exclusão estrita
        Model->>Eval: Prediz em sensores de teste E_k usando KDE(E_k, h*_k) e cKDTree(T_k)
        Eval-->>Outer: Registra resíduo OOF sem nenhum contato prévio
    end
```

> **Garantia testada em CI (`tests/test_anti_leakage.py` e `tests/test_kde_and_placebo.py`):** perturbar o valor alvo de um sensor de teste em **`+100.000`** gera variação exatamente **zero (`0.0`)** na largura $h^*$ escolhida pelo *Nested CV*, nas features de treino e na predição *out-of-fold* daquele sensor — em todos os 5 modelos.

---

## 5. Incerteza Calibrada, *Area of Applicability* e Expansão da Rede IoT

Um mapa interpolado sem incerteza responde apenas *"qual o valor estimado?"*, mas um gestor de Smart City precisa saber:
1. **Qual a margem de erro em cada bairro?** → **Split Conformal Prediction** calibrado sobre os resíduos da validação espacial, escalado pela distância ao sensor mais próximo (garantindo intervalos `lower <= pred <= upper` com cobertura empírica calibrada **PICP**).
2. **Onde o modelo está extrapolando demais?** → **Area of Applicability (AoA)** (Meyer & Pebesma, 2021): mede o *Dissimilarity Index (DI)* no espaço padronizado de features + proximidade métrica e hachura células além do limiar de treinamento.
3. **Onde instalar os próximos $k$ sensores com orçamento limitado?** → **Posicionamento Guloso Guiado por Incerteza (`sensingbee.placement`)**: seleciona iterativamente as células de maior incerteza + distância + fora do AoA, impondo espaçamento mínimo (`min_spacing_m`) tanto em relação aos sensores existentes quanto entre os novos pontos recomendados.

![Superfície 3D de Predição, Envelope Conformal 90% e Posicionamento de Novos Sensores](images/uncertainty_placement_3d.png)

---

## 6. Estrutura do `GeoDataFrame` Unificado no Grid

Ao final do pipeline (veja o notebook [`notebooks/01_newcastle_uo_osm_ingestion.ipynb`](../notebooks/01_newcastle_uo_osm_ingestion.ipynb)), todas as informações convergem para uma única tabela geoespacial (`grid_unified_gdf`, em UTM métrico `EPSG:32630`, exportável para `.gpkg` e `.geojson`):

| Grupo de Colunas | Exemplos de Colunas | Unidade / Significado |
| :--- | :--- | :--- |
| **Geometria da Célula** | `cell_id`, `x_m`, `y_m`, `lon`, `lat`, `geometry` | Polígono quadrado ($r \times r$ m) em UTM + centróide WGS84 |
| **Densidade Geográfica (Geohunter KDE)** | `kde_primary_roads_km2`, `kde_traffic_signals_km2`, `kde_bus_stops_km2`, `kde_commercial_km2`, `kde_parks_green_km2`, `kde_water_bodies_km2` | Intensidade em **pontos/km²** na largura $h^*$ com margem de borda |
| **Variáveis de Sensores Interpoladas** | `pred_NO2`, `pred_Temperature`, ... | Superfície contínua prevista pelo melhor modelo |
| **Incerteza & Confiabilidade** | `lower_NO2`, `upper_NO2`, `uncertainty_NO2`, `within_aoa_NO2` | Intervalo conformal (ex.: 90% CI) + máscara booleana AoA |

---

## 7. Como Reproduzir as Figuras 3D e os Experimentos do Artigo

```bash
# Regenerar as 3 ilustrações 3D deste guia em docs/images/
MPLCONFIGDIR=/tmp/mpl_sensingbee PYTHONPATH=src python3 scripts/generate_guide_figures.py

# Rodar o benchmark completo RQ1 (Geo Ablation), RQ2 (Sparsity) e RQ3 (Leakage)
PYTHONPATH=src python3 scripts/run_newcastle_study.py --out outputs/newcastle_study
```
