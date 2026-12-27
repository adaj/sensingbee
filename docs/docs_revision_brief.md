# SensingBee v2 — Editorial & Visual Revision Brief

**Scope:** Audit of `docs/GUIDE.md`, `README.md`, `scripts/generate_guide_figures.py`, and all rendered PNGs in `docs/images/`, with an actionable blueprint for revising the visual figures and synchronizing all documentation with the new map-first UI and live dashboard (`https://adaj.github.io/sensingbee/`).

**Editorial North Star:** *Nature News & Views*, *Our World in Data*, and *Distill.pub* — **every figure must tell a complete story in 5 seconds without requiring a glossary**, and **every technical term must either earn its place with a plain-language introduction or live inside a clearly separated "Detalhes Técnicos / Referências" block**.

---

## 1. Visual & Editorial Audit Findings

### What Works Today
- The underlying scientific story is genuinely compelling: real Newcastle data, a dramatic **−43.5% error reduction** from real urban road density vs. a shifted-map placebo (`12.44 → 7.03`), calibrated uncertainty, and actionable sensor expansion.
- The 3D stacked-layer metaphor (`pipeline_3d_layers.png`) is visually memorable once decoded.

### Concrete Defects Found in Current PNGs & Docs
1. **No 5-second entry visual:** Both `README.md` and `docs/GUIDE.md` throw first-time readers directly into a dense 3D cube (`pipeline_3d_layers.png`) instead of first showing a flat, intuitive 4-step map progression.
2. **Unexplained internal names & raw code identifiers inside chart titles/labels:**
   - `Geohunter` appears in figure labels (`Layer 1: Geohunter KDE`, `C) Geohunter Placebo Test`), in the first sentence of `GUIDE.md`, and as the title of Section 3 — **without ever being defined in `GUIDE.md`!**
   - Raw Python/GeoPandas identifiers leak directly onto publication graphics: `primary_roads`, `h*=300m`, `regression_kriging`, `rotate_shift`, `sjoin`, `EPSG:32630`, `Spatial Block CV RMSE`, `AoA`, `Conformal CI`, `UTM Easting relative to origin`.
3. **Specific visual bugs spotted in the rendered PNGs:**
   - **`pipeline_3d_layers.png`:**
     - The bottom-right label `"Layer 0: Sensors (▲) + City & Buffered OSM POIs"` **physically overlaps** the 3D axis tick `8` and axis title `"UTM Northing relative to origin (km)"`.
     - Zero-indexed layers (`Layer 0`–`Layer 3`) feel like code, not a human story (`1`–`4`).
     - The grey vertical dash-dot lines connecting the 4 planes have **no visual callout** explaining what they mean.
     - Two of the 5 yellow stars (`★`) look washed out / partially occluded inside the top surface due to matplotlib 3D z-order.
   - **`kde_vs_fake_map_3d.png`:**
     - In Panels A & B, the 38 red sensor triangles sit at `z = 0` **underneath the opaque 3D terrain mesh**, so ~35 of them are completely hidden! Readers cannot visually see *"aligned with sensors"* vs. *"shifted away from sensors"*.
     - Panel C hides the punchline: readers have to do mental subtraction (`12.44` vs `7.03`) because there is **no highlight arrow or callout showing `−43% error vs. placebo`**.
   - **`uncertainty_placement_3d.png`:**
     - In Panel A, the lower 90% confidence wireframe dips below zero to **`−20 µg/m³`** (physically impossible negative NO₂ pollution!), and the two wireframes visually clutter the surface without explaining *why* the band widens.
     - In Panel B, the Z-axis label `"90% CI Width (µg/m³)"` is **completely clipped off** the right edge of the image.
     - In Panel B, star **`#3`** is occluded behind the yellow mountain ridge due to matplotlib 3D depth sorting.
4. **Outdated UI walkthrough in `README.md`:**
   - `README.md` still describes the legacy sidebar UI (`barra lateral esquerda → Data Diagnostics`, `barra lateral esquerda → Experiment Configuration`, 5 tabs below the map, old layer names `Predicted Surface` / `Uncertainty Width (CI)` / `Area of Applicability (AoA)`).
   - It does not reflect the **new map-first UI** (`52px` single-row header, 1-line takeaway strip, full-width map with `Interpolation | Uncertainty | Reliability | Urban KDE` + `Contour | Grid` + `Layers` popover, slide-over `Configure` & `Data` drawer, calm 3-tab report `Geography Check` / `Model Benchmark` / `Sensor Expansion`), and buries the live dashboard URL `https://adaj.github.io/sensingbee/` halfway down the page.

---

## 2. Bilingual Communication Strategy

- **Figures (`docs/images/*.png`):** Keep all chart text in **clean, jargon-free English**. This lets the exact same 4 figures drop directly into an international IEEE ISC2 paper, talks, and the GitHub repository without maintaining duplicate asset sets.
- **Prose (`docs/GUIDE.md` and `README.md`):** Write in **natural, engaging Portuguese** (clear, direct, journalistic-scientific tone). Under each figure, include a short Portuguese reading caption (*"Como ler esta figura"*) that seamlessly bridges the English labels.
- **UI button/tab references in `README.md`:** Quote exact English UI labels in inline bold/code (e.g., **`Configure`**, **`Contour | Grid`**, **`Geography Check`**) followed by a brief Portuguese gloss on first mention so readers can match instructions to the live web app immediately.

---

## 3. Jargon-to-Plain-Language Replacement Table

Every agent editing figures or docs MUST follow this mapping strictly.

| Confusing / Technical Term | In Figures (Plain English) | In Main Prose & Headings (Plain Portuguese) | Where the Technical Term Belongs |
| :--- | :--- | :--- | :--- |
| **`Geohunter`** | **Never use in figures.** Use **"Urban Map Density"**, **"City Map Context (OSM Roads & Places)"**, or **"Smooth Map Density"**. | **"densidade urbana do mapa"** / **"camadas de contexto urbano (OpenStreetMap)"** | **Only** in *"Detalhes Técnicos & Referências"* / *"Origem da Abordagem"* citing Araujo, Valle & Cacho (KDIR 2020) as the inspiration for computing smooth POI density maps. |
| **`h* = 300 m`** / **bandwidth** | **"300 m smoothing radius"** (only as secondary footnote if needed; never bare `h*=300m` in main titles) | **"raio de influência (ex.: 300 m)"** / **"alcance espacial escolhido automaticamente"** | Formula & *"Detalhes Técnicos"* section (`h*` selected via nested spatial validation). |
| **`KDE` / `pts/km²`** | **"Smooth Map Density (roads/km²)"** or **"Urban Density (places/km²)"** | **"densidade contínua no mapa (pontos por km²)"** | *"Detalhes Técnicos"* (Kernel Density Estimation intensity formula). |
| **`AoA` / `Outside AoA`** | **"Low-Confidence Zone"** or **"Outside Reliable Zone"** | **"região fora da zona confiável"** / **"áreas onde o modelo está extrapolando demais"** | Explain once gently as *Area of Applicability (AoA)* in Section 5 / *"Detalhes Técnicos"* (Meyer & Pebesma, 2021). |
| **`DI` (Dissimilarity Index)** | **Never use in figures.** | **"distância em relação ao que o modelo conhece"** | *"Detalhes Técnicos"* only. |
| **`rotate_shift` / `toroidal_shift`** | **"Shifted Map (Control Test)"** / *"Same road pattern, moved to the wrong place"* | **"Mapa Deslocado (Teste de Controle / Placebo)"** | *"Detalhes Técnicos"* (explain how rotation + shift preserves internal clustering while breaking sensor alignment). |
| **`sjoin` / `Cell Count (sjoin)`** | **"Simple Grid Count"** | **"contagem simples por quadrado do grid"** | *"Detalhes Técnicos"* (`geopandas.sjoin`). |
| **`regression_kriging`** | **"Hybrid ML + Spatial Model"** (or clean title case **"Regression-Kriging"** only in subtitles, never snake_case!) | **"modelo híbrido (Machine Learning + geoestatística)"** | *"Detalhes Técnicos"* & Model Table (`Regression-Kriging`, `RFSI`, `Ordinary Kriging`, `HistGB`, `IDW`). |
| **`RFSI` / `HistGB`** | Avoid raw acronyms in hero figures | Explain on first mention: *"Random Forest espacial"*, *"Gradient Boosting"* | Model comparison table & *"Detalhes Técnicos"*. |
| **`Spatial Block CV` / `LOSO`** | **"Hidden Sensors"** or **"Held-Out Neighborhoods"** (e.g., *"Prediction Error on Hidden Sensors"*) | **"validação em bairros escondidos"** / **"testando em sensores que o modelo nunca viu"** | Section 4 (Anti-Leakage) & *"Detalhes Técnicos"* (*Spatial Block CV* and *Leave-One-Sensor-Out*). |
| **`OOF` (Out-of-Fold)** | **Never use in figures.** | **"previsão em sensores escondidos no teste"** | *"Detalhes Técnicos"* / CI anti-leakage guarantee note. |
| **`PICP` / `MPIW`** | **Never use in figures.** Use **"90% Confidence Band"** / **"Uncertainty Width (µg/m³)"** | **"cobertura real do intervalo (meta: 90%)"** e **"largura média da margem de erro"** | *"Detalhes Técnicos"* (calibration metrics). |
| **`Split Conformal Prediction` / `Conformal CI`** | **"90% Confidence Band"** / **"90% Prediction Range"** | **"faixa de confiança calibrada de 90%"** | *"Detalhes Técnicos"* (*Split Conformal Prediction*). |
| **`UTM Easting / Northing`** / **`EPSG:32630`** | **"West → East (km)"** and **"South → North (km)"** (omit `EPSG:32630` from titles!) | **"coordenadas métricas em quilômetros"** (mencionar *"projeção métrica automática (UTM)"* uma vez sem códigos EPSG na introdução) | *"Detalhes Técnicos"* & Tabela do Grid Unificado (`EPSG:32630` para Newcastle). |
| **`Buffered OSM POIs`** | **"City Roads & Places (OSM, incl. outer border)"** | **"vias e pontos urbanos do OpenStreetMap (incluindo margem externa da cidade)"** | *"Detalhes Técnicos"* (`margin_m >= 3.5 × h_max`). |
| **`Greedy Uncertainty + Distance Acquisition`** | **"5 Best Places for New Sensors (#1–#5)"** | **"seleção passo a passo dos locais onde novos sensores trazem mais ganho"** | *"Detalhes Técnicos"* (`sensingbee.placement`). |
| **`GeoDataFrame`** | **"Unified City Grid"** (never `GeoDataFrame` in figures) | **"tabela geográfica unificada da cidade (grid)"** — introduzir `GeoDataFrame` apenas na seção técnica/exportação | Seção 6 (Estrutura do Grid & Exportação para QGIS). |
| **`Moran's I`** | **Never use in figures.** | **"correlação espacial nos erros"** | *"Detalhes Técnicos"* / Model Benchmark. |

---

## 4. Exact Visual Redesign Plan for All 4 Figures (`docs/images/`)

All 4 figures are generated by `scripts/generate_guide_figures.py` directly from the real Newcastle experiment run (no fake hand-drawn numbers!). Use consistent typography (`DejaVu Sans`, crisp slate `#0f172a` text, subtle `#64748b` subtitles, white canvas, `dpi=220`, generous margins so zero text clips).

### Figure 1 (NEW): `docs/images/how_it_works_overview.png`
**Purpose:** The 5-second visual entry point for both `README.md` (hero image) and `docs/GUIDE.md` (Section 1). Flat, clean, top-down 2D maps — immediately readable by anyone, including city planners, journalists, and non-GIS engineers.

- **Layout:** `1 × 4` horizontal panel strip (`figsize=(18.5, 5.2)`, `wspace=0.16`) with bold numbered flow arrows (`→`) centered between panels `1 → 2 → 3 → 4`.
- **Master Title (top):**
  - Title: **`How SensingBee Turns Sparse Street Sensors Into a Citywide Pollution Map`**
  - Subtitle: *Example: Newcastle upon Tyne (38 air-quality sensors combined with OpenStreetMap road & urban context)*
- **Shared Spatial Framing across all 4 panels:**
  - Crisp Newcastle city boundary polygon (`#0f172a`, `lw=1.6`), clipped interior fill, clean aspect ratio (`equal`), minimal axes (`West → East (km)` / `South → North (km)` on left/bottom, light subtle grid, no clutter).
  - Compact horizontal colorbar directly underneath Panels 2, 3, and 4.
- **Panel 1 — `1. Sparse City Sensors`**
  - Subtitle: *38 sensors clustered downtown leave big gaps*
  - Visual: Soft neutral city fill (`#f1f5f9`) with city outline; 38 bold red sensor dots (`#dc2626`, white halo). Add a subtle dashed circle + clean annotation arrow pointing to a large empty outer neighborhood: **`"Large unmonitored gaps"`** and a small label near the center **`"Clustered downtown"`**.
- **Panel 2 — `2. City Map Context`**
  - Subtitle: *Smooth density of major roads (OpenStreetMap)*
  - Visual: Smooth filled contour (`contourf`, `YlGnBu`) of road density (`roads/km²`) clipped to the city polygon, with subtle faint sensor markers (`alpha=0.45`) so the viewer sees spatial overlap. Colorbar label: `Major road density (pts/km²)`.
- **Panel 3 — `3. Predicted Air Pollution (NO₂)`**
  - Subtitle: *Citywide map combining sensors + urban layout*
  - Visual: Smooth filled contour (`contourf`, `viridis`) + crisp subtle isolines clipped to the city polygon (matching the new **Contour** mode in the web UI!), plus sensor dots colored or outlined cleanly. Colorbar label: `Predicted NO₂ (µg/m³)`.
- **Panel 4 — `4. Confidence & New Sensors`**
  - Subtitle: *Highest uncertainty guides 5 suggested sensor sites*
  - Visual: Smooth uncertainty contour (`plasma` or `magma_r` / warm amber-purple), light diagonal hatching or soft grey-dark overlay on **low-confidence outer zones** (outside reliable zone), and **5 bold gold stars (`#f59e0b`, dark edge) clearly numbered `#1`–`#5`** with non-overlapping white-pill badges. Colorbar label: `90% confidence range width (µg/m³)`. Compact legend pill: `★ Suggested new sensor (#1–#5)` · `✕ Low-confidence zone`.

---

### Figure 2 (REVISED): `docs/images/pipeline_3d_layers.png`
**Purpose:** The iconic 3D architectural view explaining how every grid cell stacks all 4 layers into one aligned geospatial dataset.

- **Layout:** `figsize=(14.5, 9.6)` with extra right margin (`subplots_adjust` / `bbox_inches="tight", pad_inches=0.55`) so right-hand labels NEVER touch the 3D axes!
- **Master Title:**
  - Title: **`SensingBee's 4-Layer City Grid (Newcastle upon Tyne)`**
  - Subtitle: *Every vertical line aligns one city location across sensors, map density, predicted pollution, and confidence*
- **Plain Axes:**
  - X-axis: **`West → East (km)`**
  - Y-axis: **`South → North (km)`**
  - Z-axis: no ticks (pure layer stack).
- **Explicit Numbered Plain-Language Layer Callouts (Right Margin — placed cleanly well right of the 3D box with subtle horizontal leader lines pointing to each layer edge, ZERO overlap with axis ticks!):**
  - **Layer 4 (Top, purple `#7e22ce`):** **`4. Uncertainty & 5 Suggested New Sensors`** *(90% confidence width + low-confidence zones + ★ #1–#5)*
  - **Layer 3 (Green `#15803d`):** **`3. Predicted Air Pollution (NO₂)`** *(Hybrid ML + spatial model, tested on hidden sensors)*
  - **Layer 2 (Blue `#0369a1`):** **`2. Urban Map Density (Roads/km²)`** *(Smooth OpenStreetMap road density, 300 m radius)*
  - **Layer 1 (Base, slate `#0f172a`):** **`1. City Sensors & Map Data`** *(38 active sensors ▲ + city border + surrounding roads)*
- **Explicit Visual Callout for Vertical Dotted Lines:**
  - Pick 2–3 prominent grid cells (including one recommended site and one central cell) and draw crisp vertical dotted connectors from Layer 1 to Layer 4.
  - Add a clean callout box with a leader arrow pointing to one vertical dotted line:
    **`"One city grid cell\ncombines all 4 layers"`**
- **Bug Fixes:**
  - Fix the bottom-right label collision with `"South → North (km)"` by shifting `x_label` right AND/OR placing the 4 layer cards in a clean dedicated right-hand annotation column (`GridSpec(1, 2, width_ratios=[3.2, 1.35])`) — using a 2-column GridSpec (3D plot on the left, clean aligned Layer 4→1 cards on the right with subtle connector lines) guarantees **0% overlap** at every DPI!
  - Render all 5 stars (`★`) at a consistent elevated Z plane *above* the Layer 4 peak (`z3 + 0.92`) with crisp dark borders (`zorder=20`, `depthshade=False`) and bold `#1`–`#5` labels so none disappear inside the surface.
  - Plain Legend (top-left):
    - `▲ Active City Sensors (38)`
    - `● Road & Map Points (OSM, incl. outer margin)`
    - `✕ Low-Confidence Zone (Extrapolation)`
    - `★ Suggested New Sensor Sites (#1–#5)`

---

### Figure 3 (REVISED): `docs/images/kde_vs_fake_map_3d.png`
*(Keep filename `kde_vs_fake_map_3d.png` so existing links/scripts stay clean!)*
**Purpose:** Prove visually and quantitatively that urban map data provides a real geographic signal rather than letting ML memorize sensor locations.

- **Layout:** `1 × 3` panels (`figsize=(17.2, 6.2)`, `width_ratios=[1.12, 1.12, 1.15]`, `wspace=0.32`).
- **Master Title:**
  - Title: **`How We Prove City Map Data Actually Helps (The Shifted-Map Placebo Test)`**
  - Subtitle: *If a model only memorizes patterns, a shifted map works just as well — true geographic value only shows up when the real map wins*
- **Panel 1 — `1. Real City Road Map`**
  - Subtitle: *Smooth road density aligned with real sensors*
  - Visual: 3D `YlGnBu` surface of real road density (`roads/km²`).
  - **Crucial Bug Fix (sensor visibility):** Plot the 38 sensors **on top of the surface** at `z = z_surface_at_sensor + offset` (using `griddata` or `compute_kde_feature_matrix` at sensor coordinates!) with crisp white-edged red triangles (`#dc2626`, `s=34`, `depthshade=False`) and thin vertical drop-pins to `z=0`. Now readers immediately see that **sensors sit directly on the real urban peaks and valleys**!
  - Axes: `West → East (km)`, `South → North (km)`, `Road density (pts/km²)`.
- **Panel 2 — `2. Shifted Map (Control Test)`**
  - Subtitle: *Same road pattern, moved to the wrong place*
  - Visual: 3D `Oranges` surface of the rotated/shifted road map (identical height scale `vmax`). Plot the exact same 38 sensors **on top of this shifted surface** (same `depthshade=False` red triangles) so readers visually see the mismatch — peaks moved away from the sensors!
  - Axes: `West → East (km)`, `South → North (km)`, `Road density (pts/km²)`.
- **Panel 3 — `3. Prediction Error on Hidden Sensors`**
  - Subtitle: *Lower error is better (NO₂ in µg/m³)*
  - Bars (left → right):
    1. `No Map\nData` (grey `#94a3b8`)
    2. `Shifted Map\n(Placebo)` (orange `#f97316`, with error bar across placebo replicates)
    3. `Simple\nGrid Count` (blue `#0284c7`)
    4. `Smooth Map\nDensity` (emerald `#059669`, bold border)
  - Y-axis: **`Prediction Error — RMSE (µg/m³)`** *(with clean subtitle "Lower is better" already in title)*.
  - **Crucial Punchline Callout (computed dynamically from the actual RMSEs!):**
    Draw a clean curved or stepped emerald-green bracket/arrow from the top of `Shifted Map (Placebo)` down to the top of `Smooth Map Density` with a bold pill badge:
    **`−43% error\nvs. placebo!`** *(computed dynamically as `f"−{pct:.0f}% error\nvs. placebo"` from `(rmse_fake - rmse_kde) / rmse_fake * 100`)*.
  - Optional tiny visual dashed horizontal reference line across from the `Shifted Map (Placebo)` bar labeled faintly `Placebo baseline` so the drop is unmistakable at a glance.

---

### Figure 4 (REVISED): `docs/images/uncertainty_placement_3d.png`
**Purpose:** Show both *how confident* the citywide prediction is at every neighborhood and *how that uncertainty directly guides* where to install the next 5 sensors.

- **Layout:** `1 × 2` panels (`figsize=(16.0, 6.8)`, `width_ratios=[1.15, 1.15]`, `wspace=0.22`, generous right padding `pad_inches=0.45` so Z-axis label NEVER clips!).
- **Master Title:**
  - Title: **`From Prediction Confidence to Smarter Sensor Expansion`**
  - Subtitle: *SensingBee measures where predictions are uncertain and recommends the 5 highest-impact locations for new sensors*
- **Panel A — `A) Predicted Pollution + 90% Confidence Band`**
  - Visual:
    - Smooth 3D `viridis` surface for predicted NO₂.
    - **Bug Fix 1 (non-negative lower bound for display):** Clamp visual `lower_plot = np.maximum(lower_vals, 0.0)` for NO₂ (concentrations cannot be negative µg/m³; add a clean footnote/caption in `GUIDE.md` if needed) so the Z-axis stays cleanly `≥ 0 µg/m³` instead of plunging to `−20 µg/m³`.
    - **Bug Fix 2 (cleaner envelope readability):** Use a cleaner, lighter translucent wireframe or semi-transparent shell (`alpha=0.22` translucent orange upper surface / sky-blue lower wireframe with coarser stride `rstride=7, cstride=7`) so the predicted surface and red observed sensor dots remain crystal clear.
    - **Explicit Visual Callouts (2D figure-space `ax.annotate` or crisp 3D text with white pill boxes):**
      - Arrow pointing near dense central sensors: **`"Narrow band\nnear sensors"`**
      - Arrow pointing toward outer sparse edge: **`"Wide band where\nsensors are scarce"`**
  - Axes: `West → East (km)`, `South → North (km)`, `NO₂ (µg/m³)`.
  - Legend: `Upper 90% bound`, `Lower 90% bound`, `Observed sensors (38)`.
- **Panel B — `B) Where Uncertainty Is Highest → 5 Best Places for New Sensors`**
  - Visual:
    - Smooth 3D `plasma` surface showing the width of the 90% confidence band (`µg/m³`).
    - **Bug Fix 3 (no clipped Z-axis label):** Explicitly set `ax2.set_zlabel("90% Confidence Width (µg/m³)", labelpad=8)` and ensure `bbox_inches="tight", pad_inches=0.5` + `subplots_adjust(right=0.92)` so the full label is clearly visible!
    - **Bug Fix 4 (no occluded `#3` star):** Raise all 5 vertical gold pins well above the *maximum* terrain peak (`z_top = np.nanmax(unc_vals) * 1.24`), set `zorder=20` and `depthshade=False` on pins, stars, and `#1`–`#5` white-pill badges so all 5 numbered stars stand cleanly in front of the terrain with zero occlusion.
    - **Explicit Visual Callout:** Arrow pointing to the yellow-orange outer ridge / `✕` markers: **`"Low-confidence outer zones\n→ top priority for expansion"`**.
  - Axes: `West → East (km)`, `South → North (km)`, `90% Confidence Width (µg/m³)`.
  - Legend:
    - `✕ Low-confidence zone (extrapolation)`
    - `★ Suggested new sensor (#1–#5)`

---

## 5. Narrative Outline for Revised `docs/GUIDE.md`

Rewrite `docs/GUIDE.md` in warm, clear, accessible Portuguese with **progressive disclosure** — a reader who stops after Section 5 understands 100% of SensingBee's science and value, while researchers/engineers get the exact math, formulas, code modules, and citations in Section 6 & 7.

### Proposed Section-by-Section Outline
1. **Título & Abertura (3–4 linhas diretas, zero jargão):**
   - `# SensingBee — Guia Ilustrado: Como Transformar Poucos Sensores em Mapas Confiáveis da Cidade`
   - Explicar o problema cotidiano em linguagem humana: cidades têm dezenas de sensores concentrados no centro, mas gestores e moradores precisam saber a qualidade do ar em *todos* os bairros — **e saber em quais áreas a estimativa é confiável ou onde instalar novos sensores**.
   - Link direto logo no topo para testar o dashboard ao vivo em **`https://adaj.github.io/sensingbee/`**.
2. **Seção 1 — Em 5 Segundos: Como o SensingBee Funciona (4 Passos):**
   - Inserir **`![Como o SensingBee funciona em 4 passos](images/how_it_works_overview.png)`**.
   - 4 bullets curtos e escaneáveis correspondendo exatamente aos 4 painéis da imagem (1. Sensores esparsos → 2. Contexto do mapa urbano → 3. Mapa contínuo de poluição → 4. Confiança e onde expandir a rede).
   - *(Sem `EPSG:32630`, sem `Geohunter`, sem `AoA`, sem `GeoDataFrame` nesta seção!)*
3. **Seção 2 — Como Todos os Dados Se Alinham no Mesmo Mapa (Visão 3D em 4 Camadas):**
   - Inserir **`![Visão 3D das 4 camadas alinhadas do SensingBee](images/pipeline_3d_layers.png)`**.
   - Explicar de forma visual e intuitiva que cada linha pontilhada vertical representa **um único ponto/quadrado da cidade** reunindo as 4 camadas empilhadas (1. Sensores e vias → 2. Densidade urbana → 3. Poluição estimada → 4. Margem de erro e 5 novos sensores sugeridos).
   - Diagrama Mermaid simplificado em **português claro** (4 blocos: `1. Dados & Checagem de Qualidade` → `2. Mapa Urbano & Vizinhança` → `3. Treino e Teste em Bairros Escondidos` → `4. Mapa Final, Confiança e Novos Sensores`) — removendo nomes internos de código (`cKDTree`, `kNN-RFSI`, `rotate_shift`, `OOF`, `MAD/IQR`).
4. **Seção 3 — Por que Usar o Mapa da Cidade (e Como Provar que Ele Ajuda de Verdade):**
   - Explicar intuitivamente por que **densidade suave de vias/locais por km²** funciona melhor do que contagem rígida por quadrado (um cruzamento a 10 m da borda ainda influencia o quarteirão vizinho; além disso, buscamos vias numa margem externa além do limite da cidade para não subestimar bairros de borda).
   - Apresentar o **Teste do Mapa Deslocado (Placebo Espacial)** em linguagem direta: *"Se pegarmos exatamente o mesmo desenho das avenidas e o deslocarmos para o lugar errado, um modelo honesto perde precisão — mas um modelo que só decorou posições continua acertando."*
   - Inserir **`![Teste do Mapa Deslocado vs Mapa Real](images/kde_vs_fake_map_3d.png)`**.
   - Destacar o resultado concreto de Newcastle: **−43% de erro** frente ao mapa deslocado (`12.44 → 7.03 µg/m³`).
   - Diagrama Mermaid simples e claro comparando os 4 cenários (`Sem Mapa`, `Mapa Deslocado (Placebo)`, `Contagem Simples`, `Densidade Suave Real`).
5. **Seção 4 — Como Evitamos "Cola" nos Testes (Por que Validação Aleatória Engana):**
   - Analogia intuitiva: testar um modelo misturando leituras aleatórias do mesmo sensor ou de sensores colados é como dar a prova com gabarito para o aluno.
   - Explicar como o SensingBee esconde **sensores inteiros e bairros inteiros** antes de ajustar qualquer parâmetro (inclusive o raio de suavização do mapa).
   - Diagrama de sequência Mermaid reescrito em português limpo (sem `cKDTree(T_k)` ou `h*_k` crus).
   - Nota de confiança legível: *"Garantia automática nos testes de software: alterar um sensor de teste em +100.000 gera variação exatamente zero (0,0) no treino e na previsão daquele sensor."*
6. **Seção 5 — Saber Onde Confiar (e Onde Instalar os Próximos Sensores):**
   - Explicar as 3 perguntas práticas que um gestor urbano faz:
     1. *Qual a margem de erro em cada bairro?* → Faixa de confiança calibrada de 90% (estreita perto dos sensores, larga onde há poucos sensores).
     2. *Onde o modelo está extrapolando demais?* → Zona de baixa confiabilidade (*Area of Applicability — AoA*, introduzida gentilmente aqui).
     3. *Se eu tiver orçamento para 5 novos sensores, onde colocá-los?* → Seleção passo a passo priorizando alta incerteza, distância dos sensores atuais e áreas fora da zona confiável, mantendo espaçamento mínimo entre eles.
   - Inserir **`![Confiança 90% e 5 melhores locais para novos sensores](images/uncertainty_placement_3d.png)`**.
7. **Seção 6 — Detalhes Técnicos (Para Pesquisadores & Engenheiros):**
   - Claramente rotulada como referência técnica aprofundada! Aqui sim entram, organizados e explicados:
     - **Fórmula da intensidade KDE em pontos/km²** ($\hat{\lambda}_h(x)$), margem de borda (`margin_m >= 3.5 × h_max`), seleção de raio $h^* \in \{100, 300, 1000\}$ m via *Nested Spatial CV*, e controle de `rotate_shift` / `toroidal_shift`.
     - **Modelos comparados:** `IDW`, `Ordinary Kriging`, `RFSI`, `HistGradientBoosting` e `Regression-Kriging`.
     - **Métricas de avaliação & incerteza:** `Spatial Block CV`, `LOSO`, `Moran's I`, `Split Conformal Prediction`, `PICP / MPIW`, `Dissimilarity Index (DI)` / `AoA`.
     - **Tabela do `GeoDataFrame` Unificado no Grid** (`EPSG:32630`, exportação `.gpkg` e `.geojson` para QGIS).
     - **Comandos de Reprodução** (regenerar as 4 figuras e rodar `scripts/run_newcastle_study.py`).
8. **Seção 7 — Referências & Origem da Abordagem:**
   - Citar formalmente o artigo **Geohunter** (*Araujo, A., Valle, J. M., & Cacho, N., KDIR 2020 — Geographic Feature Engineering with Points-of-Interest from OpenStreetMap*) explicando em 1 frase que ele inspirou a representação contínua de densidade de POIs urbanos no SensingBee.
   - Citar **Area of Applicability (AoA)** (*Meyer & Pebesma, 2021, Methods in Ecology and Evolution*).

---

## 6. Synchronized Structure for `README.md`

Update `README.md` so it aligns 100% with the revised guide AND the **new map-first web dashboard**.

### Concrete Updates Required in `README.md`
1. **Hero Block (Top of README):**
   - Plain-language tagline (no `Geohunter KDE` jargon in the first sentence!):
     > *Transforme leituras esparsas de sensores urbanos em mapas contínuos de qualidade do ar e microclima — com margem de erro calibrada, verificação rigorosa de que o mapa da cidade ajuda de verdade e recomendações de onde instalar novos sensores.*
   - **Prominent Live Demo Badge / CTA Link right under the tagline:**
     - `[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-adaj.github.io%2Fsensingbee-0d9488?style=for-the-badge)](https://adaj.github.io/sensingbee/)`
     - Direct sentence: **`Experimente agora no navegador (sem instalar nada): https://adaj.github.io/sensingbee/`**
   - **Hero Image:** Swap `docs/images/pipeline_3d_layers.png` for the new 5-second overview **`docs/images/how_it_works_overview.png`**, with a clear link right below to [`docs/GUIDE.md`](docs/GUIDE.md) (*"Guia Ilustrado Completo — com visões 3D, teste do mapa deslocado e detalhes técnicos"*).
2. **Seção "O que o SensingBee faz" (Plain-Language Bullets):**
   - Rewrite the 6 feature bullets cleanly in accessible Portuguese (using the glossary in Section 3 — e.g., *"Contexto urbano do OpenStreetMap com teste do mapa deslocado (placebo)"* instead of *"Motor Geohunter KDE (`sensingbee.kde`)"*, keeping module names subtle or in parentheticals).
3. **Seção "Explorando o Dashboard Interativo (Map-First UI)" — FULL SYNC WITH ACTUAL `index.html`:**
   Replace the outdated sidebar walkthrough with the exact redesigned layout:
   - **Barra superior minimalista (52 px):**
     - À esquerda: seletor rápido de **Dataset / Variável** (ex.: `newcastle-demo / NO2`, `PM2.5`, `Temperature`, `Humidity`).
     - À direita: botões **`Configure`** (configurar experimento), **`Data`** (qualidade dos dados e upload), menu **`Export`** (`Download GeoJSON` pronto para QGIS + `Download Spec / JSON`) e indicador de conexão **`Static Demo`** / **`Live API`**.
   - **Faixa editorial de resumo (1 linha):** logo abaixo do cabeçalho, destaca automaticamente o melhor modelo, o erro em bairros escondidos, o veredito da geografia e eventuais alertas de qualidade.
   - **Palco principal do mapa em largura total (Hero Map):**
     - **Seletor de superfície (canto superior esquerdo):** **`Interpolation`** (mapa previsto), **`Uncertainty`** (largura da faixa de confiança), **`Reliability`** (zona confiável / AoA) e **`Urban KDE`** (densidade urbana do OpenStreetMap por categoria).
     - **Estilo de visualização e camadas (canto superior direito):** alternância **`Contour | Grid`** (contornos suaves preenchidos ou células discretas do grid), menu **`Layers`** (`Isolines`, `Sensors`, `AoA Mask`, `New Sensors`, `City Boundary`) e controles de zoom/centralização.
     - Passe o cursor sobre qualquer ponto para ver valor estimado, faixa de 90% de confiança, confiabilidade e densidade urbana; use rolagem para zoom e arraste para navegar.
   - **Gaveta lateral deslizante (Slide-Over Drawer — aberta por `Configure` ou `Data`):**
     - Aba **`Configure`:** escolha snapshot, modelos (`IDW`, `Ordinary Kriging`, `RFSI`, `HistGB Spatial`, `Regression Kriging`), estratégia de validação (`Spatial Block CV`, `LOSO`, `Random K-Fold`), modo de contexto urbano (`KDE Density`, `Cell Count`, `Fake Map Control`, `No Geography`), resolução do grid, nível de confiança e número de novos sensores sugeridos.
     - Aba **`Data Quality`:** faça **`Upload CSV / GeoJSON`** dos seus próprios sensores (com `Live API` conectado), restaure o demo de Newcastle e inspecione diagnósticos de espaçamento, leituras suspeitas e outliers.
   - **Relatório científico em 3 abas abaixo do mapa:**
     1. **`Geography Check`** *(aba padrão)*: veredito automático do teste do mapa real vs. mapa deslocado (placebo) + principais variáveis que explicam o mapa.
     2. **`Model Benchmark`**: tabela comparativa de erro, cobertura de incerteza e aviso automático caso a validação aleatória mascare vazamento espacial.
     3. **`Sensor Expansion`**: tabela ranqueada dos melhores locais para novos sensores (clicar numa linha destaca o pino no mapa) + curva de degradação por escassez de sensores.
4. **Seção "Como Rodar Localmente" & "GitHub Pages":**
   - Keep the super clear step-by-step instructions (`venv`/Conda, `sensingbee-ui` or `PYTHONPATH=src python3 -m sensingbee.api.app`, `http://127.0.0.1:8000`, plus Static Demo vs. Live API hybrid mode on `https://adaj.github.io/sensingbee/`).
   - Check the git branch note: keep it accurate or generic so it works cleanly both during `refactor/v2-core-and-ui` and after merge to `master`.
5. **Estrutura do Repositório, Notebook, Testes & Referências:**
   - Update `docs/images/` comment to note the 4 figures (`how_it_works_overview.png` + 3 revised 3D figures).
   - Keep the clean **Referências** block citing Araujo, Valle & Cacho (KDIR 2020 — *Geohunter*) and Meyer & Pebesma (2021 — *AoA*).

---

## 7. Verification Checklist for Downstream Agents

Before marking work complete, downstream agents must verify:
- [ ] **Zero unexplained jargon in any PNG:** search `scripts/generate_guide_figures.py` to confirm `Geohunter`, `rotate_shift`, `sjoin`, `regression_kriging`, `h*=`, `EPSG:`, `UTM Easting`, `AoA` (without plain label) do NOT appear in figure titles, axes, or legends.
- [ ] **Visual inspection of all 4 PNGs via `read_file`:**
  - `docs/images/how_it_works_overview.png`: crisp 4-panel progression, zero label collisions, clean arrows `1 → 2 → 3 → 4`, readable colorbars.
  - `docs/images/pipeline_3d_layers.png`: zero overlap on right labels/axes, vertical line callout present, all 5 stars crisp and visible.
  - `docs/images/kde_vs_fake_map_3d.png`: sensors clearly visible ON TOP of surfaces in Panels 1–2, green `−XX% error vs. placebo` callout cleanly placed in Panel 3.
  - `docs/images/uncertainty_placement_3d.png`: Panel A has non-negative NO₂ band + clear narrow/wide callouts; Panel B has unclipped Z-axis label + all 5 stars `#1`–`#5` completely unobstructed.
- [ ] **`docs/GUIDE.md` audit:** embeds all 4 PNGs with plain Portuguese explanations, keeps technical formulas/terms cleanly isolated in Section 6 (*Detalhes Técnicos*) and Section 7 (*Referências*).
- [ ] **`README.md` audit:** links `https://adaj.github.io/sensingbee/` prominently at the top, embeds `docs/images/how_it_works_overview.png`, and matches every header button, map toggle (`Contour | Grid`), drawer tab (`Configure` / `Data Quality`), and report tab (`Geography Check` / `Model Benchmark` / `Sensor Expansion`) in `src/sensingbee/ui/static/index.html`.
