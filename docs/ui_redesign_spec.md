# SensingBee UI Redesign Specification — Map-First Scientific Workbench

**Status:** Approved Redesign Blueprint  
**Target Files (for implementer):** `src/sensingbee/ui/static/index.html`, `styles.css`, `app.js`, `charts.js`, `map.js`  
**Design North Star:** Felt (cartographic restraint), Observable (calm data notebooks), NYT Graphics (editorial hierarchy), Linear (precision chrome)

---

## 1. Brutal Critique of Current UI ("Why It Feels Like AI Slop")

The current interface has real scientific substance underneath (nested spatial CV, Geohunter Fake Map placebos, conformal prediction intervals, AoA hatching, contourf rendering), but its presentation suffers from classic LLM-generated dashboard tropes: **everything is visible at once, everything is inside a bordered card, and nothing has visual hierarchy.**

Below are the **8 concrete defects** verified directly in `index.html`, `styles.css`, `app.js`, and `charts.js`:

### 1.1 Permanent 344px Left Wall of 18+ Form Inputs & Raw Diagnostics
* **Where:** `.workbench` (`grid-template-columns: 344px minmax(0, 1fr)`), `.sidebar` (`index.html:77–238`).
* **Why it fails:** On a 1440px display, a full quarter of the viewport is permanently locked behind **two `<details open>` accordions**. The top accordion (`#diagnostics-panel`) dumps 6 boxed stat tiles, 2 CRS pills, and a raw WGS84 bounding-box string that a researcher checks *once per dataset*. Below it, `#experiment-form` stacks **18 controls** (2 selects, 5 boxed model checkboxes, 2 CV inputs, 3 Geohunter inputs, 6 toggle switches, and 4 numeric inputs) before `#btn-run-experiment` ever appears below the fold.
* **Impact:** The single most frequent interaction—switching `NO2 → PM2.5 → Temperature → Humidity`—requires scrolling inside a cramped sidebar, changing `#cfg-variable`, scrolling past 15 more parameters, and hitting submit.

### 1.2 ~380px of Above-the-Fold Chrome Starving the Map
* **Where:** `.topbar` + `.summary-strip` (4 `.kpi-card` boxes) + `#summary-notes` + `#geo-warnings-ribbon` + `.map-toolbar` (`index.html:10–350`).
* **Why it fails:** Before a single pixel of spatial data renders, the user has to visually parse a 2-line header, 4 rectangular KPI boxes (which wrap into 2×2 rows below `1180px`, consuming ~220px), a blue-bordered notes ribbon, an amber-bordered warning ribbon with exclamation circles, and a wrapping grey map toolbar. Meanwhile, `.map-viewport` is hard-capped at `height: 500px` (`styles.css:879`).
* **Impact:** The hero artifact—the interpolated city map—is pushed halfway down the screen and clipped on standard 13"–14" laptops.

### 1.3 Overloaded 15-Control Map Toolbar That Wraps Into Double Rows
* **Where:** `.map-toolbar` (`index.html:285–350`).
* **Why it fails:** A single grey strip holds **4 verbose layer tabs** (`Predicted Surface`, `Uncertainty Width (CI)`, `Area of Applicability (AoA)`, `KDE Density (pts/km²)`), a conditional KDE dropdown, **2 render-mode buttons** (`Contour`, `Grid`), **5 pill-shaped checkbox chips** with colored dots (`Isolines`, `Sensors`, `AoA Mask`, `New Sensors`, `City Boundary`), and **3 zoom buttons** (`+`, `−`, Reset).
* **Impact:** 14–15 clickable targets compete at identical visual weight and wrap unpredictably across 2–3 rows on laptop screens.

### 1.4 Card-in-Card Nesting & Multi-Color "Badge Soup"
* **Where:** `styles.css` (`--accent` blue, `--emerald`, `--amber`, `--rose`, `--teal`, purple, orange) + `charts.js` + `index.html`.
* **Why it fails:** Cards sit inside cards everywhere: `.model-option` white cards inside grey `.form-fieldset` inside `.card`; `.diag-stat` boxes inside `.card`; `.leakage-card` mini-cards inside `.leakage-banner` inside `.analytics-card`; `.verdict-chip` pills inside `.verdict-banner` inside `.analytics-card`. Seven competing accent hues fire simultaneously (royal blue, emerald, teal, amber, orange, rose, purple), and tables stamp redundant grey `Spatial Block CV` badges on *every single row*.
* **Impact:** The eye has nowhere to rest; high-priority scientific findings look identical to decorative metadata.

### 1.5 No 3-Second Entry Point or Editorial Takeaway
* **Where:** `.summary-strip` (`index.html:243–278`) vs. `#pane-geo-ablation` (`index.html:419–426`).
* **Why it fails:** A Smart Cities researcher opening the page cannot answer two basic questions in 3 seconds: *(1) What variable/city am I looking at and how accurate is it? (2) Did real urban geography actually beat the Fake Map placebo?* The answer is fragmented across 4 KPI boxes, 2 ribbons, and buried inside Tab 2 below the fold.

### 1.6 Five Fragmented Analytics Tabs with Meaningless Count Badges
* **Where:** `.analytics-tabs` (`index.html:389–410`).
* **Why it fails:** Five tabs (`Model Benchmark [4]`, `Geo Ablation (Geohunter Control) [4]`, `Feature Importance [15]`, `Sparsity Stress-Test [0]`, `Sensor Placement [5]`) split tightly coupled analytical questions apart:
  * *Geo Ablation* and *Feature Importance* answer the same question ("Does urban geography work, and which urban features drive it?"), yet are isolated in separate tabs.
  * *Sensor Placement* and *Sparsity Stress-Test* are both network-design diagnostics, yet sit in separate tabs.
  * Every tab wears a noisy numeric pill (`tab-badge`) that adds clutter without insight.

### 1.7 Flat, Undifferentiated Topbar Mixing Primary & Rarely-Used Actions
* **Where:** `.topbar` (`index.html:10–73`).
* **Why it fails:** The brand includes a noisy `v2.0` amber pill and a 5-word subtitle. Six equal-weight controls (`Live API`, `Dataset`, `Newcastle Demo`, `Upload Dataset`, `GeoJSON`, `Spec / JSON`) crowd the right side, while the most frequently changed control (**Target Variable**) is completely absent from the header. Additionally, changing `#dataset-select` (`app.js:684`) does not auto-run the experiment, leaving stale map data on screen.

### 1.8 Heavy Map Chrome & Academic-Jargon Button Copy
* **Where:** `.map-legend` (`index.html:363–379`), `.layer-tabs`, `.leakage-banner` (`charts.js:343–356`).
* **Why it fails:** The 232px legend card renders static symbol keys (`Sensor`, `Suggested`, `Outside AoA`) even when those layers are hidden. Button labels read like schema field names (`Uncertainty Width (CI)`, `Run Geo Ablation (KDE vs. Count vs. Fake Map)`). And `#leakage-banner` shouts in bright orange (`#fff7ed` + `#ea580c` border) above the benchmark table on *every* run, even when leakage is minor.

---

## 2. Strict Information Architecture Inventory

Every existing UI control, KPI, ribbon, and panel is ruthlessly classified into **CUT**, **DEMOTE TO DRAWER / POPOVER**, **KEEP PRIMARY**, or **ELEVATE**.

**First-Paint Budget Rule:** On initial load (1440×900), the user sees **only**:
1. A calm 52px header (Brand, Dataset, Variable, Configure, Data, Export, Mode dot).
2. A 1-line editorial takeaway strip (38px).
3. A full-bleed Hero Map Canvas (≥ 68vh) with minimal floating corner controls.
4. The top edge of the calm Editorial Report below the fold.

### 2.1 Complete Element Classification Matrix

| Current Element / ID | Decision | New Location & Behavior | Rationale |
| :--- | :--- | :--- | :--- |
| `.version-badge` (`v2.0`) | **CUT** | Removed | Visual noise; version belongs in `/api/health` or Backend Modal only. |
| `.brand-subtitle` | **CUT** | Removed | Redundant marketing copy pushing header height up. |
| `.summary-strip` (4 `.kpi-card` boxes) | **CUT** (Distilled) | Replaced by **1-line Editorial Takeaway Strip** (`#takeaway-strip`) above map | Eliminates ~120–220px of card bloat; turns raw KPI fragments into 1 scannable finding. |
| `#summary-notes` ribbon | **CUT** | Distilled into Takeaway Strip / Model Benchmark footnote | Eliminates blue-bordered banner stack above map. |
| `#geo-warnings-ribbon` | **DEMOTE** | Collapsed into a single quiet amber indicator pill (`! 1 note`) at the right end of `#takeaway-strip` (only when `geo_warnings.length > 0`); opens popover / Drawer Diagnostics | Stops full-width yellow banners from shoving the map down on first paint. |
| `.tab-badge` (all 5 count pills) | **CUT** | Removed | Row counts on tab labels are pure badge soup. |
| `#cfg-variable` (Target Variable) | **ELEVATE** | Moved **directly into the Top Header** beside `#dataset-select`; changing it triggers immediate `executeExperiment(true)` | Turns the #1 exploration workflow (`NO2 / PM2.5 / Temp / Humidity`) into a 1-click action. |
| `#dataset-select` | **KEEP PRIMARY** | Clean borderless inline selector in Top Header; changing it auto-runs `selectDatasetById(id, true)` | Eliminates stale-map confusion after switching datasets. |
| `#btn-backend-mode` (`Live API` / `Static Demo`) | **KEEP PRIMARY** (Simplified) | Subtle text + 7px status dot at far right of Header (no heavy pill border/fill); opens `#backend-modal` | Preserves hybrid static/live visibility without screaming in emerald/amber. |
| `#btn-export-geojson` + `#btn-export-json` | **DEMOTE TO POPOVER** | Consolidated into a single compact `Export ▾` menu button in Header containing both `#btn-export-geojson` and `#btn-export-json` | Cuts header buttons in half while keeping 2-click export. |
| `#btn-open-upload` + `#btn-load-demo` | **DEMOTE TO DRAWER / MENU** | Accessible via Header `Data` button (opens Slide-Over Drawer → **Data Quality** tab, which places `Upload Custom Dataset` & `Reset Newcastle Demo` right at the top) | Researchers inspect diagnostics & upload data occasionally; shouldn't clutter the primary bar. |
| `#diagnostics-panel` (entire Data Quality accordion) | **DEMOTE TO DRAWER** | **Drawer Tab 2: Data Quality** (clean hairline key-value grid, no nested stat boxes) | Nothing is lost, zero clutter on first paint. |
| `#experiment-form` (all 17 advanced parameters + `#btn-run-experiment`) | **DEMOTE TO DRAWER** | **Drawer Tab 1: Configure** (closed by default!), opened via Header `Configure` button; sticky bottom `Run Experiment` button | Frees 344px of horizontal space so the map spans full width. |
| `.layer-tabs` (`prediction`, `uncertainty`, `aoa`, `kde`) | **KEEP PRIMARY** (Relabeled & Floated) | Compact floating segmented pill at **top-left of map canvas** with crisp 1–2 word labels: `Interpolation`, `Uncertainty`, `Reliability`, `Urban KDE` | Shorter labels eliminate toolbar wrapping; floating directly on the map feels native and cartographic. |
| `#kde-layer-select` (`#kde-layer-select-wrap`) | **KEEP PRIMARY** (Contextual) | Appears inline right next to the floating layer pill **only** when `Urban KDE` is active | Zero visual footprint when viewing Interpolation / Uncertainty / Reliability. |
| `.render-mode-group` (`Contour` \| `Grid`) | **KEEP PRIMARY** (Floated) | Compact segmented toggle at **top-right of map canvas** | Core cartographic rendering toggle; belongs on the map frame. |
| `.overlay-toggles` (5 `.chip-toggle` pills: `ov-contours`, `ov-sensors`, `ov-aoa-mask`, `ov-recommended`, `ov-boundary`) | **DEMOTE TO POPOVER** | Single compact `Layers` icon+label button at **top-right of map canvas** opening a clean floating checklist popover | Removes 5 noisy checkbox pills from permanent view while keeping instant 1-click toggling. |
| `.zoom-controls` (`+`, `−`, Reset) | **KEEP PRIMARY** (Floated) | Slim vertical or horizontal icon group at **top-right of map canvas** | Standard map affordance. |
| `#map-scale-bar` | **KEEP PRIMARY** | **Bottom-left of map canvas**, minimal hairline bar | Zero collision with top-left layer pill. |
| `#map-legend` | **KEEP PRIMARY** (Refined) | **Bottom-right of map canvas**, slimmer card (`204px`), hide inactive overlay keys | Cleaner visual weight; lets more map pixels breathe. |
| `#pane-geo-ablation` (Geohunter Placebo) | **ELEVATE** | **Report Tab 1 (Default Active Tab)**: `Geography Check` — 1-sentence verdict + clean 4-row table paired side-by-side with Feature Importance | Leads with SensingBee's signature scientific contribution. |
| `#feature-importance-container` | **MERGE / ELEVATE** | Paired right beside `#geo-ablation-container` inside **Tab 1 (`Geography Check`)** on `≥ 960px` screens (stacked on mobile) | Answers "Did geography help?" and "Which features mattered?" in one unified view. |
| `#pane-benchmark` + `#leakage-banner` | **KEEP PRIMARY** (Refined) | **Report Tab 2**: `Model Benchmark` — Tufte hairline table; `#leakage-banner` moved *below* table as a calm footnote and **only displayed when RMSE optimism > 5%** | Eliminates permanent orange alarm box; maximizes table scannability. |
| `#pane-placement` + `#sparsity-chart-container` | **MERGE** | **Report Tab 3**: `Sensor Expansion` — Ranked placement table (left) + Sparsity Degradation curve (right) | Unifies active sensor-network planning into a single cohesive spread. |

---

## 3. Target Editorial Layout Blueprint

### 3.1 Spatial Wireframe (Desktop ≥ 1200px)

```text
+---------------------------------------------------------------------------------------------------+
| [Hex] SensingBee  |  Newcastle Demo ▾  /  NO2 ▾           [Configure]  [Data]  [Export ▾]  ● Live |  52px
+---------------------------------------------------------------------------------------------------+
| NO2 · Regression Kriging (R² 0.71, Spatial Block CV) · Real OSM KDE beats Fake Map by −5.42 RMSE  |  38px
|                                                                             [AoA 92% · h* 300m]   |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [Interpolation | Uncertainty | Reliability | Urban KDE] [Food & Drink ▾]                         |
|                                                         [Contour | Grid]  [Layers ▾]  [+ | − | ⌖] |
|                                                                                                   |
|                                                                                                   |
|                                   HERO INTERACTIVE MAP CANVAS                                     |
|                                        (min-height: 68vh)                                         |
|                                   Full-width, zero left sidebar                                   |
|                                                                                                   |
|                                                                                                   |
|                                                                                                   |
|  [ 1 km |____| ]                                                       [ Predicted NO2          ] |
|                                                                        [ ██████████████████████ ] |
|                                                                        [ 12.4     28.1     46.8 ] |
+---------------------------------------------------------------------------------------------------+
      ↓  Scroll (editorial report header peeks cleanly above the fold on 900px+ screens)

      Geography Check        Model Benchmark        Sensor Expansion
      ──────────────────────────────────────────────────────────────────────────────────────

      ● Real urban geography verified — OSM KDE (h* = 300 m) outperforms Fake Map placebo by
        −5.42 RMSE (−18.4%) and No Geography by −4.11 RMSE under Spatial Block CV.

      GEOGRAPHY ABLATION (REGRESSION KRIGING)          TOP DRIVERS (NORMALIZED IMPORTANCE)
      ─────────────────────────────────────────        ─────────────────────────────────────
      Mode            RMSE        R²    Δ Fake         kde_roads_km2       ████████████ 24.1%
      ─────────────────────────────────────────        kde_food_drink_km2  █████████    18.3%
      Real OSM KDE    24.01    0.712    −5.42          nn_val_1            ███████      14.9%
      Cell Count      27.88    0.614    −1.55          dist_nearest_m      █████        10.2%
      Fake Map        29.43±1  0.568       —           aux_pm25            ████          8.4%
      No Geography    28.12    0.601    −1.31
```

### 3.2 Zone-by-Zone Specification

#### Zone A — Single Clean Header (`height: 52px`, sticky)
* **Surface:** `#ffffff`, `border-bottom: 1px solid var(--border)` (`#e2e8f0`), **no box-shadow**.
* **Left Cluster (Context & 1-Click Exploration):**
  1. **Brand Mark:** Minimal 22px geometric hexagon SVG + `SensingBee` (`15px`, `600`, `-0.02em`). No `v2.0` pill, no subtitle.
  2. **Hairline Vertical Separator** (`1px × 18px`, `#e2e8f0`).
  3. **Dataset / Variable Breadcrumb Selector:**
     * `<select id="dataset-select">` (clean ghost select, hover `#f1f5f9`, `13px`, `500`).
     * Subtle slash divider `/` (`#cbd5e1`).
     * `<select id="cfg-variable" name="target_variable" form="experiment-form">` styled as a crisp accented pill-select (`#f0fdfa` subtle hover, `600` weight, `#0f172a` ink) showing `NO2`, `PM2.5`, `Temperature`, `Humidity`.
     * **Interaction Rule:** Changing either `#dataset-select` or `#cfg-variable` immediately runs `executeExperiment(true)` (guarded by `state.isRunning`), giving instant 1-click exploration in both Static Demo and Live API modes.
* **Right Cluster (Progressive Disclosure Controls — max 4 items):**
  1. **`Configure` button** (`#btn-open-config`, ghost/outline with sliders icon): Opens the right Slide-Over Drawer to the **Configure** tab. Shows a tiny subtle dot if non-default parameters were edited.
  2. **`Data` button** (`#btn-open-data`, ghost/outline with database/activity icon): Opens the right Slide-Over Drawer to the **Data Quality** tab (where Upload & Reset Demo also live). If dataset has quality warnings, displays a subtle 6px amber dot—never text badges.
  3. **`Export ▾` popover button** (`#btn-export-menu`, ghost/outline): Toggles a tiny anchored 2-item menu containing `#btn-export-geojson` (`Download GeoJSON`) and `#btn-export-json` (`Download Spec & Result JSON`). Both disable cleanly when `!state.activeResult`.
  4. **Connection Status button** (`#btn-backend-mode`, borderless text button): 7px dot (`#0f766e` for Live API, `#d97706` for Static Demo) + `#backend-mode-label` (`12px`, `#475569`). Opens `#backend-modal`.

#### Zone B — 1-Line Editorial Takeaway Strip (`min-height: 38px`)
* **Position:** Full-width strip directly between Header and Hero Map (`background: #fafafa`, `border-bottom: 1px solid #e2e8f0`, `padding: 8px 20px`).
* **Replaces:** All 4 `.kpi-card` boxes, `#summary-notes`, and `#geo-warnings-ribbon`.
* **Content Structure (`#takeaway-strip`, single horizontal flex row, `justify-content: space-between`, graceful wrap on mobile):**
  * **Left (Editorial Sentence, `13px`):**
    * Format: `<strong>NO2</strong> · Regression Kriging (R² 0.71, RMSE 4.12 · Spatial Block CV) · <span class="takeaway-verdict">Real OSM KDE beats Fake Map by −5.42 RMSE</span>`
    * If Geo Ablation was not run, omit the third clause and show `PICP 91.2% (target 90%)`.
    * If Geo Ablation ran and failed the placebo check, render the third clause in muted amber ink (`#b45309`): `No gain over Fake Map placebo (+0.34 RMSE)`.
  * **Right (Compact Mono Metadata & Optional Warning Trigger, `12px` mono `#64748b`):**
    * `AoA 92.4%` · `h* 300 m` · `38 sensors`
    * **Conditional Warning Trigger:** Only when `result.geo_warnings?.length > 0`, show a quiet inline button (`! 1 warning`, `#b45309` text on `#fffbeb` pill) that opens a small anchored popover listing the warnings. Zero layout jump when absent.

#### Zone C — Hero Map Stage (`height: clamp(480px, 70vh, 760px)`)
* **Container:** Full-bleed edge-to-edge (or `max-width: 100%`, zero outer margin/padding, zero card border-radius, hairline `border-bottom: 1px solid #e2e8f0`). Canvas background: calm neutral `#f1f5f9`.
* **Four-Corner Floating Cartographic Controls** (glassmorphic white `rgba(255,255,255,0.92)`, `backdrop-filter: blur(8px)`, `1px solid rgba(15,23,42,0.10)`, subtle `0 2px 8px rgba(15,23,42,0.06)`):
  1. **Top-Left (`top: 14px; left: 16px`):**
     * **4-Layer Segmented Control** (`.layer-tabs`):
       * `data-layer="prediction"` → **Interpolation**
       * `data-layer="uncertainty"` → **Uncertainty**
       * `data-layer="aoa"` → **Reliability**
       * `data-layer="kde"` → **Urban KDE**
     * **Conditional KDE Category Dropdown (`#kde-layer-select-wrap`):** Appears smoothly to the right of the segmented control *only* when `Urban KDE` is selected (`hidden` otherwise).
  2. **Top-Right (`top: 14px; right: 16px`):**
     * **Render Style Toggle (`.render-mode-group`):** `Contour` | `Grid` (`data-render-style="contour"` / `"grid"`).
     * **`Layers` Popover Button (`#btn-map-layers`):** Compact floating button with layers icon + `Layers`. Clicking toggles a clean 196px floating popover right below it containing the 5 overlay checkboxes (`#ov-contours` Isolines, `#ov-sensors` Sensors, `#ov-aoa-mask` AoA Mask, `#ov-recommended` New Sensors, `#ov-boundary` City Boundary). Closes on outside click or `ESC`.
     * **Zoom Cluster (`.zoom-controls`):** Compact connected pill `[ + | − | ⌖ ]` (`#map-zoom-in`, `#map-zoom-out`, `#map-reset-view`).
  3. **Bottom-Left (`bottom: 16px; left: 16px`):**
     * **Scale Bar (`#map-scale-bar`):** Clean floating translucent strip with crisp 1.5px `#0f172a` bracket line and mono label.
  4. **Bottom-Right (`bottom: 16px; right: 16px`):**
     * **Colorbar Legend (`#map-legend`):** Slim `204px` panel (`padding: 8px 10px`). Displays title (`Predicted NO2`, `90% CI Width`, `Dissimilarity Index`, or `Food & Drink (pts/km²)`), 10px gradient bar (`#legend-gradient-canvas`) with `#legend-aoa-marker` when on `aoa`, min/mid/max mono ticks, and a single muted key row showing *only* active point/mask overlays.
* **Hover Tooltip (`#map-tooltip`):** Keep the crisp dark slate tooltip (`rgba(15,23,42,0.92)`), tighten padding to `8px 10px`, tabular monospace values.

#### Zone D — Slide-Over Drawer (Closed by Default!)
* **Geometry:** Fixed right-side overlay sheet (`width: 392px`, `max-width: 94vw`, `height: 100vh`, `z-index: 60`), white surface (`#ffffff`), crisp `border-left: 1px solid #e2e8f0`, soft left shadow (`-8px 0 28px rgba(15,23,42,0.08)`), subtle scrim (`rgba(15,23,42,0.18)`). Closes on `ESC`, scrim click, or close `×` button.
* **Drawer Header (`height: 52px`, hairline bottom):**
  * Two clean underline tabs:
    * **`Configure`** (active when opened via Header `Configure`)
    * **`Data Quality`** (active when opened via Header `Data`)
  * Close icon button (`×`).
* **Drawer Tab 1 — Configure (`#experiment-form`):**
  * Static-mode note (1 subtle muted line when in Static Demo mode).
  * Organized with **hairline section dividers and `11px` uppercase muted labels**—**NO `<fieldset>` boxes, NO nested white cards around model checkboxes!**
  * Sections (top to bottom):
    1. **Snapshot:** `#cfg-timestamp` select.
    2. **Models (`#cfg-models`):** Clean 5-row vertical checklist (checkbox + bold name + inline muted 3-word note; no borders/cards per row).
    3. **Validation:** 2-column row (`#cfg-cv`, `#cfg-nsplits`).
    4. **Geohunter Urban Context:** `#cfg-geo-mode`, conditional 2-column row (`#cfg-kde-kernel`, `#cfg-kde-bandwidths`), toggles `#cfg-tune-nested` and `#cfg-geo-ablation`.
    5. **Controls & Grid:** Toggles (`#cfg-cross-sensor`, `#cfg-urban`, `#cfg-remove-outliers`, `#cfg-sparsity`) + compact 2×2 numeric inputs (`#cfg-grid-res`, `#cfg-k-neighbors`, `#cfg-confidence`, `#cfg-suggestions`).
  * **Sticky Drawer Footer:** Full-width `#btn-run-experiment` in primary teal (`#0f766e`), label `Run Experiment`. Submitting closes the drawer automatically on desktop so the user immediately sees the map update!
* **Drawer Tab 2 — Data Quality (`#diagnostics-panel`):**
  * **Dataset Action Bar (top):** Compact row with `#btn-open-upload` (`Upload CSV / GeoJSON`) and `#btn-load-demo` (`Reset Newcastle Demo`).
  * **Dataset Identity:** `#diag-dataset-name` (`15px`, `600`) + quiet inline mono CRS text (`#diag-crs-metric` · `#diag-crs-source`)—plain monospace text, **not colored pills**.
  * **Metrics List:** Clean 2-column hairline key-value grid (`Sensors`, `Samples`, `Median Spacing`, `Max Gap`, `Suspect Readings`, `Outliers Flagged`) without inner box borders.
  * **Extent:** `#diag-bbox` mono text.
  * **Quality Warnings (`#diag-warnings`):** Hairline-bordered callout items only if warnings exist; quiet muted checkmark line if clean.

#### Zone E — Calm Editorial Report Below the Map
* **Layout Container:** Centered editorial column (`max-width: 1180px`, `margin: 0 auto`, `padding: 32px 24px 80px`), sitting directly on the `#fafafa` page canvas (**NO outer `.card` wrapper, NO box-shadows**).
* **Tab Strip (`.analytics-tabs`):**
  * Clean borderless horizontal underline tabs separated by a full-width `1px solid #e2e8f0` rule. **Zero numeric `.tab-badge` pills.**
  * Active tab: `#0f172a` `600` ink + `2px solid #0f766e` bottom rule.
  * **3 Tabs (down from 5):**
    1. **`Geography Check`** (`data-tab="geo-ablation"`, **default active**)
    2. **`Model Benchmark`** (`data-tab="benchmark"`)
    3. **`Sensor Expansion`** (`data-tab="placement"`)

##### Tab 1: `Geography Check` (`#pane-geo-ablation`, Default Active)
* **Editorial Verdict Line (top):**
  * Clean full-width callout with a **3px left accent rule** (`#0f766e` verified, `#d97706` caution), light `#ffffff` or `#f8fafc` fill, `padding: 12px 16px`, **no rounded badge soup or multi-chip strip**.
  * Single clear headline + 1 crisp quantitative sentence:
    * *Verified:* **Real urban geography verified.** Under Spatial Block CV, OSM KDE (`h* = 300 m`) reduces Regression Kriging RMSE by **−5.42** (−18.4%) vs. the Fake Map placebo and **−4.11** vs. No Geography.
    * *Caution:* **No reliable gain over Fake Map placebo.** OSM KDE did not outperform spatially-autocorrelated placebo controls; apparent gains may reflect spatial memorization.
* **2-Column Analytical Spread (`grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr)`, `gap: 40px`, stacks `< 960px`):**
  * **Left Column (`#geo-ablation-container`):**
    * Section micro-header: `PLACEBO ABLATION · REGRESSION KRIGING · SPATIAL BLOCK CV` (`11px` uppercase, `#64748b`, `0.06em` tracking).
    * **Uncluttered 4-row Tufte table** for the winning/focus model (`Real KDE`, `Cell Count`, `Fake Map`, `No Geography`), with an optional subtle link `Show all models (N)` if multiple models exist in `geo_ablation`.
    * **Pruned Columns (6 instead of 9):** `Mode`, `RMSE (± std)`, `R²`, `h*`, `Δ vs None`, `Δ vs Fake`. (Drop repetitive `Model` and `CV Strategy` columns when already stated in the micro-header; drop `MAE` to reduce numeric noise.)
    * Styling: horizontal `1px solid #e2e8f0` hairlines only, `11px 10px` cell padding, zero vertical lines, tabular monospace right-aligned numbers. Winning/verified `Real KDE` row gets a `2px solid #0f766e` left indicator and bold RMSE—no full-row green background wash.
  * **Right Column (`#feature-importance-container`):**
    * Section micro-header: `TOP FEATURE DRIVERS` + tiny 2-swatch legend (`Urban KDE` `#0f766e` vs `Spatial / Aux` `#94a3b8` — reduced from 4 rainbow colors to **2 disciplined tones**!).
    * Top 10 horizontal bars (`rowHeight: 26`, `barHeight: 10`, subtle `#f1f5f9` track, crisp right-aligned percentage labels).

##### Tab 2: `Model Benchmark` (`#pane-benchmark`)
* **Section Micro-Header:** `SPATIAL CROSS-VALIDATION BENCHMARK · SPATIAL BLOCK CV` (states CV strategy once so we delete the repetitive per-row CV badge column!).
* **Tufte Benchmark Table (`#benchmark-table-container`):**
  * Columns: `Model`, `RMSE`, `MAE`, `R²`, `Moran's I`, `PICP`, `MPIW`, `Time` (8 crisp columns; `Bias` and `N Eval` either tucked into tooltip or muted secondary metadata).
  * Winning row: crisp `#0f766e` left border + subtle `★` or `Best` plain text tag in `#0f766e`—no emerald pill + neon green row fill.
  * Moran's I elevated autocorrelation: quiet amber dot + tooltip instead of loud `AC` pill.
* **Leakage Footnote (`#leakage-banner`) — Placed *Below* the Table:**
  * **Visibility Rule:** Render **only** when at least one compared model has `rmseDropPct > 5%` (meaningful spatial leakage). If leakage is negligible or absent, keep `#leakage-banner` hidden.
  * **Styling:** Restrained editorial note (`border-left: 2px solid #d97706`, `#fafafa` background, `padding: 10px 14px`) with 1 concise sentence explaining the optimism bias and a compact inline list (`Regression Kriging: 24.01 Spatial vs 16.20 Random (−32.5% optimistic)`). Replaces the loud orange card grid.

##### Tab 3: `Sensor Expansion` (`#pane-placement`)
* **2-Column Analytical Spread (`grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr)`, `gap: 40px`, stacks `< 960px`):**
  * **Left Column (`#placement-table-container`):**
    * Section micro-header: `RECOMMENDED MONITORING SITES · CLICK ROW TO FOCUS MAP`.
    * Clean Tufte table: `#` (amber circular marker matching the map pin `#d97706`), `Coordinates (Lat, Lon)` merged into 1 compact mono column, `CI Width`, `Nearest Gap`, `Score`, `AoA` (plain colored text: `Outside AoA` in `#b45309` or `In AoA` in `#64748b`—no red/green badges).
    * Clicking any row smoothly scrolls up and pans/highlights that pin on the map (`mapRenderer.highlightRecommendation(rank, true)`).
  * **Right Column (`#sparsity-chart-container`):**
    * Section micro-header: `SPARSITY DEGRADATION CURVE (RMSE VS. RETAINED SENSORS)`.
    * Clean inline SVG chart: light `#e2e8f0` horizontal gridlines only, crisp `2px` series lines using restrained palette (`#0f766e` winning model, `#475569` / `#94a3b8` / `#d97706` others), generous margins.
    * **Improved Empty State:** When sparsity was not run, show a calm 1-line note with a direct inline button (`Enable & run sparsity test`) that toggles `#cfg-sparsity = true` and runs immediately—instead of a dead-end grey dashed box telling the user to hunt in a sidebar!

### 3.3 Responsive Breakpoints

| Viewport | Layout Adaptation |
| :--- | :--- |
| **`≥ 1200px`** (Desktop) | 52px header, 38px takeaway strip, `70vh` full-width map, 2-column report spreads (`max-width: 1180px`), 392px slide-over drawer. |
| **`768px – 1199px`** (Tablet / Small Laptop) | Header stays single row (dataset select shrinks to `max-width: 160px`, `Configure`/`Data` stay compact); map `66vh`; report spreads collapse to 1 column below `960px`. |
| **`< 768px`** (Mobile) | Header wraps cleanly into 2 tight rows (Brand + Mode on row 1, Dataset/Variable + Drawer triggers on row 2); map `58vh` with compact icon-only zoom and shortened layer labels; drawer opens full-width (`100vw`). |

---

## 4. Visual Design System Tokens

### 4.1 Color Palette (Strict Two-Accent Discipline)

Every decorative rainbow accent is eliminated. The entire application uses **calm neutral ink/paper surfaces**, **ONE primary scientific accent (Deep Teal)**, and **ONE restrained cartographic highlight (Amber)** reserved strictly for suggested sensor pins and genuine warnings.

```css
:root {
  /* Surfaces */
  --bg-canvas:        #fafafa;   /* Calm off-white editorial page canvas */
  --bg-surface:       #ffffff;   /* Crisp white header, drawer, map popovers */
  --bg-subtle:        #f1f5f9;   /* Map viewport backdrop, hover states, input tracks */
  --bg-glass:         rgba(255, 255, 255, 0.92); /* Floating map controls */

  /* Hairlines & Borders */
  --border-hairline:  #e2e8f0;   /* Primary structural dividers (1px only) */
  --border-strong:    #cbd5e1;   /* Input borders, interactive outlines */

  /* Typography Ink */
  --ink-primary:      #0f172a;   /* Headings, primary data, active tabs */
  --ink-secondary:    #475569;   /* Body copy, table labels, secondary controls */
  --ink-muted:        #64748b;   /* Micro-headers, units, footnotes, inactive tabs */

  /* Primary Scientific Accent (ONE accent only) */
  --accent:           #0f766e;   /* Deep Teal: Primary CTA, active tab rule, verified signal, KDE bars */
  --accent-hover:     #115e59;
  --accent-tint:      #f0fdfa;   /* Ultra-subtle hover/selected tint */

  /* Restrained Semantic Highlights */
  --amber:            #d97706;   /* Reserved strictly for: recommended sensor pins & caution notes */
  --amber-ink:        #b45309;
  --amber-tint:       #fffbeb;
  --danger:           #b91c1c;   /* Form validation errors & outside-AoA hatch only */
  --danger-tint:      #fef2f2;

  /* Elevation (Flat-first, minimal floating depth only) */
  --shadow-float:     0 2px 10px rgba(15, 23, 42, 0.07);  /* Map floating controls & popovers */
  --shadow-drawer:    -8px 0 28px rgba(15, 23, 42, 0.09); /* Slide-over drawer */
  --shadow-modal:     0 16px 40px rgba(15, 23, 42, 0.14); /* Upload / Backend modals */

  /* Radii (Tight, technical precision — no bubbly 16px cards) */
  --radius-sm:        4px;
  --radius-md:        6px;
  --radius-lg:        8px;
  --radius-pill:      999px;     /* Used ONLY for toggle switches & tiny status dots */
}
```

### 4.2 Typography & Spacing Scale

```css
:root {
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;

  /* Type Scale */
  --text-xs:   11px;   /* Micro-headers (uppercase, 0.06em tracking), map ticks */
  --text-sm:   12px;   /* Controls, legend labels, secondary metadata */
  --text-base: 13.5px; /* Tables, takeaway sentence, form inputs */
  --text-md:   15px;   /* Brand title, section headings, modal titles */

  /* Spacing Rhythm (4px base) */
  --sp-1: 4px;
  --sp-2: 8px;
  --sp-3: 12px;
  --sp-4: 16px;
  --sp-5: 20px;
  --sp-6: 24px;
  --sp-8: 32px;
  --sp-10: 40px;
}
```

* **Tabular Numerals:** Every numeric table cell, coordinate, RMSE, R², and legend tick MUST use `font-family: var(--font-mono); font-variant-numeric: tabular-nums;`.
* **Line Height:** `1.5` for editorial verdicts and notes; `1.35` for dense tabular rows.

### 4.3 Anti-AI-Slop Checklist (Mandatory Gate Before Merging Redesign)

Every PR implementing this spec must pass all **10 checks**:

- [ ] **Zero permanent sidebars:** Map canvas spans `100%` viewport width on first paint.
- [ ] **Zero KPI card rows:** No `.summary-strip` / `.kpi-card` 4-box grid above the map.
- [ ] **Above-the-fold chrome ≤ 95px:** Header (`52px`) + Takeaway strip (`~38px`) leaves `≥ 68vh` for the map immediately.
- [ ] **Zero card-in-card nesting:** No bordered boxes inside bordered cards (no `<fieldset>` frames, no boxed model checkboxes, no mini-cards inside warning banners).
- [ ] **Zero badge soup:** No `v2.0` pill, no tab count pills, no per-row CV strategy badges in tables, no multi-chip verdict bars.
- [ ] **Two-accent discipline:** Only `#0f766e` (teal) + `#d97706` (amber for sensor pins/warnings) on neutral `#fafafa`/`#ffffff`/`#0f172a` surfaces. No royal blue, no neon emerald rows, no bright orange alarm boxes.
- [ ] **1-click variable exploration:** Switching `NO2 / PM2.5 / Temperature / Humidity` in the header updates the map and report with a single click.
- [ ] **3-tab editorial report:** `Geography Check` (default, paired with Feature Importance), `Model Benchmark` (Tufte table + conditional leakage footnote), `Sensor Expansion` (placement table + sparsity curve).
- [ ] **Clean 4-corner map overlays:** Layer switcher top-left, `Contour | Grid` + `Layers ▾` + Zoom top-right, Scale bottom-left, Legend bottom-right—zero overlap at `1280×800` and `1440×900`.
- [ ] **All automated tests pass:** `pytest tests/test_api_and_ui.py` passes green including all DOM ID assertions and `node --check`.

---

## 5. Compatibility Contract for `tests/test_api_and_ui.py` & JS Modules

To guarantee zero regressions across both the Python test suite and the browser runtime, the redesign MUST honor the following DOM contract.

### 5.1 Hard-Asserted Tokens in `tests/test_api_and_ui.py` (MUST Preserve Verbatim)

`test_ui_static_assets_serving` explicitly checks `index.html` for every token below:

| Required Token in `index.html` | Placement in Redesigned Layout |
| :--- | :--- |
| `SensingBee` | Header brand title (`<h1>SensingBee</h1>`) |
| `/static/app.js` | `<script type="module" src="/static/app.js"></script>` |
| `id="cfg-geo-mode"` | Slide-Over Drawer → Tab 1 (`Configure`) → `<select>` |
| `id="cfg-kde-kernel"` | Slide-Over Drawer → Tab 1 (`Configure`) → `<select>` |
| `id="cfg-kde-bandwidths"` | Slide-Over Drawer → Tab 1 (`Configure`) → `<input type="text">` |
| `id="cfg-tune-nested"` | Slide-Over Drawer → Tab 1 (`Configure`) → `<input type="checkbox">` |
| `id="cfg-geo-ablation"` | Slide-Over Drawer → Tab 1 (`Configure`) → `<input type="checkbox">` |
| `data-layer="kde"` | Floating top-left map segmented control → `Urban KDE` button |
| `id="kde-layer-select"` | Floating top-left map contextual `<select>` (shown when `Urban KDE` active) |
| `data-tab="geo-ablation"` | Editorial Report → Tab 1 (`Geography Check`) button |
| `id="pane-geo-ablation"` | Editorial Report → Tab 1 panel (default visible) |
| `id="geo-ablation-container"` | Left column inside `#pane-geo-ablation` |

Additionally, `test_ui_static_assets_serving` and `test_ui_javascript_files_pass_node_syntax_check` require:
* All 5 static assets remain non-empty and served at `/static/{app.js, map.js, charts.js, api.js, styles.css}`.
* Every `.js` file in `src/sensingbee/ui/static/` passes `node --check`.

### 5.2 Preserved Interactive & Modal IDs (For Clean `app.js` & `map.js` Wiring)

Keep these exact IDs so existing logic in `map.js`, `api.js`, and modal handlers requires minimal rewiring:

* **Header & Exports:** `dataset-select`, `cfg-variable` (add `form="experiment-form"` since it lives in the header outside the drawer `<form>`), `btn-backend-mode`, `backend-mode-label`, `btn-export-geojson`, `btn-export-json`.
* **Drawer — Configure Form:** `experiment-form`, `cfg-timestamp`, `cfg-models`, `cfg-cv`, `cfg-nsplits`, `cfg-nsplits-wrap`, `cfg-kde-params-row`, `cfg-tune-nested-row`, `cfg-cross-sensor`, `cfg-urban`, `cfg-remove-outliers`, `cfg-sparsity`, `cfg-grid-res`, `cfg-k-neighbors`, `cfg-confidence`, `cfg-suggestions`, `btn-run-experiment`.
* **Drawer — Data Quality:** `diagnostics-panel`, `diag-dataset-name`, `diag-crs-metric`, `diag-crs-source`, `diag-sensors`, `diag-samples`, `diag-median-spacing`, `diag-max-spacing`, `diag-suspect`, `diag-outliers`, `diag-bbox`, `diag-warnings`, `btn-open-upload`, `btn-load-demo`.
* **Map Canvas & Overlays (`map.js` constructor contract):** `map-viewport`, `spatial-map-canvas`, `map-tooltip`, `map-scale-bar`, `map-scale-label`, `map-scale-line`, `map-legend`, `legend-title`, `legend-gradient-canvas`, `legend-aoa-marker`, `legend-min`, `legend-mid`, `legend-max`, `map-overlay-state`, `map-spinner`, `map-overlay-message`, `kde-layer-select-wrap`, `kde-layer-select`, `ov-contours`, `ov-sensors`, `ov-aoa-mask`, `ov-recommended`, `ov-boundary`, `map-zoom-in`, `map-zoom-out`, `map-reset-view`, plus `[data-layer="prediction|uncertainty|aoa|kde"]` and `[data-render-style="contour|grid"]`.
* **Editorial Report Containers:**
  * Inside `#pane-geo-ablation`: `#geo-ablation-container` + `#feature-importance-container`.
  * Inside `#pane-benchmark`: `#benchmark-table-container` + `#leakage-banner`.
  * Inside `#pane-placement`: `#placement-table-container` + `#sparsity-chart-container`.
* **Upload Modal:** `upload-modal`, `upload-static-notice`, `btn-upload-connect-live`, `upload-form`, `btn-close-upload`, `btn-cancel-upload`, `btn-submit-upload`, `up-name`, `up-samples`, `up-sensors`, `up-city`, `up-resample`, `up-samples-label`, `up-sensors-label`, `up-city-label`, `upload-error`.
* **Backend Connection Modal:** `backend-modal`, `backend-form`, `btn-close-backend`, `backend-status-box`, `backend-status-text`, `backend-url-input`, `backend-error`, `btn-use-static-mode`, `btn-connect-live`.
* **Toasts:** `toast-container`.

### 5.3 Retired IDs & Required `app.js` Updates

The implementer should cleanly remove these retired DOM references from `app.js` (replacing them with the new minimalist hooks):

* **Retire:** `summary-strip`, `kpi-best-model`, `kpi-best-r2`, `kpi-best-rmse`, `kpi-picp`, `kpi-target-ci`, `kpi-mpiw`, `kpi-aoa-coverage`, `kpi-aoa-threshold`, `kpi-grid-cells`, `kpi-bandwidth`, `kpi-timestamp-used`, `summary-notes`, `geo-warnings-ribbon` → replace `renderSummaryKpis(result)` with `renderTakeawayStrip(result)` writing to `#takeaway-main`, `#takeaway-meta`, and conditional `#takeaway-warning-btn` / `#takeaway-warning-popover`.
* **Retire:** `badge-models`, `badge-geo-ablation`, `badge-features`, `badge-sparsity`, `badge-placement`, `#pane-features`, `#pane-sparsity` → update tab switching to the 3 canonical panes (`geo-ablation`, `benchmark`, `placement`) with `geo-ablation` active by default.
* **Add lightweight UI state wiring in `app.js`:**
  1. Drawer open/close (`#config-drawer`, `#drawer-backdrop`, tab switcher between `configure` and `diagnostics`, auto-close on `ESC`, scrim click, or experiment submit).
  2. Header `Export ▾` popover + Map `Layers ▾` popover + Takeaway warning popover (single shared outside-click/`ESC` dismiss handler).
  3. Immediate auto-run on `#cfg-variable` `change` and `#dataset-select` `change` (`selectDatasetById(id, true)`).
  4. Inline `Run sparsity stress-test` button inside `#sparsity-chart-container` empty state that checks `#cfg-sparsity` and calls `executeExperiment(false)`.
