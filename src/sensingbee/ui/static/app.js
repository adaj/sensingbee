/**
 * SensingBee Frontend Application Controller.
 * Coordinates dataset lifecycle, slide-over drawer, popovers, experiment execution,
 * interactive map canvas, editorial report charts, file uploads, and GIS exports.
 */

import {
  initApiMode,
  getApiStatus,
  connectLiveBackend,
  useStaticDemoMode,
  listDatasets,
  getDataset,
  loadNewcastleDemo,
  uploadDataset,
  runExperiment,
  getExperimentGeoJSON,
} from "./api.js";
import { SpatialMapRenderer } from "./map.js";
import {
  formatModelName,
  formatCvName,
  formatCategoryName,
  summarizeGeoAblation,
  renderLeakageComparison,
  renderBenchmarkTable,
  renderGeoAblation,
  renderFeatureImportanceChart,
  renderSparsityChart,
  renderPlacementTable,
} from "./charts.js";

const state = {
  datasets: [],
  activeDataset: null,
  activeResult: null,
  isRunning: false,
  drawerOpen: false,
  drawerTab: "configure",
  configDirty: false,
};

// DOM References
const el = {
  // Header
  datasetSelect: document.getElementById("dataset-select"),
  cfgVariable: document.getElementById("cfg-variable"),
  btnOpenConfig: document.getElementById("btn-open-config"),
  btnOpenData: document.getElementById("btn-open-data"),
  configDirtyDot: document.getElementById("config-dirty-dot"),
  dataWarnDot: document.getElementById("data-warn-dot"),
  btnExportMenu: document.getElementById("btn-export-menu"),
  exportPopover: document.getElementById("export-popover"),
  btnExportGeojson: document.getElementById("btn-export-geojson"),
  btnExportJson: document.getElementById("btn-export-json"),
  btnBackendMode: document.getElementById("btn-backend-mode"),
  backendModeLabel: document.getElementById("backend-mode-label"),

  // Takeaway Strip
  takeawayMain: document.getElementById("takeaway-main"),
  takeawayMeta: document.getElementById("takeaway-meta"),
  takeawayWarningWrap: document.getElementById("takeaway-warning-wrap"),
  takeawayWarningBtn: document.getElementById("takeaway-warning-btn"),
  takeawayWarningPopover: document.getElementById("takeaway-warning-popover"),

  // Slide-Over Drawer
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  configDrawer: document.getElementById("config-drawer"),
  btnCloseDrawer: document.getElementById("btn-close-drawer"),
  drawerPaneConfigure: document.getElementById("drawer-pane-configure"),
  drawerPaneDiagnostics: document.getElementById("drawer-pane-diagnostics"),
  drawerStaticNote: document.getElementById("drawer-static-note"),

  // Diagnostics (Drawer Tab 2)
  btnOpenUpload: document.getElementById("btn-open-upload"),
  btnLoadDemo: document.getElementById("btn-load-demo"),
  diagName: document.getElementById("diag-dataset-name"),
  diagCrsMetric: document.getElementById("diag-crs-metric"),
  diagCrsSource: document.getElementById("diag-crs-source"),
  diagSensors: document.getElementById("diag-sensors"),
  diagSamples: document.getElementById("diag-samples"),
  diagMedianSpacing: document.getElementById("diag-median-spacing"),
  diagMaxSpacing: document.getElementById("diag-max-spacing"),
  diagSuspect: document.getElementById("diag-suspect"),
  diagOutliers: document.getElementById("diag-outliers"),
  diagBbox: document.getElementById("diag-bbox"),
  diagWarnings: document.getElementById("diag-warnings"),

  // Experiment Form (Drawer Tab 1)
  expForm: document.getElementById("experiment-form"),
  cfgTimestamp: document.getElementById("cfg-timestamp"),
  cfgCv: document.getElementById("cfg-cv"),
  cfgNsplits: document.getElementById("cfg-nsplits"),
  cfgGeoMode: document.getElementById("cfg-geo-mode"),
  cfgKdeParamsRow: document.getElementById("cfg-kde-params-row"),
  cfgKdeKernel: document.getElementById("cfg-kde-kernel"),
  cfgKdeBandwidths: document.getElementById("cfg-kde-bandwidths"),
  cfgTuneNestedRow: document.getElementById("cfg-tune-nested-row"),
  cfgTuneNested: document.getElementById("cfg-tune-nested"),
  cfgGeoAblation: document.getElementById("cfg-geo-ablation"),
  cfgCrossSensor: document.getElementById("cfg-cross-sensor"),
  cfgUrban: document.getElementById("cfg-urban"),
  cfgRemoveOutliers: document.getElementById("cfg-remove-outliers"),
  cfgSparsity: document.getElementById("cfg-sparsity"),
  cfgGridRes: document.getElementById("cfg-grid-res"),
  cfgKNeighbors: document.getElementById("cfg-k-neighbors"),
  cfgConfidence: document.getElementById("cfg-confidence"),
  cfgSuggestions: document.getElementById("cfg-suggestions"),
  btnRun: document.getElementById("btn-run-experiment"),

  // Split Workspace
  workspaceSplit: document.getElementById("workspace-split"),
  splitResizer: document.getElementById("split-resizer"),

  // Map Canvas & Controls
  kdeLayerSelectWrap: document.getElementById("kde-layer-select-wrap"),
  kdeLayerSelect: document.getElementById("kde-layer-select"),
  btnMapLayers: document.getElementById("btn-map-layers"),
  mapLayersPopover: document.getElementById("map-layers-popover"),
  mapViewport: document.getElementById("map-viewport"),
  mapCanvas: document.getElementById("spatial-map-canvas"),
  mapTooltip: document.getElementById("map-tooltip"),
  mapZoomHint: document.getElementById("map-zoom-hint"),
  mapLegend: document.getElementById("map-legend"),
  legendTitle: document.getElementById("legend-title"),
  legendCanvas: document.getElementById("legend-gradient-canvas"),
  legendAoaMarker: document.getElementById("legend-aoa-marker"),
  legendMin: document.getElementById("legend-min"),
  legendMid: document.getElementById("legend-mid"),
  legendMax: document.getElementById("legend-max"),
  legendKeys: document.getElementById("legend-keys"),
  mapScaleBar: document.getElementById("map-scale-bar"),
  mapScaleLabel: document.getElementById("map-scale-label"),
  mapScaleLine: document.getElementById("map-scale-line"),
  mapOverlayState: document.getElementById("map-overlay-state"),
  mapSpinner: document.getElementById("map-spinner"),
  mapOverlayMessage: document.getElementById("map-overlay-message"),

  ovContours: document.getElementById("ov-contours"),
  ovSensors: document.getElementById("ov-sensors"),
  ovAoaMask: document.getElementById("ov-aoa-mask"),
  ovRecommended: document.getElementById("ov-recommended"),
  ovBoundary: document.getElementById("ov-boundary"),
  btnZoomIn: document.getElementById("map-zoom-in"),
  btnZoomOut: document.getElementById("map-zoom-out"),
  btnResetView: document.getElementById("map-reset-view"),

  // Editorial Report Containers
  geoVerdictSlot: document.getElementById("geo-verdict-slot"),
  geoAblationContainer: document.getElementById("geo-ablation-container"),
  featureContainer: document.getElementById("feature-importance-container"),
  benchmarkContainer: document.getElementById("benchmark-table-container"),
  leakageBanner: document.getElementById("leakage-banner"),
  placementContainer: document.getElementById("placement-table-container"),
  sparsityContainer: document.getElementById("sparsity-chart-container"),

  // Upload Modal
  uploadModal: document.getElementById("upload-modal"),
  uploadStaticNotice: document.getElementById("upload-static-notice"),
  btnUploadConnectLive: document.getElementById("btn-upload-connect-live"),
  uploadForm: document.getElementById("upload-form"),
  btnCloseUpload: document.getElementById("btn-close-upload"),
  btnCancelUpload: document.getElementById("btn-cancel-upload"),
  btnSubmitUpload: document.getElementById("btn-submit-upload"),
  upName: document.getElementById("up-name"),
  upSamples: document.getElementById("up-samples"),
  upSensors: document.getElementById("up-sensors"),
  upCity: document.getElementById("up-city"),
  upResample: document.getElementById("up-resample"),
  upSamplesLabel: document.getElementById("up-samples-label"),
  upSensorsLabel: document.getElementById("up-sensors-label"),
  upCityLabel: document.getElementById("up-city-label"),
  uploadError: document.getElementById("upload-error"),

  // Backend Connection Modal
  backendModal: document.getElementById("backend-modal"),
  backendForm: document.getElementById("backend-form"),
  btnCloseBackend: document.getElementById("btn-close-backend"),
  backendStatusText: document.getElementById("backend-status-text"),
  backendUrlInput: document.getElementById("backend-url-input"),
  backendError: document.getElementById("backend-error"),
  btnUseStaticMode: document.getElementById("btn-use-static-mode"),
  btnConnectLive: document.getElementById("btn-connect-live"),

  // Global Help Tooltip & Toasts
  helpTooltip: document.getElementById("ui-help-tooltip"),
  toastContainer: document.getElementById("toast-container"),
};

// Initialize Map Renderer
const mapRenderer = new SpatialMapRenderer({
  canvas: el.mapCanvas,
  viewport: el.mapViewport,
  tooltipEl: el.mapTooltip,
  zoomHintEl: el.mapZoomHint,
  legendEl: el.mapLegend,
  legendTitleEl: el.legendTitle,
  legendCanvas: el.legendCanvas,
  legendAoaMarkerEl: el.legendAoaMarker,
  legendMinEl: el.legendMin,
  legendMidEl: el.legendMid,
  legendMaxEl: el.legendMax,
  scaleBarEl: el.mapScaleBar,
  scaleLabelEl: el.mapScaleLabel,
  scaleLineEl: el.mapScaleLine,
});

// ============================================================================
// Utility Helpers
// ============================================================================

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  window.setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.25s ease";
    window.setTimeout(() => toast.remove(), 260);
  }, 4000);
}

function setMapOverlay(visible, message = "", spinning = true) {
  el.mapOverlayState.hidden = !visible;
  el.mapOverlayMessage.textContent = message;
  el.mapSpinner.style.display = spinning ? "block" : "none";
}

function fmtMeters(m) {
  if (m === null || m === undefined || !Number.isFinite(m)) return "—";
  if (m >= 1000) return `${(m / 1000).toFixed(2)} km`;
  return `${Math.round(m)} m`;
}

function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`Could not read file "${file.name}".`));
    reader.readAsText(file);
  });
}

function triggerDownload(contentString, filename, mimeType) {
  const blob = new Blob([contentString], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ============================================================================
// Popovers & Slide-Over Drawer Controller
// ============================================================================

const popovers = [
  { btn: el.btnExportMenu, panel: el.exportPopover },
  { btn: el.btnMapLayers, panel: el.mapLayersPopover },
  { btn: el.takeawayWarningBtn, panel: el.takeawayWarningPopover },
];

function closeAllPopovers(exceptPanel = null) {
  for (const item of popovers) {
    if (!item.panel || item.panel === exceptPanel) continue;
    item.panel.hidden = true;
    if (item.btn) item.btn.setAttribute("aria-expanded", "false");
  }
}

function togglePopover(btn, panel) {
  if (!panel) return;
  const willOpen = panel.hidden;
  closeAllPopovers(willOpen ? panel : null);
  panel.hidden = !willOpen;
  if (btn) btn.setAttribute("aria-expanded", String(willOpen));
}

for (const { btn, panel } of popovers) {
  if (!btn || !panel) continue;
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    togglePopover(btn, panel);
  });
  panel.addEventListener("click", (e) => e.stopPropagation());
}

document.addEventListener("click", () => closeAllPopovers());

function setDrawerTab(tabName) {
  state.drawerTab = tabName === "diagnostics" ? "diagnostics" : "configure";
  document.querySelectorAll(".drawer-tab").forEach((t) => {
    const active = t.dataset.drawerTab === state.drawerTab;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
  });
  if (el.drawerPaneConfigure) {
    el.drawerPaneConfigure.hidden = state.drawerTab !== "configure";
  }
  if (el.drawerPaneDiagnostics) {
    el.drawerPaneDiagnostics.hidden = state.drawerTab !== "diagnostics";
  }
  syncHeaderDrawerButtons();
}

function syncHeaderDrawerButtons() {
  if (el.btnOpenConfig) {
    const active = state.drawerOpen && state.drawerTab === "configure";
    el.btnOpenConfig.classList.toggle("is-active", active);
    el.btnOpenConfig.setAttribute("aria-expanded", String(active));
  }
  if (el.btnOpenData) {
    const active = state.drawerOpen && state.drawerTab === "diagnostics";
    el.btnOpenData.classList.toggle("is-active", active);
    el.btnOpenData.setAttribute("aria-expanded", String(active));
  }
}

function openDrawer(tabName = "configure") {
  closeAllPopovers();
  setDrawerTab(tabName);
  state.drawerOpen = true;
  if (el.drawerBackdrop) el.drawerBackdrop.hidden = false;
  if (el.configDrawer) el.configDrawer.hidden = false;
  syncHeaderDrawerButtons();
}

function closeDrawer() {
  state.drawerOpen = false;
  if (el.drawerBackdrop) el.drawerBackdrop.hidden = true;
  if (el.configDrawer) el.configDrawer.hidden = true;
  syncHeaderDrawerButtons();
}

if (el.btnOpenConfig) {
  el.btnOpenConfig.addEventListener("click", () => {
    if (state.drawerOpen && state.drawerTab === "configure") closeDrawer();
    else openDrawer("configure");
  });
}

if (el.btnOpenData) {
  el.btnOpenData.addEventListener("click", () => {
    if (state.drawerOpen && state.drawerTab === "diagnostics") closeDrawer();
    else openDrawer("diagnostics");
  });
}

if (el.btnCloseDrawer) el.btnCloseDrawer.addEventListener("click", closeDrawer);
if (el.drawerBackdrop) el.drawerBackdrop.addEventListener("click", closeDrawer);

document.querySelectorAll(".drawer-tab").forEach((tab) => {
  tab.addEventListener("click", () => setDrawerTab(tab.dataset.drawerTab));
});

function setConfigDirty(dirty) {
  state.configDirty = Boolean(dirty);
  if (el.configDirtyDot) el.configDirtyDot.hidden = !state.configDirty;
}

// ============================================================================
// Dataset Diagnostics & Experiment Form Population
// ============================================================================

function populateDatasetSelect() {
  el.datasetSelect.innerHTML = "";
  for (const ds of state.datasets) {
    const opt = document.createElement("option");
    opt.value = ds.dataset_id;
    opt.textContent = ds.name;
    el.datasetSelect.appendChild(opt);
  }
  if (state.activeDataset) {
    el.datasetSelect.value = state.activeDataset.dataset_id;
  }
}

function renderDiagnostics(summary) {
  el.diagName.textContent = summary.name;
  el.diagCrsMetric.textContent = summary.crs_metric || "Metric UTM";
  el.diagCrsSource.textContent = `Src ${summary.crs_source || "EPSG:4326"}`;
  el.diagSensors.textContent = String(summary.n_sensors);
  el.diagSamples.textContent = Number(summary.n_samples).toLocaleString();
  el.diagMedianSpacing.textContent = fmtMeters(summary.median_nearest_sensor_m);
  el.diagMaxSpacing.textContent = fmtMeters(summary.max_nearest_sensor_m);
  el.diagSuspect.textContent = String(summary.suspect_readings_count ?? 0);
  el.diagOutliers.textContent = String(summary.outliers_detected ?? 0);

  if (Array.isArray(summary.bbox_wgs84) && summary.bbox_wgs84.length === 4) {
    const [minLon, minLat, maxLon, maxLat] = summary.bbox_wgs84;
    el.diagBbox.textContent = `[${minLon.toFixed(4)}, ${minLat.toFixed(4)}] → [${maxLon.toFixed(4)}, ${maxLat.toFixed(4)}]`;
  } else {
    el.diagBbox.textContent = "—";
  }

  const hasWarnings = Array.isArray(summary.warnings) && summary.warnings.length > 0;
  if (el.dataWarnDot) {
    el.dataWarnDot.hidden = !hasWarnings;
  }

  el.diagWarnings.innerHTML = "";
  if (hasWarnings) {
    for (const w of summary.warnings) {
      const div = document.createElement("div");
      div.className = "diag-warning-item";
      div.textContent = w;
      el.diagWarnings.appendChild(div);
    }
  } else {
    const ok = document.createElement("div");
    ok.className = "diag-ok-item";
    ok.innerHTML = `<span class="diag-ok-dot" aria-hidden="true"></span><span>No data quality warnings detected.</span>`;
    el.diagWarnings.appendChild(ok);
  }
}

function populateExperimentForm(summary) {
  const prevVar = el.cfgVariable.value;
  el.cfgVariable.innerHTML = "";
  for (const v of summary.variables || []) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    el.cfgVariable.appendChild(opt);
  }
  if (prevVar && (summary.variables || []).includes(prevVar)) {
    el.cfgVariable.value = prevVar;
  } else if ((summary.variables || []).includes("NO2")) {
    el.cfgVariable.value = "NO2";
  }

  el.cfgTimestamp.innerHTML = "";
  const latestOpt = document.createElement("option");
  latestOpt.value = "";
  latestOpt.textContent = "Latest available snapshot";
  el.cfgTimestamp.appendChild(latestOpt);

  const timestamps = [...(summary.timestamps || [])].reverse();
  for (const ts of timestamps) {
    const opt = document.createElement("option");
    opt.value = ts;
    opt.textContent = ts;
    el.cfgTimestamp.appendChild(opt);
  }

  if (summary.n_sensors > 2) {
    const maxK = Math.min(30, Math.max(2, summary.n_sensors - 1));
    el.cfgKNeighbors.max = String(maxK);
    if (Number(el.cfgKNeighbors.value) > maxK) {
      el.cfgKNeighbors.value = String(Math.min(6, maxK));
    }
  }

  syncCvControls();
  syncGeoControls();
}

function syncCvControls() {
  const strategy = el.cfgCv.value;
  el.cfgNsplits.disabled = strategy === "loso";
}

function syncGeoControls() {
  const isNone = el.cfgGeoMode.value === "none";
  el.cfgKdeKernel.disabled = isNone;
  el.cfgKdeBandwidths.disabled = isNone;
  el.cfgTuneNested.disabled = isNone;
  el.cfgKdeParamsRow.classList.toggle("control-dimmed", isNone);
  el.cfgTuneNestedRow.classList.toggle("control-dimmed", isNone);
}

function parseCandidateBandwidths(rawText, allowFallback = false) {
  const tokens = String(rawText || "")
    .split(/[\s,;]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  const parsed = tokens.map((t) => Number(t)).filter((v) => Number.isFinite(v) && v > 0);
  if (parsed.length === 0) {
    if (allowFallback) return [100.0, 300.0, 1000.0];
    throw new Error(
      "Candidate bandwidths must be positive numbers in meters (e.g., 100, 300, 1000)."
    );
  }
  return Array.from(new Set(parsed)).sort((a, b) => a - b);
}

function buildExperimentSpec() {
  if (!state.activeDataset) {
    throw new Error("No active dataset selected.");
  }

  const checkedModels = Array.from(
    el.expForm.querySelectorAll('input[name="models"]:checked')
  ).map((inp) => inp.value);

  if (checkedModels.length === 0) {
    throw new Error("Please select at least one interpolation model.");
  }

  const confPercent = Number(el.cfgConfidence.value);
  const confidenceLevel = Math.min(0.99, Math.max(0.5, confPercent / 100));
  const geoFeatureMode = el.cfgGeoMode.value || "kde";
  const kdeBandwidths = parseCandidateBandwidths(
    el.cfgKdeBandwidths.value,
    geoFeatureMode === "none"
  );

  return {
    dataset_id: state.activeDataset.dataset_id,
    target_variable: el.cfgVariable.value,
    timestamp: el.cfgTimestamp.value || null,
    models: checkedModels,
    cv_strategy: el.cfgCv.value,
    n_splits: Math.max(2, Math.min(20, Number(el.cfgNsplits.value) || 5)),
    include_cross_sensor_features: el.cfgCrossSensor.checked,
    include_urban_features: geoFeatureMode !== "none" && el.cfgUrban.checked,
    geo_feature_mode: geoFeatureMode,
    kde_kernel: el.cfgKdeKernel.value || "gaussian",
    kde_bandwidths_m: kdeBandwidths,
    tune_bandwidth_nested: el.cfgTuneNested.checked,
    run_geo_ablation: el.cfgGeoAblation.checked,
    k_neighbors: Math.max(2, Math.min(30, Number(el.cfgKNeighbors.value) || 6)),
    idw_power: 2.0,
    grid_resolution_m: Math.max(100, Math.min(5000, Number(el.cfgGridRes.value) || 500)),
    confidence_level: Number(confidenceLevel.toFixed(2)),
    suggest_new_sensors: Math.max(0, Math.min(25, Number(el.cfgSuggestions.value) || 0)),
    run_sparsity_stress_test: el.cfgSparsity.checked,
    sparsity_fractions: [1.0, 0.75, 0.5, 0.25],
    remove_outliers: el.cfgRemoveOutliers.checked,
    random_state: 42,
  };
}

// ============================================================================
// Zone B: 1-Line Editorial Takeaway Strip
// ============================================================================

function renderTakeawayStrip(result) {
  const variable = (result.spec && result.spec.target_variable) || "Value";
  const bestMetrics =
    (result.metrics || []).find((m) => m.model === result.best_model) ||
    (result.metrics || [])[0];
  const geoSummary = summarizeGeoAblation(result.geo_ablation, result.selected_bandwidth_m);

  const clauses = [`<strong>${escapeHtml(variable)}</strong>`];

  if (bestMetrics) {
    const r2Str = Number.isFinite(bestMetrics.r2) ? Number(bestMetrics.r2).toFixed(2) : "—";
    const rmseStr = Number.isFinite(bestMetrics.rmse) ? Number(bestMetrics.rmse).toFixed(2) : "—";
    clauses.push(
      `${escapeHtml(formatModelName(result.best_model))} (R&sup2; <span class="mono">${r2Str}</span>, RMSE <span class="mono">${rmseStr}</span> &middot; ${escapeHtml(formatCvName(bestMetrics.cv_strategy))})`
    );
  } else {
    clauses.push(escapeHtml(formatModelName(result.best_model)));
  }

  if (geoSummary && geoSummary.deltaVsFake !== null) {
    const sign = geoSummary.deltaVsFake > 0 ? "+" : "−";
    const absDelta = Math.abs(geoSummary.deltaVsFake).toFixed(2);
    if (geoSummary.genuineSignal) {
      clauses.push(
        `<span class="takeaway-signal takeaway-verified">Real OSM KDE beats Fake Map by <span class="mono">${sign}${absDelta}</span> RMSE</span>`
      );
    } else {
      clauses.push(
        `<span class="takeaway-signal takeaway-caution">No gain over Fake Map placebo (<span class="mono">${sign}${absDelta}</span> RMSE)</span>`
      );
    }
  } else if (bestMetrics && bestMetrics.picp !== null && bestMetrics.picp !== undefined) {
    const targetPct = Math.round(((result.spec && result.spec.confidence_level) || 0.9) * 100);
    clauses.push(
      `PICP <span class="mono">${(bestMetrics.picp * 100).toFixed(1)}%</span> (target ${targetPct}%)`
    );
  }

  el.takeawayMain.innerHTML = clauses.join(`<span class="takeaway-sep">&middot;</span>`);

  // Right-side compact monospace metadata
  const metaParts = [];
  if (Number.isFinite(result.aoa_coverage_fraction)) {
    metaParts.push(`AoA ${(result.aoa_coverage_fraction * 100).toFixed(0)}%`);
  }
  if (
    result.selected_bandwidth_m !== null &&
    result.selected_bandwidth_m !== undefined &&
    Number.isFinite(result.selected_bandwidth_m)
  ) {
    metaParts.push(`h* ${Math.round(result.selected_bandwidth_m)}m`);
  }
  const nSensors = (result.sensors || []).length;
  if (nSensors > 0) {
    metaParts.push(`${nSensors} sensors`);
  }
  el.takeawayMeta.textContent = metaParts.join(" · ");

  // Conditional quiet warning trigger
  const warnings = Array.isArray(result.geo_warnings) ? result.geo_warnings : [];
  if (warnings.length > 0) {
    el.takeawayWarningWrap.hidden = false;
    el.takeawayWarningBtn.textContent = `! ${warnings.length} ${warnings.length === 1 ? "note" : "notes"}`;
    el.takeawayWarningPopover.innerHTML = `
      <div class="popover-section-label">Methodological Notes</div>
      ${warnings
        .map((w) => `<div class="warning-popover-item">${escapeHtml(w)}</div>`)
        .join("")}
    `;
  } else {
    el.takeawayWarningWrap.hidden = true;
    el.takeawayWarningPopover.hidden = true;
    el.takeawayWarningPopover.innerHTML = "";
  }
}

// ============================================================================
// Map Helpers & Experiment Result Rendering
// ============================================================================

function syncLegendKeysVisibility() {
  if (!el.legendKeys) return;
  const states = {
    sensors: el.ovSensors ? el.ovSensors.checked : true,
    recommended: el.ovRecommended ? el.ovRecommended.checked : true,
    aoaMask: el.ovAoaMask ? el.ovAoaMask.checked : true,
  };
  let anyVisible = false;
  el.legendKeys.querySelectorAll("[data-legend-key]").forEach((node) => {
    const key = node.dataset.legendKey;
    const show = Boolean(states[key]);
    node.hidden = !show;
    if (show) anyVisible = true;
  });
  el.legendKeys.hidden = !anyVisible;
}

function populateKdeLayerSelector(result) {
  const layers =
    Array.isArray(result.kde_layer_names) && result.kde_layer_names.length
      ? result.kde_layer_names
      : Object.keys(result.grid_kde_layers || {});

  el.kdeLayerSelect.innerHTML = "";
  if (!layers.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No KDE layers";
    el.kdeLayerSelect.appendChild(opt);
    el.kdeLayerSelect.disabled = true;
  } else {
    el.kdeLayerSelect.disabled = false;
    for (const name of layers) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = formatCategoryName(name);
      el.kdeLayerSelect.appendChild(opt);
    }
    if (mapRenderer.activeKdeLayer && layers.includes(mapRenderer.activeKdeLayer)) {
      el.kdeLayerSelect.value = mapRenderer.activeKdeLayer;
    } else {
      el.kdeLayerSelect.value = layers[0];
      mapRenderer.setKdeLayer(layers[0]);
    }
  }

  el.kdeLayerSelectWrap.hidden = mapRenderer.layer !== "kde";
}

function renderExperimentResult(result) {
  state.activeResult = result;
  el.btnExportGeojson.disabled = false;
  el.btnExportJson.disabled = false;

  renderTakeawayStrip(result);
  mapRenderer.setData(result);
  populateKdeLayerSelector(result);
  syncLegendKeysVisibility();
  setMapOverlay(false);

  // Tab 1: Geography Check (Verdict + Placebo Ablation + Top Feature Drivers)
  renderGeoAblation(
    el.geoAblationContainer,
    result.geo_ablation,
    result.geo_warnings,
    result.selected_bandwidth_m,
    {
      verdictEl: el.geoVerdictSlot,
      onRunGeoAblation: () => {
        if (el.cfgGeoAblation) el.cfgGeoAblation.checked = true;
        executeExperiment(false);
      },
    }
  );
  renderFeatureImportanceChart(el.featureContainer, result.feature_importances);

  // Tab 2: Model Benchmark + Conditional Leakage Footnote
  renderBenchmarkTable(el.benchmarkContainer, result.metrics, result.best_model);
  renderLeakageComparison(
    el.leakageBanner,
    result.metrics,
    result.leakage_comparison
  );

  // Tab 3: Sensor Expansion (Ranked Sites + Sparsity Degradation Curve)
  renderPlacementTable(el.placementContainer, result.recommended_sensors, {
    onHover: (rank) => mapRenderer.highlightRecommendation(rank, false),
    onSelect: (rank) => {
      mapRenderer.highlightRecommendation(rank, true);
      el.mapViewport.scrollIntoView({ behavior: "smooth", block: "nearest" });
    },
  });
  renderSparsityChart(el.sparsityContainer, result.sparsity_curve, result.best_model, {
    onRunSparsity: () => {
      if (el.cfgSparsity) el.cfgSparsity.checked = true;
      executeExperiment(false);
    },
  });
}

async function executeExperiment(silentToast = false) {
  if (state.isRunning) return;
  let spec;
  try {
    spec = buildExperimentSpec();
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  setConfigDirty(false);
  state.isRunning = true;
  el.btnRun.disabled = true;
  el.btnRun.classList.add("loading");
  el.btnRun.querySelector(".btn-run-label").textContent = "Running Spatial CV…";
  setMapOverlay(
    true,
    `Interpolating ${spec.target_variable} (${formatCvName(spec.cv_strategy)})…`,
    true
  );

  try {
    const result = await runExperiment(spec);
    renderExperimentResult(result);
    if (result._staticNotice) {
      showToast(result._staticNotice, "info");
    } else if (!silentToast) {
      showToast(
        `${formatModelName(result.best_model)} won on ${spec.target_variable} (${result.grid_predictions.length} cells).`,
        "success"
      );
    }
  } catch (err) {
    setMapOverlay(
      !state.activeResult,
      `Experiment failed: ${err.message}`,
      false
    );
    showToast(`Experiment error: ${err.message}`, "error");
  } finally {
    state.isRunning = false;
    el.btnRun.disabled = false;
    el.btnRun.classList.remove("loading");
    el.btnRun.querySelector(".btn-run-label").textContent = "Run Experiment";
  }
}

async function selectDatasetById(datasetId, autoRun = true) {
  try {
    const summary = await getDataset(datasetId);
    state.activeDataset = summary;
    const idx = state.datasets.findIndex((d) => d.dataset_id === summary.dataset_id);
    if (idx >= 0) state.datasets[idx] = summary;
    else state.datasets.push(summary);

    populateDatasetSelect();
    renderDiagnostics(summary);
    populateExperimentForm(summary);

    if (autoRun) {
      await executeExperiment(true);
    }
  } catch (err) {
    showToast(`Failed to load dataset "${datasetId}": ${err.message}`, "error");
  }
}

function syncBackendModeUI() {
  const status = getApiStatus();
  const isStatic = status.mode === "static";
  if (el.btnBackendMode) {
    el.btnBackendMode.classList.toggle("mode-static", isStatic);
    el.btnBackendMode.classList.toggle("mode-live", !isStatic);
  }
  if (el.backendModeLabel) {
    el.backendModeLabel.textContent = isStatic ? "Static Demo" : "Live API";
  }
  if (el.backendStatusText) {
    el.backendStatusText.textContent = isStatic
      ? `Static GitHub Pages Demo (${status.precomputedCount} precomputed Newcastle runs)`
      : `Live FastAPI (${status.baseUrl || window.location.origin})`;
  }
  if (el.drawerStaticNote) {
    el.drawerStaticNote.hidden = !isStatic;
  }
  if (el.uploadStaticNotice) {
    el.uploadStaticNotice.hidden = !isStatic;
  }
  if (el.btnSubmitUpload) {
    el.btnSubmitUpload.disabled = isStatic;
  }
}

async function bootstrap() {
  setMapOverlay(true, "Initializing SensingBee workbench…", true);
  try {
    const apiStatus = await initApiMode();
    syncBackendModeUI();

    const datasets = await listDatasets();
    state.datasets = datasets;
    if (!datasets.length) {
      const demo = await loadNewcastleDemo();
      state.datasets = [demo];
    }
    const preferred =
      state.datasets.find((d) => d.dataset_id === "newcastle-demo") ||
      state.datasets[0];
    state.activeDataset = preferred;
    populateDatasetSelect();
    renderDiagnostics(preferred);
    populateExperimentForm(preferred);

    if (apiStatus.mode === "static") {
      // Align initial controls with precomputed spatial_block + KDE bundle
      if (el.cfgCv) el.cfgCv.value = "spatial_block";
      if (el.cfgGeoMode) el.cfgGeoMode.value = "kde";
      if (el.cfgSparsity) el.cfgSparsity.checked = true;
      syncCvControls();
      syncGeoControls();
    }

    await executeExperiment(true);
  } catch (err) {
    setMapOverlay(true, `Unable to initialize backend: ${err.message}`, false);
    showToast(`Initialization failed: ${err.message}`, "error");
  }
}

// ============================================================================
// Event Wiring: Header Selectors, Exports, Drawer Form, Map & Report Tabs
// ============================================================================

// Instant 1-click dataset & variable exploration
el.datasetSelect.addEventListener("change", () => {
  const id = el.datasetSelect.value;
  if (id) selectDatasetById(id, true);
});

el.cfgVariable.addEventListener("change", () => {
  if (state.activeDataset && el.cfgVariable.value) {
    executeExperiment(true);
  }
});

// Reset Newcastle Demo (in Drawer Data Quality tab)
el.btnLoadDemo.addEventListener("click", async () => {
  el.btnLoadDemo.disabled = true;
  try {
    const demo = await loadNewcastleDemo();
    const idx = state.datasets.findIndex((d) => d.dataset_id === demo.dataset_id);
    if (idx >= 0) state.datasets[idx] = demo;
    else state.datasets.unshift(demo);
    state.activeDataset = demo;
    populateDatasetSelect();
    renderDiagnostics(demo);
    populateExperimentForm(demo);
    closeDrawer();
    showToast("Loaded Newcastle Urban Observatory demo dataset.", "success");
    await executeExperiment(true);
  } catch (err) {
    showToast(`Failed to load Newcastle demo: ${err.message}`, "error");
  } finally {
    el.btnLoadDemo.disabled = false;
  }
});

// Exports (inside Header Export Popover)
el.btnExportGeojson.addEventListener("click", async () => {
  if (!state.activeResult) return;
  closeAllPopovers();
  el.btnExportGeojson.disabled = true;
  try {
    const fc = await getExperimentGeoJSON(state.activeResult.experiment_id);
    const fname = `sensingbee_${state.activeResult.spec.dataset_id}_${state.activeResult.spec.target_variable.replaceAll(/\W+/g, "_")}.geojson`;
    triggerDownload(JSON.stringify(fc, null, 2), fname, "application/geo+json");
    showToast(`Exported GeoJSON (${fc.features.length} features).`, "success");
  } catch (err) {
    showToast(`GeoJSON export failed: ${err.message}`, "error");
  } finally {
    el.btnExportGeojson.disabled = false;
  }
});

el.btnExportJson.addEventListener("click", () => {
  if (!state.activeResult) return;
  closeAllPopovers();
  const fname = `sensingbee_experiment_${state.activeResult.experiment_id}.json`;
  triggerDownload(
    JSON.stringify(state.activeResult, null, 2),
    fname,
    "application/json"
  );
  showToast("Exported reproducible ExperimentSpec & Result JSON.", "success");
});

// Drawer Experiment Form
el.cfgCv.addEventListener("change", syncCvControls);
el.cfgGeoMode.addEventListener("change", syncGeoControls);
el.expForm.addEventListener("change", () => setConfigDirty(true));
el.expForm.addEventListener("submit", (e) => {
  e.preventDefault();
  closeDrawer();
  executeExperiment(false);
});

// Floating Map Layer Tabs & Contextual KDE Select
document.querySelectorAll(".layer-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".layer-tab").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    const layer = btn.dataset.layer;
    mapRenderer.setLayer(layer);
    el.kdeLayerSelectWrap.hidden = layer !== "kde";
  });
});

el.kdeLayerSelect.addEventListener("change", () => {
  mapRenderer.setKdeLayer(el.kdeLayerSelect.value);
});

document.querySelectorAll(".render-mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".render-mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    mapRenderer.setRenderStyle(btn.dataset.renderStyle);
  });
});

if (el.ovContours) {
  el.ovContours.addEventListener("change", () =>
    mapRenderer.setOverlay("contours", el.ovContours.checked)
  );
}
el.ovSensors.addEventListener("change", () => {
  mapRenderer.setOverlay("sensors", el.ovSensors.checked);
  syncLegendKeysVisibility();
});
el.ovAoaMask.addEventListener("change", () => {
  mapRenderer.setOverlay("aoaMask", el.ovAoaMask.checked);
  syncLegendKeysVisibility();
});
el.ovRecommended.addEventListener("change", () => {
  mapRenderer.setOverlay("recommended", el.ovRecommended.checked);
  syncLegendKeysVisibility();
});
el.ovBoundary.addEventListener("change", () =>
  mapRenderer.setOverlay("boundary", el.ovBoundary.checked)
);

el.btnZoomIn.addEventListener("click", () => mapRenderer.zoomBy(1.3));
el.btnZoomOut.addEventListener("click", () => mapRenderer.zoomBy(1 / 1.3));
el.btnResetView.addEventListener("click", () => mapRenderer.resetView());

// Calm 3-Tab Editorial Report Switching
document.querySelectorAll(".analytics-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    document.querySelectorAll(".analytics-tab").forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");

    document.querySelectorAll(".tab-pane").forEach((pane) => {
      const active = pane.id === `pane-${target}`;
      pane.hidden = !active;
      pane.classList.toggle("active", active);
    });
  });
});

// ============================================================================
// Upload Dataset & Backend Connection Modals
// ============================================================================

function openUploadModal() {
  closeDrawer();
  closeAllPopovers();
  syncBackendModeUI();
  el.uploadError.hidden = true;
  el.uploadError.textContent = "";
  el.uploadModal.hidden = false;
  el.upName.focus();
}

function closeUploadModal() {
  el.uploadModal.hidden = true;
}

function openBackendModal() {
  closeAllPopovers();
  syncBackendModeUI();
  const status = getApiStatus();
  if (el.backendUrlInput) {
    el.backendUrlInput.value = status.baseUrl || "http://127.0.0.1:8000";
  }
  if (el.backendError) {
    el.backendError.hidden = true;
    el.backendError.textContent = "";
  }
  if (el.backendModal) {
    el.backendModal.hidden = false;
  }
}

function closeBackendModal() {
  if (el.backendModal) el.backendModal.hidden = true;
}

if (el.btnBackendMode) el.btnBackendMode.addEventListener("click", openBackendModal);
if (el.btnCloseBackend) el.btnCloseBackend.addEventListener("click", closeBackendModal);
if (el.btnUploadConnectLive) {
  el.btnUploadConnectLive.addEventListener("click", () => {
    closeUploadModal();
    openBackendModal();
  });
}
if (el.backendModal) {
  el.backendModal.addEventListener("click", (e) => {
    if (e.target === el.backendModal) closeBackendModal();
  });
}
if (el.btnUseStaticMode) {
  el.btnUseStaticMode.addEventListener("click", async () => {
    try {
      await useStaticDemoMode();
      syncBackendModeUI();
      closeBackendModal();
      showToast("Switched to Static GitHub Pages Demo mode.", "info");
      await bootstrap();
    } catch (err) {
      if (el.backendError) {
        el.backendError.textContent = `Static bundle unavailable on this server: ${err.message}`;
        el.backendError.hidden = false;
      }
    }
  });
}
if (el.backendForm) {
  el.backendForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (el.backendError) {
      el.backendError.hidden = true;
      el.backendError.textContent = "";
    }
    const url = (el.backendUrlInput?.value || "").trim();
    if (el.btnConnectLive) {
      el.btnConnectLive.disabled = true;
      el.btnConnectLive.textContent = "Connecting…";
    }
    try {
      await connectLiveBackend(url);
      syncBackendModeUI();
      closeBackendModal();
      showToast(`Connected to Live SensingBee API (${url || window.location.origin}).`, "success");
      await bootstrap();
    } catch (err) {
      if (el.backendError) {
        el.backendError.textContent = `Could not reach ${url || "/api/health"}: ${err.message}`;
        el.backendError.hidden = false;
      }
    } finally {
      if (el.btnConnectLive) {
        el.btnConnectLive.disabled = false;
        el.btnConnectLive.textContent = "Connect Live API";
      }
    }
  });
}

el.btnOpenUpload.addEventListener("click", openUploadModal);
el.btnCloseUpload.addEventListener("click", closeUploadModal);
el.btnCancelUpload.addEventListener("click", closeUploadModal);
el.uploadModal.addEventListener("click", (e) => {
  if (e.target === el.uploadModal) closeUploadModal();
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeAllPopovers();
    hideHelpTooltip();
    if (state.drawerOpen) closeDrawer();
    if (!el.uploadModal.hidden) closeUploadModal();
    if (el.backendModal && !el.backendModal.hidden) closeBackendModal();
  }
});

// ============================================================================
// Resizable 50/50 Split Workspace (Persisted in localStorage)
// ============================================================================

const SPLIT_STORAGE_KEY = "sensingbee_split_pct";
const SPLIT_MIN_PCT = 30;
const SPLIT_MAX_PCT = 72;
const SPLIT_DEFAULT_PCT = 50;

function initSplitResizer() {
  if (!el.workspaceSplit || !el.splitResizer) return;

  let currentPct = SPLIT_DEFAULT_PCT;
  try {
    const raw = window.localStorage.getItem(SPLIT_STORAGE_KEY);
    if (raw !== null && raw !== "") {
      const saved = Number(raw);
      if (Number.isFinite(saved) && saved >= SPLIT_MIN_PCT && saved <= SPLIT_MAX_PCT) {
        currentPct = saved;
      }
    }
  } catch {
    currentPct = SPLIT_DEFAULT_PCT;
  }

  const applyPct = (pct, persist = false) => {
    currentPct = Math.max(SPLIT_MIN_PCT, Math.min(SPLIT_MAX_PCT, pct));
    const rounded = Number(currentPct.toFixed(2));
    el.workspaceSplit.style.setProperty("--split-left-pct", `${rounded}%`);
    el.splitResizer.setAttribute("aria-valuenow", String(Math.round(rounded)));
    if (persist) {
      try {
        window.localStorage.setItem(SPLIT_STORAGE_KEY, String(rounded));
      } catch {
        // ignore storage errors
      }
    }
  };

  applyPct(currentPct, false);

  let isDragging = false;

  const stopDrag = () => {
    if (!isDragging) return;
    isDragging = false;
    document.body.classList.remove("is-resizing");
    el.splitResizer.classList.remove("is-dragging");
    applyPct(currentPct, true);
  };

  el.splitResizer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    isDragging = true;
    document.body.classList.add("is-resizing");
    el.splitResizer.classList.add("is-dragging");
    if (typeof el.splitResizer.setPointerCapture === "function") {
      try {
        el.splitResizer.setPointerCapture(e.pointerId);
      } catch {
        // ignore if pointer capture is unsupported
      }
    }
  });

  el.splitResizer.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    const rect = el.workspaceSplit.getBoundingClientRect();
    if (rect.width <= 0) return;
    const nextPct = ((e.clientX - rect.left) / rect.width) * 100;
    applyPct(nextPct, false);
  });

  el.splitResizer.addEventListener("pointerup", stopDrag);
  el.splitResizer.addEventListener("pointercancel", stopDrag);

  el.splitResizer.addEventListener("dblclick", () => {
    applyPct(SPLIT_DEFAULT_PCT, true);
  });

  el.splitResizer.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      applyPct(currentPct - 2, true);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      applyPct(currentPct + 2, true);
    } else if (e.key === "Home") {
      e.preventDefault();
      applyPct(SPLIT_MIN_PCT, true);
    } else if (e.key === "End") {
      e.preventDefault();
      applyPct(SPLIT_MAX_PCT, true);
    } else if (e.key === "Enter" || e.key === "0") {
      e.preventDefault();
      applyPct(SPLIT_DEFAULT_PCT, true);
    }
  });
}

// ============================================================================
// Global Fixed-Position (?) Help Tooltip Manager
// ============================================================================

let activeHelpTrigger = null;
let pinnedHelpTrigger = null;

function positionHelpTooltip(triggerEl) {
  if (!el.helpTooltip || !triggerEl) return;
  const rect = triggerEl.getBoundingClientRect();
  const gap = 8;
  const pad = 10;

  const tipRect = el.helpTooltip.getBoundingClientRect();
  let left = rect.left + rect.width * 0.5 - tipRect.width * 0.5;
  left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));

  let top = rect.top - tipRect.height - gap;
  if (top < pad) {
    top = rect.bottom + gap;
  }
  if (top + tipRect.height > window.innerHeight - pad) {
    top = Math.max(pad, window.innerHeight - tipRect.height - pad);
  }

  el.helpTooltip.style.left = `${Math.round(left)}px`;
  el.helpTooltip.style.top = `${Math.round(top)}px`;
}

function showHelpTooltip(triggerEl) {
  if (!el.helpTooltip || !triggerEl) return;
  const text = triggerEl.getAttribute("data-tip");
  if (!text) return;

  if (activeHelpTrigger && activeHelpTrigger !== triggerEl) {
    activeHelpTrigger.classList.remove("is-open");
  }
  activeHelpTrigger = triggerEl;
  triggerEl.classList.add("is-open");
  el.helpTooltip.textContent = text;
  el.helpTooltip.hidden = false;
  positionHelpTooltip(triggerEl);
}

function hideHelpTooltip() {
  if (activeHelpTrigger) {
    activeHelpTrigger.classList.remove("is-open");
    activeHelpTrigger = null;
  }
  pinnedHelpTrigger = null;
  if (el.helpTooltip) {
    el.helpTooltip.hidden = true;
  }
}

function initHelpTooltips() {
  if (!el.helpTooltip) return;

  document.addEventListener("mouseover", (e) => {
    const trigger = e.target.closest?.(".help-tip");
    if (trigger && trigger !== activeHelpTrigger) {
      showHelpTooltip(trigger);
    }
  });

  document.addEventListener("mouseout", (e) => {
    const trigger = e.target.closest?.(".help-tip");
    if (trigger && trigger === activeHelpTrigger && trigger !== pinnedHelpTrigger) {
      hideHelpTooltip();
    }
  });

  document.addEventListener("focusin", (e) => {
    const trigger = e.target.closest?.(".help-tip");
    if (trigger) {
      showHelpTooltip(trigger);
    }
  });

  document.addEventListener("focusout", (e) => {
    const trigger = e.target.closest?.(".help-tip");
    if (trigger && trigger === activeHelpTrigger && trigger !== pinnedHelpTrigger) {
      hideHelpTooltip();
    }
  });

  document.addEventListener("click", (e) => {
    const trigger = e.target.closest?.(".help-tip");
    if (trigger) {
      e.preventDefault();
      e.stopPropagation();
      if (pinnedHelpTrigger === trigger) {
        hideHelpTooltip();
      } else {
        pinnedHelpTrigger = trigger;
        showHelpTooltip(trigger);
      }
      return;
    }
    if (activeHelpTrigger) {
      hideHelpTooltip();
    }
  });

  window.addEventListener("scroll", () => {
    if (activeHelpTrigger) hideHelpTooltip();
  }, true);

  window.addEventListener("resize", () => {
    if (activeHelpTrigger) positionHelpTooltip(activeHelpTrigger);
  });
}

function wireDropzone(fileInput, labelEl, defaultTitle) {
  const dropzone = fileInput.closest(".dropzone");
  const updateLabel = () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) {
      labelEl.innerHTML = `<strong>${escapeHtml(file.name)}</strong><span>${(file.size / 1024).toFixed(1)} KB selected</span>`;
    } else {
      labelEl.innerHTML = `<strong>${defaultTitle}</strong>`;
    }
  };
  fileInput.addEventListener("change", updateLabel);

  if (dropzone) {
    ["dragenter", "dragover"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      })
    );
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        updateLabel();
      }
    });
  }
}

wireDropzone(el.upSamples, el.upSamplesLabel, "Choose or drop samples.csv");
wireDropzone(el.upSensors, el.upSensorsLabel, "Choose or drop sensors.csv or sensors.geojson");
wireDropzone(el.upCity, el.upCityLabel, "Optional Polygon GeoJSON");

el.uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.uploadError.hidden = true;
  el.uploadError.textContent = "";

  const name = el.upName.value.trim();
  const samplesFile = el.upSamples.files && el.upSamples.files[0];
  const sensorsFile = el.upSensors.files && el.upSensors.files[0];
  const cityFile = el.upCity.files && el.upCity.files[0];

  if (!name || !samplesFile || !sensorsFile) {
    el.uploadError.textContent = "Please provide a dataset name, samples.csv, and a sensors file.";
    el.uploadError.hidden = false;
    return;
  }

  el.btnSubmitUpload.disabled = true;
  el.btnSubmitUpload.textContent = "Uploading…";

  try {
    const samplesCsv = await readFileAsText(samplesFile);
    const sensorsText = await readFileAsText(sensorsFile);
    const isSensorsGeojson =
      sensorsFile.name.toLowerCase().endsWith(".geojson") ||
      sensorsFile.name.toLowerCase().endsWith(".json") ||
      sensorsText.trim().startsWith("{");

    let sensorsCsv = null;
    let sensorsGeojson = null;
    if (isSensorsGeojson) {
      try {
        sensorsGeojson = JSON.parse(sensorsText);
      } catch {
        throw new Error(`"${sensorsFile.name}" is not valid JSON/GeoJSON.`);
      }
    } else {
      sensorsCsv = sensorsText;
    }

    let cityGeojson = null;
    if (cityFile) {
      const cityText = await readFileAsText(cityFile);
      try {
        cityGeojson = JSON.parse(cityText);
      } catch {
        throw new Error(`"${cityFile.name}" is not valid GeoJSON.`);
      }
    }

    const payload = {
      name,
      samples_csv: samplesCsv,
      sensors_csv: sensorsCsv,
      sensors_geojson: sensorsGeojson,
      city_geojson: cityGeojson,
      resample_freq: el.upResample.value || null,
    };

    const summary = await uploadDataset(payload);
    state.datasets.push(summary);
    state.activeDataset = summary;
    populateDatasetSelect();
    renderDiagnostics(summary);
    populateExperimentForm(summary);
    closeUploadModal();
    el.uploadForm.reset();
    showToast(`Uploaded "${summary.name}" (${summary.n_sensors} sensors).`, "success");
    await executeExperiment(false);
  } catch (err) {
    el.uploadError.textContent = err.message;
    el.uploadError.hidden = false;
  } finally {
    el.btnSubmitUpload.disabled = false;
    el.btnSubmitUpload.textContent = "Upload & Validate";
  }
});

// Initialize Interactive Layout & Start Workbench
initSplitResizer();
initHelpTooltips();
bootstrap();
