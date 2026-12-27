/**
 * SensingBee v2 Frontend Application Controller.
 * Coordinates dataset lifecycle, diagnostics, experiment execution, map canvas,
 * scientific analytics charts, file uploads (FileReader -> JSON), and GIS exports.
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
  formatGeoMode,
  formatCategoryName,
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
};

// DOM References
const el = {
  btnBackendMode: document.getElementById("btn-backend-mode"),
  backendModeLabel: document.getElementById("backend-mode-label"),
  datasetSelect: document.getElementById("dataset-select"),
  btnLoadDemo: document.getElementById("btn-load-demo"),
  btnOpenUpload: document.getElementById("btn-open-upload"),
  btnExportGeojson: document.getElementById("btn-export-geojson"),
  btnExportJson: document.getElementById("btn-export-json"),

  // Diagnostics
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

  // Experiment Form
  expForm: document.getElementById("experiment-form"),
  cfgVariable: document.getElementById("cfg-variable"),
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

  // Summary KPIs
  kpiBestModel: document.getElementById("kpi-best-model"),
  kpiBestR2: document.getElementById("kpi-best-r2"),
  kpiBestRmse: document.getElementById("kpi-best-rmse"),
  kpiPicp: document.getElementById("kpi-picp"),
  kpiTargetCi: document.getElementById("kpi-target-ci"),
  kpiMpiw: document.getElementById("kpi-mpiw"),
  kpiAoaCoverage: document.getElementById("kpi-aoa-coverage"),
  kpiAoaThreshold: document.getElementById("kpi-aoa-threshold"),
  kpiGridCells: document.getElementById("kpi-grid-cells"),
  kpiBandwidth: document.getElementById("kpi-bandwidth"),
  kpiTimestampUsed: document.getElementById("kpi-timestamp-used"),
  summaryNotes: document.getElementById("summary-notes"),
  geoWarningsRibbon: document.getElementById("geo-warnings-ribbon"),

  // Map Controls
  kdeLayerSelectWrap: document.getElementById("kde-layer-select-wrap"),
  kdeLayerSelect: document.getElementById("kde-layer-select"),
  mapViewport: document.getElementById("map-viewport"),
  mapCanvas: document.getElementById("spatial-map-canvas"),
  mapTooltip: document.getElementById("map-tooltip"),
  mapLegend: document.getElementById("map-legend"),
  legendTitle: document.getElementById("legend-title"),
  legendCanvas: document.getElementById("legend-gradient-canvas"),
  legendAoaMarker: document.getElementById("legend-aoa-marker"),
  legendMin: document.getElementById("legend-min"),
  legendMid: document.getElementById("legend-mid"),
  legendMax: document.getElementById("legend-max"),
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

  // Analytics Panes & Badges
  leakageBanner: document.getElementById("leakage-banner"),
  benchmarkContainer: document.getElementById("benchmark-table-container"),
  geoAblationContainer: document.getElementById("geo-ablation-container"),
  featureContainer: document.getElementById("feature-importance-container"),
  sparsityContainer: document.getElementById("sparsity-chart-container"),
  placementContainer: document.getElementById("placement-table-container"),
  badgeModels: document.getElementById("badge-models"),
  badgeGeoAblation: document.getElementById("badge-geo-ablation"),
  badgeFeatures: document.getElementById("badge-features"),
  badgeSparsity: document.getElementById("badge-sparsity"),
  badgePlacement: document.getElementById("badge-placement"),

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

  // Toasts
  toastContainer: document.getElementById("toast-container"),
};

// Initialize Map Renderer
const mapRenderer = new SpatialMapRenderer({
  canvas: el.mapCanvas,
  viewport: el.mapViewport,
  tooltipEl: el.mapTooltip,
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

// Utility Helpers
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

// Render Dataset Diagnostics & Populate Form
function populateDatasetSelect() {
  el.datasetSelect.innerHTML = "";
  for (const ds of state.datasets) {
    const opt = document.createElement("option");
    opt.value = ds.dataset_id;
    opt.textContent = `${ds.name} (${ds.n_sensors} sensors)`;
    el.datasetSelect.appendChild(opt);
  }
  if (state.activeDataset) {
    el.datasetSelect.value = state.activeDataset.dataset_id;
  }
}

function renderDiagnostics(summary) {
  el.diagName.textContent = summary.name;
  el.diagCrsMetric.textContent = summary.crs_metric || "Metric UTM";
  el.diagCrsSource.textContent = `Src: ${summary.crs_source || "EPSG:4326"}`;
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

  el.diagWarnings.innerHTML = "";
  if (Array.isArray(summary.warnings) && summary.warnings.length > 0) {
    for (const w of summary.warnings) {
      const div = document.createElement("div");
      div.className = "warning-pill";
      div.textContent = w;
      el.diagWarnings.appendChild(div);
    }
  } else {
    const ok = document.createElement("div");
    ok.className = "ok-pill";
    ok.textContent = "No data quality warnings detected.";
    el.diagWarnings.appendChild(ok);
  }
}

function populateExperimentForm(summary) {
  // Variables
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
  }

  // Timestamps
  el.cfgTimestamp.innerHTML = "";
  const latestOpt = document.createElement("option");
  latestOpt.value = "";
  latestOpt.textContent = "Latest available timestamp";
  el.cfgTimestamp.appendChild(latestOpt);

  const timestamps = [...(summary.timestamps || [])].reverse();
  for (const ts of timestamps) {
    const opt = document.createElement("option");
    opt.value = ts;
    opt.textContent = ts;
    el.cfgTimestamp.appendChild(opt);
  }

  // Clamp k_neighbors gently if sensor network is small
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

function renderSummaryKpis(result) {
  const bestMetrics =
    (result.metrics || []).find((m) => m.model === result.best_model) ||
    (result.metrics || [])[0];

  el.kpiBestModel.textContent = formatModelName(result.best_model);
  if (bestMetrics) {
    el.kpiBestR2.hidden = false;
    el.kpiBestR2.textContent = `R² ${Number(bestMetrics.r2).toFixed(3)}`;
    el.kpiBestRmse.textContent = `RMSE ${Number(bestMetrics.rmse).toFixed(3)} · MAE ${Number(bestMetrics.mae).toFixed(3)} (${formatCvName(bestMetrics.cv_strategy)})`;
    el.kpiPicp.textContent =
      bestMetrics.picp !== null && bestMetrics.picp !== undefined
        ? `${(bestMetrics.picp * 100).toFixed(1)}%`
        : "—";
    el.kpiTargetCi.textContent = `target ${Math.round((result.spec.confidence_level || 0.9) * 100)}%`;
    el.kpiMpiw.textContent =
      bestMetrics.mpiw !== null && bestMetrics.mpiw !== undefined
        ? `Mean interval width: ${Number(bestMetrics.mpiw).toFixed(3)}`
        : "Mean interval width: —";
  } else {
    el.kpiBestR2.hidden = true;
    el.kpiBestRmse.textContent = "—";
    el.kpiPicp.textContent = "—";
    el.kpiTargetCi.textContent = "";
    el.kpiMpiw.textContent = "—";
  }

  el.kpiAoaCoverage.textContent = `${(Number(result.aoa_coverage_fraction || 0) * 100).toFixed(1)}%`;
  el.kpiAoaThreshold.textContent = `DI threshold: ${Number(result.aoa_threshold || 0).toFixed(3)}`;
  el.kpiGridCells.textContent = `${(result.grid_predictions || []).length.toLocaleString()} cells`;

  if (
    result.selected_bandwidth_m !== null &&
    result.selected_bandwidth_m !== undefined &&
    Number.isFinite(result.selected_bandwidth_m)
  ) {
    el.kpiBandwidth.textContent = `h* = ${Math.round(result.selected_bandwidth_m)} m`;
    el.kpiBandwidth.hidden = false;
  } else {
    el.kpiBandwidth.hidden = true;
  }

  const geoModeLabel = formatGeoMode((result.spec && result.spec.geo_feature_mode) || "kde");
  const nCats = (result.geo_categories_used || []).length;
  const catNote = nCats > 0 ? ` · ${nCats} POI cats` : "";
  el.kpiTimestampUsed.textContent = `${geoModeLabel}${catNote} · ${result.timestamp_used}`;

  if (Array.isArray(result.summary_notes) && result.summary_notes.length > 0) {
    el.summaryNotes.innerHTML = result.summary_notes
      .map((note) => `<span class="note-item">${note.replaceAll("<", "&lt;")}</span>`)
      .join("");
    el.summaryNotes.hidden = false;
  } else {
    el.summaryNotes.hidden = true;
    el.summaryNotes.innerHTML = "";
  }

  if (Array.isArray(result.geo_warnings) && result.geo_warnings.length > 0) {
    el.geoWarningsRibbon.innerHTML = result.geo_warnings
      .map((w) => `<div class="geo-warning-item">${w.replaceAll("<", "&lt;")}</div>`)
      .join("");
    el.geoWarningsRibbon.hidden = false;
  } else {
    el.geoWarningsRibbon.hidden = true;
    el.geoWarningsRibbon.innerHTML = "";
  }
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
    opt.textContent = "No KDE layers available";
    el.kdeLayerSelect.appendChild(opt);
    el.kdeLayerSelect.disabled = true;
  } else {
    el.kdeLayerSelect.disabled = false;
    for (const name of layers) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = `${formatCategoryName(name)} (pts/km²)`;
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

  renderSummaryKpis(result);
  mapRenderer.setData(result);
  populateKdeLayerSelector(result);
  setMapOverlay(false);

  renderLeakageComparison(
    el.leakageBanner,
    result.metrics,
    result.leakage_comparison
  );
  renderBenchmarkTable(el.benchmarkContainer, result.metrics, result.best_model);
  renderGeoAblation(
    el.geoAblationContainer,
    result.geo_ablation,
    result.geo_warnings,
    result.selected_bandwidth_m
  );
  renderFeatureImportanceChart(el.featureContainer, result.feature_importances);
  renderSparsityChart(el.sparsityContainer, result.sparsity_curve);
  renderPlacementTable(el.placementContainer, result.recommended_sensors, {
    onHover: (rank) => mapRenderer.highlightRecommendation(rank, false),
    onSelect: (rank) => {
      mapRenderer.highlightRecommendation(rank, true);
      el.mapViewport.scrollIntoView({ behavior: "smooth", block: "nearest" });
    },
  });

  el.badgeModels.textContent = String((result.metrics || []).length);
  el.badgeGeoAblation.textContent = String((result.geo_ablation || []).length);
  el.badgeFeatures.textContent = String((result.feature_importances || []).length);
  el.badgeSparsity.textContent = String((result.sparsity_curve || []).length);
  el.badgePlacement.textContent = String((result.recommended_sensors || []).length);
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

  state.isRunning = true;
  el.btnRun.disabled = true;
  el.btnRun.classList.add("loading");
  el.btnRun.querySelector(".btn-run-label").textContent = "Running Spatial CV & Kriging…";
  setMapOverlay(
    true,
    `Running ${spec.models.length} model(s) on ${spec.target_variable} (${formatCvName(spec.cv_strategy)})…`,
    true
  );

  try {
    const result = await runExperiment(spec);
    renderExperimentResult(result);
    if (result._staticNotice) {
      showToast(result._staticNotice, "info");
    } else if (!silentToast) {
      showToast(
        `Completed: ${formatModelName(result.best_model)} won on ${spec.target_variable} (${result.grid_predictions.length} grid cells).`,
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
    el.btnRun.querySelector(".btn-run-label").textContent = "Run Spatial Interpolation";
  }
}

async function selectDatasetById(datasetId, autoRun = false) {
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
    el.btnBackendMode.classList.toggle("btn-mode-static", isStatic);
    el.btnBackendMode.classList.toggle("btn-mode-live", !isStatic);
  }
  if (el.backendModeLabel) {
    el.backendModeLabel.textContent = isStatic ? "Static Demo" : "Live API";
  }
  if (el.backendStatusText) {
    el.backendStatusText.textContent = isStatic
      ? `Static GitHub Pages Demo (${status.precomputedCount} precomputed Newcastle runs)`
      : `Live FastAPI (${status.baseUrl || window.location.origin})`;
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
      // Align initial selector with default precomputed spatial_block + KDE run
      if (el.cfgCv) el.cfgCv.value = "spatial_block";
      if (el.cfgGeoMode) el.cfgGeoMode.value = "kde";
      if (el.cfgSparsity) el.cfgSparsity.checked = true;
    }

    // Run an immediate initial experiment so the workbench opens with a rich surface
    await executeExperiment(true);
  } catch (err) {
    setMapOverlay(true, `Unable to initialize backend: ${err.message}`, false);
    showToast(`Initialization failed: ${err.message}`, "error");
  }
}

// Event Wiring: Topbar & Dataset Lifecycle
el.datasetSelect.addEventListener("change", () => {
  const id = el.datasetSelect.value;
  if (id) selectDatasetById(id, false);
});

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
    showToast("Loaded Newcastle Urban Observatory demo dataset.", "success");
    await executeExperiment(true);
  } catch (err) {
    showToast(`Failed to load Newcastle demo: ${err.message}`, "error");
  } finally {
    el.btnLoadDemo.disabled = false;
  }
});

// Exports
el.btnExportGeojson.addEventListener("click", async () => {
  if (!state.activeResult) return;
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
  const fname = `sensingbee_experiment_${state.activeResult.experiment_id}.json`;
  triggerDownload(
    JSON.stringify(state.activeResult, null, 2),
    fname,
    "application/json"
  );
  showToast("Exported reproducible ExperimentSpec & Result JSON.", "success");
});

// Experiment Form Events
el.cfgCv.addEventListener("change", syncCvControls);
el.cfgGeoMode.addEventListener("change", syncGeoControls);
el.expForm.addEventListener("submit", (e) => {
  e.preventDefault();
  executeExperiment(false);
});

// Map Layer Tabs & Overlay Toggles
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
el.ovSensors.addEventListener("change", () =>
  mapRenderer.setOverlay("sensors", el.ovSensors.checked)
);
el.ovAoaMask.addEventListener("change", () =>
  mapRenderer.setOverlay("aoaMask", el.ovAoaMask.checked)
);
el.ovRecommended.addEventListener("change", () =>
  mapRenderer.setOverlay("recommended", el.ovRecommended.checked)
);
el.ovBoundary.addEventListener("change", () =>
  mapRenderer.setOverlay("boundary", el.ovBoundary.checked)
);

el.btnZoomIn.addEventListener("click", () => mapRenderer.zoomBy(1.3));
el.btnZoomOut.addEventListener("click", () => mapRenderer.zoomBy(1 / 1.3));
el.btnResetView.addEventListener("click", () => mapRenderer.resetView());

// Analytics Tabs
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

// Upload Dataset Modal & Drag/Drop Support
function openUploadModal() {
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
    if (!el.uploadModal.hidden) closeUploadModal();
    if (el.backendModal && !el.backendModal.hidden) closeBackendModal();
  }
});

function wireDropzone(fileInput, labelEl, defaultTitle) {
  const dropzone = fileInput.closest(".dropzone");
  const updateLabel = () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) {
      labelEl.innerHTML = `<strong>${file.name.replaceAll("<", "&lt;")}</strong><span>${(file.size / 1024).toFixed(1)} KB selected</span>`;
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

// Start Workbench
bootstrap();
