/**
 * SensingBee v2 Hybrid REST + Static GitHub Pages API client (vanilla ES6).
 *
 * Automatically detects whether a live FastAPI backend is reachable:
 *  - "live": calls FastAPI endpoints (same-origin or user-configured Live API URL)
 *  - "static": serves precomputed Newcastle experiments from ./static-data/manifest.json
 *              and generates RFC 7946 GeoJSON client-side for GitHub Pages hosting.
 */

const STORAGE_KEY_API_BASE = "sensingbee_api_base";

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const runtime = {
  mode: "live", // "live" | "static"
  baseUrl: "",
  manifest: null,
  staticResultCache: new Map(),
  lastExperiment: null,
  initialized: false,
};

function normalizeBaseUrl(url) {
  if (!url || typeof url !== "string") return "";
  return url.trim().replace(/\/+$/, "");
}

function buildUrl(path) {
  return `${runtime.baseUrl}${path}`;
}

async function requestJson(url, options = {}) {
  const { timeoutMs, ...fetchOptions } = options;
  const controller = timeoutMs ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;

  let response;
  try {
    response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...(fetchOptions.headers || {}),
      },
      ...(controller ? { signal: controller.signal } : {}),
      ...fetchOptions,
    });
  } finally {
    if (timer) clearTimeout(timer);
  }

  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (data && typeof data === "object") {
      if (typeof data.detail === "string") {
        message = data.detail;
      } else if (Array.isArray(data.detail)) {
        message = data.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
            return loc ? `${loc}: ${item.msg}` : item.msg;
          })
          .join("; ");
      }
    } else if (typeof data === "string" && data.trim()) {
      message = data.trim();
    }
    throw new ApiError(message, response.status, data);
  }

  return data;
}

async function probeHealth(baseUrl, timeoutMs = 2000) {
  const url = `${normalizeBaseUrl(baseUrl)}/api/health`;
  const data = await requestJson(url, { method: "GET", timeoutMs });
  if (!data || data.status !== "ok") {
    throw new ApiError("Endpoint did not return a valid SensingBee health response.", 502, data);
  }
  return data;
}

async function loadStaticManifest() {
  const resp = await fetch("./static-data/manifest.json", { cache: "no-cache" });
  if (!resp.ok) {
    throw new ApiError(`Static demo manifest not found (${resp.status})`, resp.status);
  }
  const manifest = await resp.json();
  if (!manifest || !manifest.dataset || !Array.isArray(manifest.experiments)) {
    throw new ApiError("Invalid static demo manifest format.", 500);
  }
  return manifest;
}

export function getApiStatus() {
  return {
    mode: runtime.mode,
    baseUrl: runtime.baseUrl,
    hasStaticBundle: Boolean(runtime.manifest),
    precomputedCount: runtime.manifest ? runtime.manifest.experiments.length : 0,
  };
}

export async function initApiMode() {
  let savedBase = "";
  try {
    savedBase = normalizeBaseUrl(window.localStorage.getItem(STORAGE_KEY_API_BASE) || "");
  } catch {
    savedBase = "";
  }

  // 1. Try user-saved custom Live API URL first
  if (savedBase) {
    try {
      await probeHealth(savedBase, 2500);
      runtime.mode = "live";
      runtime.baseUrl = savedBase;
      runtime.initialized = true;
      return getApiStatus();
    } catch {
      // Fall through to same-origin or static demo
    }
  }

  // 2. Try same-origin FastAPI backend (/api/health)
  try {
    await probeHealth("", 1600);
    runtime.mode = "live";
    runtime.baseUrl = "";
    runtime.initialized = true;
    return getApiStatus();
  } catch {
    // 3. Fall back to Static GitHub Pages precomputed bundle
    const manifest = await loadStaticManifest();
    runtime.mode = "static";
    runtime.baseUrl = "";
    runtime.manifest = manifest;
    runtime.initialized = true;
    return getApiStatus();
  }
}

export async function connectLiveBackend(url) {
  const cleaned = normalizeBaseUrl(url);
  await probeHealth(cleaned, 4000);
  runtime.mode = "live";
  runtime.baseUrl = cleaned;
  try {
    if (cleaned) window.localStorage.setItem(STORAGE_KEY_API_BASE, cleaned);
    else window.localStorage.removeItem(STORAGE_KEY_API_BASE);
  } catch {
    // ignore storage errors
  }
  return getApiStatus();
}

export async function useStaticDemoMode() {
  if (!runtime.manifest) {
    runtime.manifest = await loadStaticManifest();
  }
  runtime.mode = "static";
  runtime.baseUrl = "";
  try {
    window.localStorage.removeItem(STORAGE_KEY_API_BASE);
  } catch {
    // ignore storage errors
  }
  return getApiStatus();
}

function findStaticExperimentEntry(spec) {
  const list = runtime.manifest?.experiments || [];
  if (!list.length) {
    throw new ApiError("No precomputed experiments found in static bundle.", 404);
  }

  const targetVar = spec.target_variable || "NO2";
  const cv = spec.cv_strategy || "spatial_block";
  const geoMode = spec.include_urban_features === false ? "none" : (spec.geo_feature_mode || "kde");

  const exact = list.find(
    (e) =>
      e.target_variable === targetVar &&
      e.cv_strategy === cv &&
      e.geo_feature_mode === geoMode
  );
  if (exact) return { entry: exact, exact: true };

  const varAndCv = list.find(
    (e) => e.target_variable === targetVar && e.cv_strategy === cv
  );
  if (varAndCv) return { entry: varAndCv, exact: false };

  const varOnly = list.find((e) => e.target_variable === targetVar);
  if (varOnly) return { entry: varOnly, exact: false };

  const def = list.find((e) => e.key === runtime.manifest.default_key) || list[0];
  return { entry: def, exact: false };
}

function buildGeoJsonClientSide(result) {
  const features = [];
  const kdeLayers = result.grid_kde_layers || {};

  (result.grid_predictions || []).forEach((cell, idx) => {
    const props = {
      feature_type: "grid_cell",
      cell_id: Number(cell.cell_id),
      prediction: Number(cell.prediction),
      lower: Number(cell.lower),
      upper: Number(cell.upper),
      interval_width: Number(cell.interval_width),
      nearest_sensor_m: Number(cell.nearest_sensor_m),
      di_score: Number(cell.di_score),
      within_aoa: Boolean(cell.within_aoa),
    };
    Object.entries(kdeLayers).forEach(([cat, vals]) => {
      if (Array.isArray(vals) && idx < vals.length) {
        const key = cat.startsWith("kde_") && cat.endsWith("_km2") ? cat : `kde_${cat}_km2`;
        props[key] = Number(vals[idx]);
      }
    });
    features.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: [Number(cell.lon), Number(cell.lat)] },
      properties: props,
    });
  });

  (result.sensors || []).forEach((s) => {
    features.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: [Number(s.lon), Number(s.lat)] },
      properties: {
        feature_type: "sensor",
        sensor_name: s.sensor_name,
        observed: Number(s.observed),
        oof_prediction: s.oof_prediction == null ? null : Number(s.oof_prediction),
        residual: s.residual == null ? null : Number(s.residual),
      },
    });
  });

  (result.recommended_sensors || []).forEach((r) => {
    features.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: [Number(r.lon), Number(r.lat)] },
      properties: {
        feature_type: "recommended_sensor",
        rank: Number(r.rank),
        uncertainty_width: Number(r.uncertainty_width),
        nearest_sensor_m: Number(r.nearest_sensor_m),
        score: Number(r.score),
        outside_aoa: Boolean(r.outside_aoa),
      },
    });
  });

  return {
    type: "FeatureCollection",
    metadata: {
      experiment_id: result.experiment_id,
      dataset_id: result.spec?.dataset_id,
      target_variable: result.spec?.target_variable,
      timestamp_used: result.timestamp_used,
      best_model: result.best_model,
      cv_strategy: result.spec?.cv_strategy,
      geo_feature_mode: result.spec?.geo_feature_mode,
      selected_bandwidth_m: result.selected_bandwidth_m,
      geo_categories_used: result.geo_categories_used || [],
      aoa_coverage_fraction: result.aoa_coverage_fraction,
      aoa_threshold: result.aoa_threshold,
    },
    features,
  };
}

export async function getHealth() {
  if (runtime.mode === "static") {
    return { status: "ok", mode: "static", version: "2.0.0a1" };
  }
  return requestJson(buildUrl("/api/health"), { method: "GET" });
}

export async function listDatasets() {
  if (runtime.mode === "static") {
    return [runtime.manifest.dataset];
  }
  return requestJson(buildUrl("/api/datasets"), { method: "GET" });
}

export async function getDataset(datasetId) {
  if (runtime.mode === "static") {
    if (runtime.manifest?.dataset?.dataset_id === datasetId) {
      return runtime.manifest.dataset;
    }
    throw new ApiError(`Dataset "${datasetId}" is not in the static demo bundle.`, 404);
  }
  return requestJson(buildUrl(`/api/datasets/${encodeURIComponent(datasetId)}`), {
    method: "GET",
  });
}

export async function loadNewcastleDemo() {
  if (runtime.mode === "static") {
    return runtime.manifest.dataset;
  }
  return requestJson(buildUrl("/api/datasets/demo/newcastle"), { method: "POST" });
}

export async function uploadDataset(uploadRequest) {
  if (runtime.mode === "static") {
    throw new ApiError(
      "Custom dataset upload requires a Live FastAPI backend. Click 'Static Demo' in the top bar to connect a local or hosted SensingBee API.",
      503
    );
  }
  return requestJson(buildUrl("/api/datasets/upload"), {
    method: "POST",
    body: JSON.stringify(uploadRequest),
  });
}

export async function runExperiment(spec) {
  if (runtime.mode === "static") {
    const { entry, exact } = findStaticExperimentEntry(spec);
    if (!runtime.staticResultCache.has(entry.file)) {
      const resp = await fetch(`./static-data/${entry.file}`, { cache: "no-cache" });
      if (!resp.ok) {
        throw new ApiError(`Failed to load precomputed result "${entry.file}" (${resp.status})`, resp.status);
      }
      runtime.staticResultCache.set(entry.file, await resp.json());
    }
    const result = structuredClone(runtime.staticResultCache.get(entry.file));
    runtime.lastExperiment = result;
    result._staticNotice = exact
      ? null
      : `Loaded closest precomputed static run (${entry.target_variable} · ${entry.cv_strategy} · ${entry.geo_feature_mode}). Connect a Live Backend for arbitrary custom parameters.`;
    return result;
  }

  const result = await requestJson(buildUrl("/api/experiments/run"), {
    method: "POST",
    body: JSON.stringify(spec),
  });
  runtime.lastExperiment = result;
  return result;
}

export async function getExperiment(experimentId) {
  if (runtime.mode === "static") {
    if (runtime.lastExperiment && runtime.lastExperiment.experiment_id === experimentId) {
      return runtime.lastExperiment;
    }
    throw new ApiError(`Experiment "${experimentId}" not cached in static session.`, 404);
  }
  return requestJson(buildUrl(`/api/experiments/${encodeURIComponent(experimentId)}`), {
    method: "GET",
  });
}

export async function getExperimentGeoJSON(experimentId) {
  if (runtime.mode === "static") {
    if (runtime.lastExperiment && runtime.lastExperiment.experiment_id === experimentId) {
      return buildGeoJsonClientSide(runtime.lastExperiment);
    }
    throw new ApiError("Run or load an experiment first to export GeoJSON.", 404);
  }
  return requestJson(
    buildUrl(`/api/experiments/${encodeURIComponent(experimentId)}/geojson`),
    { method: "GET" }
  );
}
