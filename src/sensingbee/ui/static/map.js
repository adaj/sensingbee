/**
 * SensingBee v2 Interactive Geospatial Map Canvas Renderer.
 * Renders interpolated grids, conformal uncertainty widths, Area of Applicability (AoA)
 * hatching masks, city polygon outlines, observed sensors, and recommended sensor pins.
 */

const METERS_PER_DEG_LAT = 110540.0;
const METERS_PER_DEG_LON_EQ = 111320.0;

// Perceptually uniform scientific colormaps (key stops interpolated to 256-entry RGB LUTs)
const VIRIDIS_STOPS = [
  [0.0, [68, 1, 84]],
  [0.14, [72, 40, 120]],
  [0.28, [62, 74, 137]],
  [0.43, [49, 104, 142]],
  [0.57, [38, 130, 142]],
  [0.71, [53, 183, 121]],
  [0.86, [144, 215, 67]],
  [1.0, [253, 231, 37]],
];

const PLASMA_STOPS = [
  [0.0, [13, 8, 135]],
  [0.16, [84, 2, 163]],
  [0.33, [139, 10, 165]],
  [0.5, [185, 50, 137]],
  [0.67, [219, 92, 104]],
  [0.83, [244, 136, 73]],
  [1.0, [240, 249, 33]],
];

// Perceptually uniform YlGnBu / Mako-inspired palette for KDE density (points/km²)
const KDE_STOPS = [
  [0.0, [247, 252, 240]],
  [0.18, [204, 235, 197]],
  [0.36, [123, 204, 196]],
  [0.56, [67, 162, 202]],
  [0.78, [8, 104, 172]],
  [1.0, [8, 48, 107]],
];

function buildColorLut(stops) {
  const lut = new Array(256);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const span = Math.max(1e-9, s1[0] - s0[0]);
    const u = Math.min(1, Math.max(0, (t - s0[0]) / span));
    const r = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * u);
    const g = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * u);
    const b = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * u);
    lut[i] = [r, g, b];
  }
  return lut;
}

const VIRIDIS_LUT = buildColorLut(VIRIDIS_STOPS);
const PLASMA_LUT = buildColorLut(PLASMA_STOPS);
const KDE_LUT = buildColorLut(KDE_STOPS);

function formatKdeCategory(name) {
  if (!name) return "KDE Density";
  const cleaned = String(name)
    .replace(/^kde_/, "")
    .replace(/_km2$/, "")
    .replaceAll("_", " ");
  return cleaned.replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function sampleLut(lut, norm) {
  const idx = Math.max(0, Math.min(255, Math.round(norm * 255)));
  return lut[idx];
}

function sampleAoaColor(diScore, threshold, maxDi) {
  const safeThr = Math.max(1e-6, threshold || 1.0);
  if (diScore <= safeThr) {
    // Cool teal-green gradient inside AoA (0 -> threshold)
    const t = Math.max(0, Math.min(1, diScore / safeThr));
    const r = Math.round(13 + (167 - 13) * t);
    const g = Math.round(148 + (243 - 148) * t);
    const b = Math.round(136 + (208 - 136) * t);
    return [r, g, b];
  }
  // Warm amber -> crimson outside AoA (threshold -> maxDi)
  const upperSpan = Math.max(safeThr * 0.5, maxDi - safeThr);
  const t = Math.max(0, Math.min(1, (diScore - safeThr) / upperSpan));
  const r = Math.round(251 + (185 - 251) * t);
  const g = Math.round(191 + (28 - 191) * t);
  const b = Math.round(36 + (28 - 36) * t);
  return [r, g, b];
}

function rgbStr([r, g, b], alpha = 1) {
  return alpha < 1 ? `rgba(${r},${g},${b},${alpha})` : `rgb(${r},${g},${b})`;
}

function formatNum(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return Number(val).toFixed(digits);
}

function formatMeters(m) {
  if (m === null || m === undefined || !Number.isFinite(m)) return "—";
  if (m >= 1000) return `${(m / 1000).toFixed(2)} km`;
  return `${Math.round(m)} m`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function extractPolygonRings(geojson) {
  const polygons = [];
  if (!geojson || typeof geojson !== "object") return polygons;

  const visitGeometry = (geom) => {
    if (!geom || typeof geom !== "object") return;
    if (geom.type === "Polygon" && Array.isArray(geom.coordinates)) {
      polygons.push(geom.coordinates);
    } else if (geom.type === "MultiPolygon" && Array.isArray(geom.coordinates)) {
      for (const poly of geom.coordinates) {
        if (Array.isArray(poly)) polygons.push(poly);
      }
    } else if (geom.type === "GeometryCollection" && Array.isArray(geom.geometries)) {
      for (const g of geom.geometries) visitGeometry(g);
    } else if (geom.type === "Feature") {
      visitGeometry(geom.geometry);
    } else if (geom.type === "FeatureCollection" && Array.isArray(geom.features)) {
      for (const f of geom.features) visitGeometry(f);
    }
  };

  visitGeometry(geojson);
  return polygons;
}

function medianPositiveStep(sortedVals) {
  const diffs = [];
  for (let i = 1; i < sortedVals.length; i++) {
    const d = sortedVals[i] - sortedVals[i - 1];
    if (d > 1.0) diffs.push(d);
  }
  if (!diffs.length) return null;
  diffs.sort((a, b) => a - b);
  return diffs[Math.floor(diffs.length * 0.25)];
}

export class SpatialMapRenderer {
  constructor(options) {
    this.canvas = options.canvas;
    this.viewport = options.viewport;
    this.tooltipEl = options.tooltipEl;
    this.legendEl = options.legendEl;
    this.legendTitleEl = options.legendTitleEl;
    this.legendCanvas = options.legendCanvas;
    this.legendAoaMarkerEl = options.legendAoaMarkerEl;
    this.legendMinEl = options.legendMinEl;
    this.legendMidEl = options.legendMidEl;
    this.legendMaxEl = options.legendMaxEl;
    this.scaleBarEl = options.scaleBarEl;
    this.scaleLabelEl = options.scaleLabelEl;
    this.scaleLineEl = options.scaleLineEl;

    this.ctx = this.canvas.getContext("2d");
    this.result = null;

    this.layer = "prediction"; // 'prediction' | 'uncertainty' | 'aoa' | 'kde'
    this.kdeLayerNames = [];
    this.gridKdeLayers = {};
    this.activeKdeLayer = null;
    this.overlays = {
      sensors: true,
      aoaMask: true,
      recommended: true,
      boundary: true,
    };

    // Projection origin & bounds in local meters
    this.originLon = 0;
    this.originLat = 0;
    this.cosLat = 1;
    this.dataBounds = { minX: -1000, maxX: 1000, minY: -1000, maxY: 1000 };
    this.cellSizeX = 500;
    this.cellSizeY = 500;

    // Projected geometry caches
    this.projectedCells = [];
    this.projectedSensors = [];
    this.projectedRecs = [];
    this.projectedPolygons = [];

    // Stats for colorbars
    this.stats = {
      predMin: 0,
      predMax: 1,
      uncMin: 0,
      uncMax: 1,
      diMin: 0,
      diMax: 2,
      aoaThreshold: 1,
      kdeMin: 0,
      kdeMax: 1,
    };

    // View transform: screenX = centerX + (worldX - viewCenterX) * scale
    // screenY = centerY - (worldY - viewCenterY) * scale
    this.viewCenterX = 0;
    this.viewCenterY = 0;
    this.scale = 0.05; // pixels per meter
    this.minScale = 0.001;
    this.maxScale = 5.0;

    // Interaction state
    this.isDragging = false;
    this.dragStartX = 0;
    this.dragStartY = 0;
    this.dragOriginCenterX = 0;
    this.dragOriginCenterY = 0;
    this.hoveredItem = null;
    this.highlightedRecRank = null;

    this.width = 800;
    this.height = 500;
    this.dpr = window.devicePixelRatio || 1;
    this.hatchPattern = this._createHatchPattern();

    this._bindEvents();
    this._setupResizeObserver();
  }

  _createHatchPattern() {
    const off = document.createElement("canvas");
    off.width = 10;
    off.height = 10;
    const octx = off.getContext("2d");
    octx.clearRect(0, 0, 10, 10);
    octx.fillStyle = "rgba(185, 28, 28, 0.14)";
    octx.fillRect(0, 0, 10, 10);
    octx.strokeStyle = "rgba(185, 28, 28, 0.62)";
    octx.lineWidth = 1.4;
    octx.beginPath();
    octx.moveTo(-2, 10);
    octx.lineTo(10, -2);
    octx.moveTo(4, 12);
    octx.lineTo(12, 4);
    octx.stroke();
    return this.ctx.createPattern(off, "repeat");
  }

  _setupResizeObserver() {
    const resize = () => {
      const rect = this.viewport.getBoundingClientRect();
      this.width = Math.max(200, Math.floor(rect.width));
      this.height = Math.max(260, Math.floor(rect.height));
      this.dpr = Math.min(2.5, window.devicePixelRatio || 1);
      this.canvas.width = Math.round(this.width * this.dpr);
      this.canvas.height = Math.round(this.height * this.dpr);
      this.canvas.style.width = `${this.width}px`;
      this.canvas.style.height = `${this.height}px`;
      this.render();
    };
    resize();
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(resize);
      this._ro.observe(this.viewport);
    } else {
      window.addEventListener("resize", resize);
    }
  }

  _bindEvents() {
    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !this.result) return;
      this.isDragging = true;
      this.dragStartX = e.clientX;
      this.dragStartY = e.clientY;
      this.dragOriginCenterX = this.viewCenterX;
      this.dragOriginCenterY = this.viewCenterY;
      this.tooltipEl.hidden = true;
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.dragStartX;
      const dy = e.clientY - this.dragStartY;
      this.viewCenterX = this.dragOriginCenterX - dx / this.scale;
      this.viewCenterY = this.dragOriginCenterY + dy / this.scale;
      this.render();
    });

    window.addEventListener("mouseup", () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.result) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        this.zoomAt(px, py, factor);
      },
      { passive: false }
    );

    this.canvas.addEventListener("dblclick", (e) => {
      if (!this.result) return;
      const rect = this.canvas.getBoundingClientRect();
      this.zoomAt(e.clientX - rect.left, e.clientY - rect.top, 1.5);
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (this.isDragging || !this.result) return;
      const rect = this.canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      this._handleHover(px, py);
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.hoveredItem) {
        this.hoveredItem = null;
        this.tooltipEl.hidden = true;
        this.render();
      }
    });
  }

  projectLonLat(lon, lat) {
    return {
      x: (lon - this.originLon) * this.cosLat * METERS_PER_DEG_LON_EQ,
      y: (lat - this.originLat) * METERS_PER_DEG_LAT,
    };
  }

  worldToScreen(wx, wy) {
    return {
      sx: this.width * 0.5 + (wx - this.viewCenterX) * this.scale,
      sy: this.height * 0.5 - (wy - this.viewCenterY) * this.scale,
    };
  }

  screenToWorld(sx, sy) {
    return {
      wx: this.viewCenterX + (sx - this.width * 0.5) / this.scale,
      wy: this.viewCenterY - (sy - this.height * 0.5) / this.scale,
    };
  }

  setData(result) {
    this.result = result;
    this.hoveredItem = null;
    this.highlightedRecRank = null;
    this.tooltipEl.hidden = true;

    if (!result) {
      this.projectedCells = [];
      this.projectedSensors = [];
      this.projectedRecs = [];
      this.projectedPolygons = [];
      this.kdeLayerNames = [];
      this.gridKdeLayers = {};
      this.activeKdeLayer = null;
      this.legendEl.hidden = true;
      this.scaleBarEl.hidden = true;
      this.render();
      return;
    }

    this.gridKdeLayers = result.grid_kde_layers || {};
    const namesFromField = Array.isArray(result.kde_layer_names)
      ? result.kde_layer_names
      : [];
    const fallbackNames = Object.keys(this.gridKdeLayers);
    this.kdeLayerNames = namesFromField.length ? namesFromField : fallbackNames;
    if (!this.activeKdeLayer || !this.kdeLayerNames.includes(this.activeKdeLayer)) {
      this.activeKdeLayer = this.kdeLayerNames[0] || null;
    }

    // Collect all coordinates to determine projection origin
    const lons = [];
    const lats = [];
    for (const c of result.grid_predictions || []) {
      lons.push(c.lon);
      lats.push(c.lat);
    }
    for (const s of result.sensors || []) {
      lons.push(s.lon);
      lats.push(s.lat);
    }
    const rawPolys = extractPolygonRings(result.city_geojson);
    for (const poly of rawPolys) {
      for (const ring of poly) {
        for (const pt of ring) {
          if (Array.isArray(pt) && pt.length >= 2) {
            lons.push(pt[0]);
            lats.push(pt[1]);
          }
        }
      }
    }

    if (!lons.length) {
      this.render();
      return;
    }

    const minLon = Math.min(...lons);
    const maxLon = Math.max(...lons);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    this.originLon = (minLon + maxLon) * 0.5;
    this.originLat = (minLat + maxLat) * 0.5;
    this.cosLat = Math.cos((this.originLat * Math.PI) / 180);

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    const expand = (x, y) => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    };

    // Project grid cells
    let predMin = Infinity;
    let predMax = -Infinity;
    let uncMin = Infinity;
    let uncMax = -Infinity;
    let diMin = Infinity;
    let diMax = -Infinity;

    const xs = [];
    const ys = [];
    this.projectedCells = (result.grid_predictions || []).map((cell, idx) => {
      const p = this.projectLonLat(cell.lon, cell.lat);
      expand(p.x, p.y);
      xs.push(p.x);
      ys.push(p.y);
      if (cell.prediction < predMin) predMin = cell.prediction;
      if (cell.prediction > predMax) predMax = cell.prediction;
      if (cell.interval_width < uncMin) uncMin = cell.interval_width;
      if (cell.interval_width > uncMax) uncMax = cell.interval_width;
      if (cell.di_score < diMin) diMin = cell.di_score;
      if (cell.di_score > diMax) diMax = cell.di_score;
      return { ...cell, _idx: idx, wx: p.x, wy: p.y };
    });

    // Estimate cell dimensions accurately from projected grid spacing
    const resFallback = (result.spec && result.spec.grid_resolution_m) || 500;
    const uniqueX = Array.from(new Set(xs.map((v) => Math.round(v / 5) * 5))).sort(
      (a, b) => a - b
    );
    const uniqueY = Array.from(new Set(ys.map((v) => Math.round(v / 5) * 5))).sort(
      (a, b) => a - b
    );
    const estDx = medianPositiveStep(uniqueX);
    const estDy = medianPositiveStep(uniqueY);
    this.cellSizeX = estDx && estDx <= resFallback * 2.5 ? estDx : resFallback;
    this.cellSizeY = estDy && estDy <= resFallback * 2.5 ? estDy : resFallback;

    // Project sensors
    this.projectedSensors = (result.sensors || []).map((s) => {
      const p = this.projectLonLat(s.lon, s.lat);
      expand(p.x, p.y);
      if (s.observed < predMin) predMin = s.observed;
      if (s.observed > predMax) predMax = s.observed;
      return { ...s, wx: p.x, wy: p.y };
    });

    // Project recommended sensors
    this.projectedRecs = (result.recommended_sensors || []).map((r) => {
      const p = this.projectLonLat(r.lon, r.lat);
      expand(p.x, p.y);
      return { ...r, wx: p.x, wy: p.y };
    });

    // Project city boundary polygons
    this.projectedPolygons = rawPolys.map((poly) =>
      poly.map((ring) =>
        ring.map((pt) => {
          const p = this.projectLonLat(pt[0], pt[1]);
          expand(p.x, p.y);
          return p;
        })
      )
    );

    // Pad bounds by half a grid cell
    this.dataBounds = {
      minX: minX - this.cellSizeX * 0.75,
      maxX: maxX + this.cellSizeX * 0.75,
      minY: minY - this.cellSizeY * 0.75,
      maxY: maxY + this.cellSizeY * 0.75,
    };

    if (!Number.isFinite(predMin)) predMin = 0;
    if (!Number.isFinite(predMax) || predMax === predMin) predMax = predMin + 1;
    if (!Number.isFinite(uncMin)) uncMin = 0;
    if (!Number.isFinite(uncMax) || uncMax === uncMin) uncMax = uncMin + 1;
    if (!Number.isFinite(diMin)) diMin = 0;
    if (!Number.isFinite(diMax) || diMax <= 0) diMax = Math.max(2, (result.aoa_threshold || 1) * 1.5);

    this.stats = {
      predMin,
      predMax,
      uncMin,
      uncMax,
      diMin: Math.min(0, diMin),
      diMax: Math.max(diMax, (result.aoa_threshold || 1) * 1.25),
      aoaThreshold: result.aoa_threshold || 1.0,
      kdeMin: 0,
      kdeMax: 1,
    };
    this._recomputeKdeStats();

    this.legendEl.hidden = false;
    this.scaleBarEl.hidden = false;
    this.resetView();
    this._updateLegend();
  }

  _getKdeArray(layerName = this.activeKdeLayer) {
    if (!layerName || !this.gridKdeLayers) return null;
    if (Array.isArray(this.gridKdeLayers[layerName])) {
      return this.gridKdeLayers[layerName];
    }
    const prefixed = `kde_${layerName}_km2`;
    if (Array.isArray(this.gridKdeLayers[prefixed])) {
      return this.gridKdeLayers[prefixed];
    }
    return null;
  }

  _getCellKdeValue(cell, layerName = this.activeKdeLayer) {
    const arr = this._getKdeArray(layerName);
    if (!arr || cell._idx === undefined || cell._idx >= arr.length) return null;
    const val = arr[cell._idx];
    return Number.isFinite(val) ? val : null;
  }

  _recomputeKdeStats() {
    const arr = this._getKdeArray(this.activeKdeLayer);
    if (!arr || !arr.length) {
      this.stats.kdeMin = 0;
      this.stats.kdeMax = 1;
      return;
    }
    let minV = Infinity;
    let maxV = -Infinity;
    for (const v of arr) {
      if (Number.isFinite(v)) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
    if (!Number.isFinite(minV)) minV = 0;
    if (!Number.isFinite(maxV) || maxV <= minV) maxV = minV + 1;
    this.stats.kdeMin = minV;
    this.stats.kdeMax = maxV;
  }

  setKdeLayer(layerName) {
    this.activeKdeLayer = layerName || null;
    this._recomputeKdeStats();
    if (this.layer === "kde") {
      this._updateLegend();
      this.render();
    }
  }

  setLayer(layerName) {
    this.layer = layerName;
    this._updateLegend();
    this.render();
  }

  setOverlay(name, enabled) {
    this.overlays[name] = Boolean(enabled);
    this.render();
  }

  highlightRecommendation(rank, centerOnPin = false) {
    this.highlightedRecRank = rank;
    if (centerOnPin && rank !== null) {
      const target = this.projectedRecs.find((r) => r.rank === rank);
      if (target) {
        this.viewCenterX = target.wx;
        this.viewCenterY = target.wy;
      }
    }
    this.render();
  }

  resetView() {
    if (!this.result) return;
    const spanX = Math.max(100, this.dataBounds.maxX - this.dataBounds.minX);
    const spanY = Math.max(100, this.dataBounds.maxY - this.dataBounds.minY);
    const padX = 48;
    const padY = 48;
    const usableW = Math.max(120, this.width - padX * 2);
    const usableH = Math.max(120, this.height - padY * 2);
    this.scale = Math.min(usableW / spanX, usableH / spanY);
    this.minScale = this.scale * 0.25;
    this.maxScale = this.scale * 24;
    this.viewCenterX = (this.dataBounds.minX + this.dataBounds.maxX) * 0.5;
    this.viewCenterY = (this.dataBounds.minY + this.dataBounds.maxY) * 0.5;
    this.render();
  }

  zoomBy(factor) {
    this.zoomAt(this.width * 0.5, this.height * 0.5, factor);
  }

  zoomAt(px, py, factor) {
    if (!this.result) return;
    const before = this.screenToWorld(px, py);
    const nextScale = Math.max(this.minScale, Math.min(this.maxScale, this.scale * factor));
    this.scale = nextScale;
    this.viewCenterX = before.wx - (px - this.width * 0.5) / this.scale;
    this.viewCenterY = before.wy + (py - this.height * 0.5) / this.scale;
    this.render();
  }

  _updateScaleBar() {
    if (!this.result) return;
    const targetPx = 110;
    const rawMeters = targetPx / this.scale;
    const niceSteps = [
      25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000,
    ];
    let best = niceSteps[0];
    for (const s of niceSteps) {
      if (s <= rawMeters * 1.35) best = s;
    }
    const barPx = Math.max(36, Math.min(180, Math.round(best * this.scale)));
    this.scaleLineEl.style.width = `${barPx}px`;
    this.scaleLabelEl.textContent = best >= 1000 ? `${best / 1000} km` : `${best} m`;
  }

  _updateLegend() {
    if (!this.result) return;
    const lctx = this.legendCanvas.getContext("2d");
    const w = this.legendCanvas.width;
    const h = this.legendCanvas.height;
    const img = lctx.createImageData(w, h);
    const variable = (this.result.spec && this.result.spec.target_variable) || "Value";
    const confPct = Math.round(((this.result.spec && this.result.spec.confidence_level) || 0.9) * 100);

    if (this.layer === "prediction") {
      this.legendTitleEl.textContent = `Predicted ${variable}`;
      this.legendAoaMarkerEl.hidden = true;
      for (let x = 0; x < w; x++) {
        const [r, g, b] = sampleLut(VIRIDIS_LUT, x / (w - 1));
        for (let y = 0; y < h; y++) {
          const idx = (y * w + x) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      const mid = (this.stats.predMin + this.stats.predMax) * 0.5;
      this.legendMinEl.textContent = formatNum(this.stats.predMin, 2);
      this.legendMidEl.textContent = formatNum(mid, 2);
      this.legendMaxEl.textContent = formatNum(this.stats.predMax, 2);
    } else if (this.layer === "uncertainty") {
      this.legendTitleEl.textContent = `${confPct}% CI Width (Uncertainty)`;
      this.legendAoaMarkerEl.hidden = true;
      for (let x = 0; x < w; x++) {
        const [r, g, b] = sampleLut(PLASMA_LUT, x / (w - 1));
        for (let y = 0; y < h; y++) {
          const idx = (y * w + x) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      const mid = (this.stats.uncMin + this.stats.uncMax) * 0.5;
      this.legendMinEl.textContent = formatNum(this.stats.uncMin, 2);
      this.legendMidEl.textContent = formatNum(mid, 2);
      this.legendMaxEl.textContent = formatNum(this.stats.uncMax, 2);
    } else if (this.layer === "kde") {
      const catTitle = formatKdeCategory(this.activeKdeLayer);
      const bwNote =
        this.result.selected_bandwidth_m != null
          ? ` (h*=${Math.round(this.result.selected_bandwidth_m)}m)`
          : "";
      this.legendTitleEl.textContent = `${catTitle} — pts/km²${bwNote}`;
      this.legendAoaMarkerEl.hidden = true;
      for (let x = 0; x < w; x++) {
        const [r, g, b] = sampleLut(KDE_LUT, x / (w - 1));
        for (let y = 0; y < h; y++) {
          const idx = (y * w + x) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      const mid = (this.stats.kdeMin + this.stats.kdeMax) * 0.5;
      this.legendMinEl.textContent = `${formatNum(this.stats.kdeMin, 1)}`;
      this.legendMidEl.textContent = `${formatNum(mid, 1)} pts/km²`;
      this.legendMaxEl.textContent = `${formatNum(this.stats.kdeMax, 1)}`;
    } else {
      this.legendTitleEl.textContent = `Dissimilarity Index (AoA Thr: ${formatNum(this.stats.aoaThreshold, 2)})`;
      const minDi = this.stats.diMin;
      const maxDi = this.stats.diMax;
      for (let x = 0; x < w; x++) {
        const di = minDi + (x / (w - 1)) * (maxDi - minDi);
        const [r, g, b] = sampleAoaColor(di, this.stats.aoaThreshold, maxDi);
        for (let y = 0; y < h; y++) {
          const idx = (y * w + x) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      const thrFrac = Math.max(
        0,
        Math.min(1, (this.stats.aoaThreshold - minDi) / Math.max(1e-6, maxDi - minDi))
      );
      this.legendAoaMarkerEl.style.left = `${(thrFrac * 100).toFixed(1)}%`;
      this.legendAoaMarkerEl.hidden = false;
      this.legendMinEl.textContent = `${formatNum(minDi, 2)} (Safe)`;
      this.legendMidEl.textContent = `Thr ${formatNum(this.stats.aoaThreshold, 2)}`;
      this.legendMaxEl.textContent = `${formatNum(maxDi, 2)} (Extrap.)`;
    }

    lctx.putImageData(img, 0, 0);
  }

  _drawBackgroundGrid(ctx) {
    ctx.fillStyle = "#eef2f6";
    ctx.fillRect(0, 0, this.width, this.height);

    // Subtle cartographic graticule lines
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
    ctx.lineWidth = 1;
    const stepPx = 64;
    ctx.beginPath();
    for (let x = stepPx; x < this.width; x += stepPx) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, this.height);
    }
    for (let y = stepPx; y < this.height; y += stepPx) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(this.width, y + 0.5);
    }
    ctx.stroke();
    ctx.restore();
  }

  _drawCityPolygons(ctx, mode) {
    if (!this.projectedPolygons.length) return;
    ctx.save();
    for (const poly of this.projectedPolygons) {
      ctx.beginPath();
      for (const ring of poly) {
        for (let i = 0; i < ring.length; i++) {
          const { sx, sy } = this.worldToScreen(ring[i].x, ring[i].y);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.closePath();
      }
      if (mode === "fill") {
        ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
        ctx.fill("evenodd");
      } else {
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _cellColor(cell) {
    if (this.layer === "prediction") {
      const span = Math.max(1e-9, this.stats.predMax - this.stats.predMin);
      const t = (cell.prediction - this.stats.predMin) / span;
      return rgbStr(sampleLut(VIRIDIS_LUT, t), 0.9);
    }
    if (this.layer === "uncertainty") {
      const span = Math.max(1e-9, this.stats.uncMax - this.stats.uncMin);
      const t = (cell.interval_width - this.stats.uncMin) / span;
      return rgbStr(sampleLut(PLASMA_LUT, t), 0.9);
    }
    if (this.layer === "kde") {
      const kdeVal = this._getCellKdeValue(cell);
      if (kdeVal === null) {
        return "rgba(203, 213, 225, 0.55)";
      }
      const span = Math.max(1e-9, this.stats.kdeMax - this.stats.kdeMin);
      const t = (kdeVal - this.stats.kdeMin) / span;
      return rgbStr(sampleLut(KDE_LUT, t), 0.92);
    }
    return rgbStr(
      sampleAoaColor(cell.di_score, this.stats.aoaThreshold, this.stats.diMax),
      0.9
    );
  }

  render() {
    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    this._drawBackgroundGrid(ctx);

    if (!this.result) {
      ctx.restore();
      return;
    }

    // 1. Subtle city footprint backdrop
    if (this.overlays.boundary) {
      this._drawCityPolygons(ctx, "fill");
    }

    // 2. Interpolated grid cells + optional AoA hatching mask
    const cellW = Math.max(2, this.cellSizeX * this.scale + 0.85);
    const cellH = Math.max(2, this.cellSizeY * this.scale + 0.85);
    const halfW = cellW * 0.5;
    const halfH = cellH * 0.5;

    for (const cell of this.projectedCells) {
      const { sx, sy } = this.worldToScreen(cell.wx, cell.wy);
      if (sx + halfW < 0 || sx - halfW > this.width || sy + halfH < 0 || sy - halfH > this.height) {
        continue;
      }
      ctx.fillStyle = this._cellColor(cell);
      ctx.fillRect(sx - halfW, sy - halfH, cellW, cellH);

      if (this.overlays.aoaMask && !cell.within_aoa) {
        ctx.fillStyle = this.hatchPattern;
        ctx.fillRect(sx - halfW, sy - halfH, cellW, cellH);
      }
    }

    // Highlight hovered grid cell
    if (this.hoveredItem && this.hoveredItem.type === "grid") {
      const c = this.hoveredItem.data;
      const { sx, sy } = this.worldToScreen(c.wx, c.wy);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.strokeRect(sx - halfW, sy - halfH, cellW, cellH);
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1;
      ctx.strokeRect(sx - halfW - 1, sy - halfH - 1, cellW + 2, cellH + 2);
    }

    // 3. Crisp city boundary outline
    if (this.overlays.boundary) {
      this._drawCityPolygons(ctx, "stroke");
    }

    // 4. Observed sensor pins
    if (this.overlays.sensors) {
      const predSpan = Math.max(1e-9, this.stats.predMax - this.stats.predMin);
      for (const s of this.projectedSensors) {
        const { sx, sy } = this.worldToScreen(s.wx, s.wy);
        if (sx < -20 || sx > this.width + 20 || sy < -20 || sy > this.height + 20) continue;

        const isHover =
          this.hoveredItem &&
          this.hoveredItem.type === "sensor" &&
          this.hoveredItem.data.sensor_name === s.sensor_name;
        const radius = isHover ? 7.5 : 5.5;

        ctx.save();
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        if (this.layer === "prediction") {
          const t = (s.observed - this.stats.predMin) / predSpan;
          ctx.fillStyle = rgbStr(sampleLut(VIRIDIS_LUT, t), 1);
        } else {
          ctx.fillStyle = "#ffffff";
        }
        ctx.shadowColor = "rgba(15, 23, 42, 0.35)";
        ctx.shadowBlur = 4;
        ctx.fill();
        ctx.shadowBlur = 0;

        ctx.lineWidth = isHover ? 2.6 : 1.8;
        ctx.strokeStyle = "#0f172a";
        ctx.stroke();

        // Inner white contrast ring
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 1.4, 0, Math.PI * 2);
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
        ctx.stroke();
        ctx.restore();
      }
    }

    // 5. Recommended new sensor pins (numbered amber markers)
    if (this.overlays.recommended) {
      for (const r of this.projectedRecs) {
        const { sx, sy } = this.worldToScreen(r.wx, r.wy);
        if (sx < -25 || sx > this.width + 25 || sy < -25 || sy > this.height + 25) continue;

        const isHover =
          (this.hoveredItem &&
            this.hoveredItem.type === "rec" &&
            this.hoveredItem.data.rank === r.rank) ||
          this.highlightedRecRank === r.rank;
        const radius = isHover ? 12.5 : 10;

        ctx.save();
        if (isHover) {
          ctx.beginPath();
          ctx.arc(sx, sy, radius + 5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(245, 158, 11, 0.28)";
          ctx.fill();
        }

        // Pin body
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#f59e0b";
        ctx.shadowColor = "rgba(15, 23, 42, 0.4)";
        ctx.shadowBlur = 6;
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();

        // Outer amber-brown hairline
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 1, 0, Math.PI * 2);
        ctx.lineWidth = 1;
        ctx.strokeStyle = "#92400e";
        ctx.stroke();

        // Rank number
        ctx.fillStyle = "#0f172a";
        ctx.font = `700 ${isHover ? 12 : 10.5}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(r.rank), sx, sy + 0.5);
        ctx.restore();
      }
    }

    this._updateScaleBar();
    ctx.restore();
  }

  _handleHover(px, py) {
    let hit = null;

    // 1. Recommended sensor markers (highest hit priority)
    if (this.overlays.recommended) {
      let bestDist = 14;
      for (const r of this.projectedRecs) {
        const { sx, sy } = this.worldToScreen(r.wx, r.wy);
        const d = Math.hypot(px - sx, py - sy);
        if (d <= bestDist) {
          bestDist = d;
          hit = { type: "rec", data: r };
        }
      }
    }

    // 2. Observed sensor pins
    if (!hit && this.overlays.sensors) {
      let bestDist = 11;
      for (const s of this.projectedSensors) {
        const { sx, sy } = this.worldToScreen(s.wx, s.wy);
        const d = Math.hypot(px - sx, py - sy);
        if (d <= bestDist) {
          bestDist = d;
          hit = { type: "sensor", data: s };
        }
      }
    }

    // 3. Interpolated grid cell
    if (!hit && this.projectedCells.length) {
      const { wx, wy } = this.screenToWorld(px, py);
      const maxDx = this.cellSizeX * 0.6;
      const maxDy = this.cellSizeY * 0.6;
      let bestDistSq = Infinity;
      for (const c of this.projectedCells) {
        const dx = Math.abs(wx - c.wx);
        const dy = Math.abs(wy - c.wy);
        if (dx <= maxDx && dy <= maxDy) {
          const distSq = dx * dx + dy * dy;
          if (distSq < bestDistSq) {
            bestDistSq = distSq;
            hit = { type: "grid", data: c };
          }
        }
      }
    }

    const prevKey = this.hoveredItem
      ? `${this.hoveredItem.type}:${this.hoveredItem.data.cell_id ?? this.hoveredItem.data.sensor_name ?? this.hoveredItem.data.rank}`
      : null;
    const nextKey = hit
      ? `${hit.type}:${hit.data.cell_id ?? hit.data.sensor_name ?? hit.data.rank}`
      : null;

    this.hoveredItem = hit;
    if (hit) {
      this._renderTooltip(hit, px, py);
    } else {
      this.tooltipEl.hidden = true;
    }

    if (prevKey !== nextKey) {
      this.render();
    }
  }

  _renderTooltip(hit, px, py) {
    const variable = (this.result.spec && this.result.spec.target_variable) || "Value";
    const confPct = Math.round(((this.result.spec && this.result.spec.confidence_level) || 0.9) * 100);
    let html = "";

    if (hit.type === "sensor") {
      const s = hit.data;
      html = `
        <div class="tt-header">
          <span class="tt-title">${escapeHtml(s.sensor_name)}</span>
          <span class="tt-badge tt-badge-ok">Sensor</span>
        </div>
        <div class="tt-grid">
          <span class="tt-k">Coordinates</span>
          <span class="tt-v">${formatNum(s.lat, 4)}, ${formatNum(s.lon, 4)}</span>
          <span class="tt-k">Observed (${escapeHtml(variable)})</span>
          <span class="tt-v">${formatNum(s.observed, 3)}</span>
          <span class="tt-k">Spatial CV OOF Pred</span>
          <span class="tt-v">${formatNum(s.oof_prediction, 3)}</span>
          <span class="tt-k">Residual (Obs &minus; Pred)</span>
          <span class="tt-v">${formatNum(s.residual, 3)}</span>
        </div>
      `;
    } else if (hit.type === "rec") {
      const r = hit.data;
      const aoaBadge = r.outside_aoa
        ? `<span class="tt-badge tt-badge-warn">Outside AoA</span>`
        : `<span class="tt-badge tt-badge-rec">Priority #${r.rank}</span>`;
      html = `
        <div class="tt-header">
          <span class="tt-title">Suggested Sensor #${r.rank}</span>
          ${aoaBadge}
        </div>
        <div class="tt-grid">
          <span class="tt-k">Coordinates</span>
          <span class="tt-v">${formatNum(r.lat, 4)}, ${formatNum(r.lon, 4)}</span>
          <span class="tt-k">${confPct}% CI Width</span>
          <span class="tt-v">${formatNum(r.uncertainty_width, 3)}</span>
          <span class="tt-k">Nearest Sensor</span>
          <span class="tt-v">${formatMeters(r.nearest_sensor_m)}</span>
          <span class="tt-k">Priority Score</span>
          <span class="tt-v">${formatNum(r.score, 3)}</span>
        </div>
      `;
    } else {
      const c = hit.data;
      const aoaBadge = c.within_aoa
        ? `<span class="tt-badge tt-badge-ok">Within AoA</span>`
        : `<span class="tt-badge tt-badge-warn">Outside AoA</span>`;
      const kdeVal = this.activeKdeLayer ? this._getCellKdeValue(c) : null;
      const kdeRow =
        kdeVal !== null
          ? `<span class="tt-k">KDE (${escapeHtml(formatKdeCategory(this.activeKdeLayer))})</span>
             <span class="tt-v">${formatNum(kdeVal, 2)} pts/km&sup2;</span>`
          : "";
      html = `
        <div class="tt-header">
          <span class="tt-title">Grid Cell #${c.cell_id}</span>
          ${aoaBadge}
        </div>
        <div class="tt-grid">
          <span class="tt-k">Coordinates</span>
          <span class="tt-v">${formatNum(c.lat, 4)}, ${formatNum(c.lon, 4)}</span>
          ${this.layer === "kde" ? kdeRow : ""}
          <span class="tt-k">Predicted ${escapeHtml(variable)}</span>
          <span class="tt-v">${formatNum(c.prediction, 3)}</span>
          <span class="tt-k">${confPct}% Conformal CI</span>
          <span class="tt-v">[${formatNum(c.lower, 2)}, ${formatNum(c.upper, 2)}]</span>
          <span class="tt-k">Interval Width</span>
          <span class="tt-v">${formatNum(c.interval_width, 3)}</span>
          <span class="tt-k">Dissimilarity (DI)</span>
          <span class="tt-v">${formatNum(c.di_score, 3)} (thr ${formatNum(this.stats.aoaThreshold, 2)})</span>
          <span class="tt-k">Nearest Sensor</span>
          <span class="tt-v">${formatMeters(c.nearest_sensor_m)}</span>
          ${this.layer !== "kde" ? kdeRow : ""}
        </div>
      `;
    }

    this.tooltipEl.innerHTML = html;
    this.tooltipEl.hidden = false;

    // Position tooltip cleanly inside viewport bounds
    const offset = 14;
    const tw = this.tooltipEl.offsetWidth || 230;
    const th = this.tooltipEl.offsetHeight || 130;
    let left = px + offset;
    let top = py + offset;
    if (left + tw > this.width - 10) left = px - tw - offset;
    if (top + th > this.height - 10) top = py - th - offset;
    left = Math.max(8, left);
    top = Math.max(8, top);
    this.tooltipEl.style.left = `${left}px`;
    this.tooltipEl.style.top = `${top}px`;
  }
}
