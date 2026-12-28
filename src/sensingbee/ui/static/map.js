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

function estimateGridSpacing2D(cells, fallback) {
  if (!cells || cells.length < 2) return fallback;
  const sampleCount = Math.min(cells.length, 48);
  const stride = Math.max(1, Math.floor(cells.length / sampleCount));
  const nnDists = [];
  for (let i = 0; i < cells.length; i += stride) {
    const a = cells[i];
    let bestSq = Infinity;
    for (let j = 0; j < cells.length; j++) {
      if (i === j) continue;
      const b = cells[j];
      const dSq = (a.wx - b.wx) * (a.wx - b.wx) + (a.wy - b.wy) * (a.wy - b.wy);
      if (dSq > 1.0 && dSq < bestSq) bestSq = dSq;
    }
    if (Number.isFinite(bestSq)) nnDists.push(Math.sqrt(bestSq));
  }
  if (!nnDists.length) return fallback;
  nnDists.sort((a, b) => a - b);
  const med = nnDists[Math.floor(nnDists.length * 0.5)];
  return med >= 25 && med <= fallback * 2.5 ? med : fallback;
}

function computeNiceLevels(vmin, vmax, targetCount = 9) {
  const span = vmax - vmin;
  if (!Number.isFinite(span) || span <= 1e-9) return [];
  const rawStep = span / targetCount;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let niceNorm = 1;
  if (norm >= 7.5) niceNorm = 10;
  else if (norm >= 3.5) niceNorm = 5;
  else if (norm >= 1.5) niceNorm = 2;
  const step = niceNorm * mag;
  const start = Math.ceil((vmin + step * 0.15) / step) * step;
  const levels = [];
  for (let lv = start; lv < vmax - step * 0.15; lv += step) {
    levels.push(Number(lv.toPrecision(6)));
    if (levels.length > 24) break;
  }
  return levels;
}

function formatContourLabel(val) {
  const abs = Math.abs(val);
  if (abs >= 100 || Math.abs(val - Math.round(val)) < 1e-6) return String(Math.round(val));
  if (abs >= 10) return val.toFixed(1).replace(/\.0$/, "");
  return val.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

// Standard Marching Squares segment table: edges 0=bottom, 1=right, 2=top, 3=left
const MS_TABLE = {
  1: [[3, 0]],
  2: [[0, 1]],
  3: [[3, 1]],
  4: [[1, 2]],
  6: [[0, 2]],
  7: [[3, 2]],
  8: [[2, 3]],
  9: [[2, 0]],
  11: [[2, 1]],
  12: [[1, 3]],
  13: [[1, 0]],
  14: [[0, 3]],
};

function extractMarchingSquares(field, rx, ry, xMin, yMin, dx, dy, level) {
  const segs = [];
  const interp = (a, b) => {
    const denom = b - a;
    if (Math.abs(denom) < 1e-12) return 0.5;
    return Math.max(0, Math.min(1, (level - a) / denom));
  };

  for (let j = 0; j < ry - 1; j++) {
    const row0 = j * rx;
    const row1 = (j + 1) * rx;
    const y0 = yMin + j * dy;
    const y1 = y0 + dy;
    for (let i = 0; i < rx - 1; i++) {
      const v00 = field[row0 + i];
      const v10 = field[row0 + i + 1];
      const v11 = field[row1 + i + 1];
      const v01 = field[row1 + i];
      if (!Number.isFinite(v00) || !Number.isFinite(v10) || !Number.isFinite(v11) || !Number.isFinite(v01)) {
        continue;
      }
      const code =
        (v00 >= level ? 1 : 0) |
        (v10 >= level ? 2 : 0) |
        (v11 >= level ? 4 : 0) |
        (v01 >= level ? 8 : 0);
      if (code === 0 || code === 15) continue;

      const x0 = xMin + i * dx;
      const x1 = x0 + dx;
      const edgePt = (edge) => {
        if (edge === 0) return [x0 + interp(v00, v10) * dx, y0];
        if (edge === 1) return [x1, y0 + interp(v10, v11) * dy];
        if (edge === 2) return [x0 + interp(v01, v11) * dx, y1];
        return [x0, y0 + interp(v00, v01) * dy];
      };

      let pairs;
      if (code === 5) {
        const avg = 0.25 * (v00 + v10 + v11 + v01);
        pairs = avg >= level ? [[3, 2], [0, 1]] : [[3, 0], [1, 2]];
      } else if (code === 10) {
        const avg = 0.25 * (v00 + v10 + v11 + v01);
        pairs = avg >= level ? [[3, 0], [1, 2]] : [[3, 2], [0, 1]];
      } else {
        pairs = MS_TABLE[code];
      }
      if (!pairs) continue;

      for (const [eA, eB] of pairs) {
        const pA = edgePt(eA);
        const pB = edgePt(eB);
        segs.push([pA[0], pA[1], pB[0], pB[1]]);
      }
    }
  }
  return segs;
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
    this.zoomHintEl =
      options.zoomHintEl ||
      (this.viewport ? this.viewport.querySelector("#map-zoom-hint") : null);
    this._zoomHintTimer = null;
    this._zoomHintHideTimer = null;

    this.ctx = this.canvas.getContext("2d");
    this.result = null;

    this.layer = "prediction"; // 'prediction' | 'uncertainty' | 'aoa' | 'kde'
    this.renderStyle = "contour"; // 'contour' (filled contourf) | 'grid' (discrete cells)
    this.kdeLayerNames = [];
    this.gridKdeLayers = {};
    this.activeKdeLayer = null;
    this.overlays = {
      contours: true,
      sensors: true,
      aoaMask: true,
      recommended: true,
      boundary: true,
    };
    this._contourCacheKey = null;
    this._contourCache = null;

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
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
          this._hideZoomHint();
          const rect = this.canvas.getBoundingClientRect();
          const px = e.clientX - rect.left;
          const py = e.clientY - rect.top;
          const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
          this.zoomAt(px, py, factor);
        } else {
          this._showZoomHint();
        }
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

  _showZoomHint() {
    if (!this.zoomHintEl) return;
    const isMac =
      typeof navigator !== "undefined" &&
      /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
    this.zoomHintEl.textContent = isMac
      ? "Hold ⌘ + scroll to zoom"
      : "Hold Ctrl + scroll to zoom";

    if (this._zoomHintHideTimer) {
      window.clearTimeout(this._zoomHintHideTimer);
      this._zoomHintHideTimer = null;
    }
    this.zoomHintEl.hidden = false;
    // Trigger opacity transition cleanly
    window.requestAnimationFrame(() => {
      if (this.zoomHintEl) this.zoomHintEl.classList.add("is-visible");
    });

    if (this._zoomHintTimer) window.clearTimeout(this._zoomHintTimer);
    this._zoomHintTimer = window.setTimeout(() => {
      this._hideZoomHint();
    }, 1500);
  }

  _hideZoomHint() {
    if (!this.zoomHintEl) return;
    if (this._zoomHintTimer) {
      window.clearTimeout(this._zoomHintTimer);
      this._zoomHintTimer = null;
    }
    this.zoomHintEl.classList.remove("is-visible");
    if (this._zoomHintHideTimer) window.clearTimeout(this._zoomHintHideTimer);
    this._zoomHintHideTimer = window.setTimeout(() => {
      if (this.zoomHintEl && !this.zoomHintEl.classList.contains("is-visible")) {
        this.zoomHintEl.hidden = true;
      }
    }, 200);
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
    this._contourCacheKey = null;
    this._contourCache = null;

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

    // Estimate rotation-invariant metric cell spacing (UTM grids are tilted slightly vs WGS84)
    const resFallback = (result.spec && result.spec.grid_resolution_m) || 500;
    const estStep = estimateGridSpacing2D(this.projectedCells, resFallback);
    this.cellSizeX = estStep;
    this.cellSizeY = estStep;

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
    this._contourCacheKey = null;
    this._recomputeKdeStats();
    if (this.layer === "kde") {
      this._updateLegend();
      this.render();
    }
  }

  setLayer(layerName) {
    this.layer = layerName;
    this._contourCacheKey = null;
    this._updateLegend();
    this.render();
  }

  setRenderStyle(styleName) {
    this.renderStyle = styleName === "grid" ? "grid" : "contour";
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
    const padX = 56;
    const padY = 64;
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
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(0, 0, this.width, this.height);

    // Subtle cartographic graticule lines
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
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

  _clipToCityPolygons(ctx) {
    if (!this.projectedPolygons.length) return false;
    ctx.beginPath();
    for (const poly of this.projectedPolygons) {
      for (const ring of poly) {
        for (let i = 0; i < ring.length; i++) {
          const { sx, sy } = this.worldToScreen(ring[i].x, ring[i].y);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.closePath();
      }
    }
    ctx.clip("evenodd");
    return true;
  }

  _cellScalar(cell) {
    if (this.layer === "prediction") return cell.prediction;
    if (this.layer === "uncertainty") return cell.interval_width;
    if (this.layer === "kde") return this._getCellKdeValue(cell);
    return cell.di_score;
  }

  _layerValueRange() {
    if (this.layer === "prediction") return [this.stats.predMin, this.stats.predMax];
    if (this.layer === "uncertainty") return [this.stats.uncMin, this.stats.uncMax];
    if (this.layer === "kde") return [this.stats.kdeMin, this.stats.kdeMax];
    return [this.stats.diMin, this.stats.diMax];
  }

  _layerRgbForValue(val, vmin, vmax) {
    const span = Math.max(1e-9, vmax - vmin);
    const t = Math.max(0, Math.min(1, (val - vmin) / span));
    if (this.layer === "prediction") return sampleLut(VIRIDIS_LUT, t);
    if (this.layer === "uncertainty") return sampleLut(PLASMA_LUT, t);
    if (this.layer === "kde") return sampleLut(KDE_LUT, t);
    return sampleAoaColor(val, this.stats.aoaThreshold, this.stats.diMax);
  }

  _ensureContourCache() {
    const key = `${this.result?.experiment_id || "none"}|${this.layer}|${this.activeKdeLayer || ""}`;
    if (this._contourCacheKey === key && this._contourCache) {
      return this._contourCache;
    }
    if (!this.projectedCells || this.projectedCells.length < 4) {
      this._contourCacheKey = key;
      this._contourCache = null;
      return null;
    }

    // Collect valid scalar samples from projected grid cells
    const samples = [];
    for (const c of this.projectedCells) {
      const val = this._cellScalar(c);
      if (val !== null && val !== undefined && Number.isFinite(val)) {
        samples.push({ x: c.wx, y: c.wy, v: val });
      }
    }
    if (samples.length < 4) {
      this._contourCacheKey = key;
      this._contourCache = null;
      return null;
    }

    // Cover the full padded city bounding box so ctx.clip(cityPolygon) has zero edge gaps
    const minWx = this.dataBounds.minX;
    const maxWx = this.dataBounds.maxX;
    const minWy = this.dataBounds.minY;
    const maxWy = this.dataBounds.maxY;
    const spanX = Math.max(100, maxWx - minWx);
    const spanY = Math.max(100, maxWy - minWy);

    // Rotation-invariant smooth Gaussian/IDW rasterization via spatial hash buckets
    const targetMaxDim = 148;
    const aspect = spanX / spanY;
    const rx = aspect >= 1 ? targetMaxDim : Math.max(48, Math.round(targetMaxDim * aspect));
    const ry = aspect >= 1 ? Math.max(48, Math.round(targetMaxDim / aspect)) : targetMaxDim;
    const dxFine = spanX / (rx - 1);
    const dyFine = spanY / (ry - 1);

    const step = Math.max(50, Math.min(this.cellSizeX, this.cellSizeY));
    const bucketSize = step * 1.5;
    const bCols = Math.max(1, Math.ceil(spanX / bucketSize) + 2);
    const bRows = Math.max(1, Math.ceil(spanY / bucketSize) + 2);
    const buckets = new Array(bCols * bRows);
    for (let k = 0; k < samples.length; k++) {
      const s = samples[k];
      const bx = Math.max(0, Math.min(bCols - 1, Math.floor((s.x - minWx) / bucketSize)));
      const by = Math.max(0, Math.min(bRows - 1, Math.floor((s.y - minWy) / bucketSize)));
      const bIdx = by * bCols + bx;
      if (!buckets[bIdx]) buckets[bIdx] = [];
      buckets[bIdx].push(s);
    }

    const searchRadius = step * 2.4;
    const searchRadiusSq = searchRadius * searchRadius;
    const invTwoSigmaSq = 1.0 / (2.0 * (step * 0.85) * (step * 0.85));
    const field = new Float64Array(rx * ry).fill(NaN);

    for (let j = 0; j < ry; j++) {
      const wy = minWy + j * dyFine;
      const by = Math.max(0, Math.min(bRows - 1, Math.floor((wy - minWy) / bucketSize)));
      const by0 = Math.max(0, by - 2);
      const by1 = Math.min(bRows - 1, by + 2);

      for (let i = 0; i < rx; i++) {
        const wx = minWx + i * dxFine;
        const bx = Math.max(0, Math.min(bCols - 1, Math.floor((wx - minWx) / bucketSize)));
        const bx0 = Math.max(0, bx - 2);
        const bx1 = Math.min(bCols - 1, bx + 2);

        let wSum = 0;
        let vSum = 0;
        let closestDistSq = Infinity;
        let closestVal = NaN;

        for (let cy = by0; cy <= by1; cy++) {
          const rowOff = cy * bCols;
          for (let cx = bx0; cx <= bx1; cx++) {
            const cellList = buckets[rowOff + cx];
            if (!cellList) continue;
            for (let m = 0; m < cellList.length; m++) {
              const s = cellList[m];
              const dx = wx - s.x;
              const dy = wy - s.y;
              const dSq = dx * dx + dy * dy;
              if (dSq < closestDistSq) {
                closestDistSq = dSq;
                closestVal = s.v;
              }
              if (dSq <= searchRadiusSq) {
                const w = Math.exp(-dSq * invTwoSigmaSq);
                wSum += w;
                vSum += w * s.v;
              }
            }
          }
        }

        if (wSum > 1e-12) {
          field[j * rx + i] = vSum / wSum;
        } else if (Number.isFinite(closestVal)) {
          field[j * rx + i] = closestVal;
        }
      }
    }

    // Render stepped filled contour bands (classic matplotlib contourf look) to offscreen canvas
    const [vmin, vmax] = this._layerValueRange();
    const span = Math.max(1e-9, vmax - vmin);
    const nBands = 12;
    const off = document.createElement("canvas");
    off.width = rx;
    off.height = ry;
    const octx = off.getContext("2d");
    const img = octx.createImageData(rx, ry);

    for (let j = 0; j < ry; j++) {
      const canvasY = ry - 1 - j;
      for (let i = 0; i < rx; i++) {
        const val = field[j * rx + i];
        if (!Number.isFinite(val)) continue;
        const norm = Math.max(0, Math.min(1, (val - vmin) / span));
        const steppedVal =
          vmin + (Math.min(nBands - 1, Math.floor(norm * nBands)) / (nBands - 1)) * span;
        const [r, g, b] = this._layerRgbForValue(steppedVal, vmin, vmax);
        const pIdx = (canvasY * rx + i) * 4;
        img.data[pIdx] = r;
        img.data[pIdx + 1] = g;
        img.data[pIdx + 2] = b;
        img.data[pIdx + 3] = 235;
      }
    }
    octx.putImageData(img, 0, 0);

    // Extract Marching Squares isolines + well-spaced label anchors
    const niceLevels = computeNiceLevels(vmin, vmax, 8);
    const isolines = niceLevels.map((lv) => {
      const segs = extractMarchingSquares(field, rx, ry, minWx, minWy, dxFine, dyFine, lv);
      return { level: lv, label: formatContourLabel(lv), segs, isThreshold: false };
    });

    if (this.layer === "aoa" && Number.isFinite(this.stats.aoaThreshold)) {
      const thrSegs = extractMarchingSquares(
        field,
        rx,
        ry,
        minWx,
        minWy,
        dxFine,
        dyFine,
        this.stats.aoaThreshold
      );
      if (thrSegs.length) {
        isolines.push({
          level: this.stats.aoaThreshold,
          label: `AoA ${formatContourLabel(this.stats.aoaThreshold)}`,
          segs: thrSegs,
          isThreshold: true,
        });
      }
    }

    const cache = {
      canvas: off,
      minWx,
      maxWx,
      minWy,
      maxWy,
      isolines,
    };
    this._contourCacheKey = key;
    this._contourCache = cache;
    return cache;
  }

  _drawContourIsolines(ctx, cache) {
    if (!cache || !cache.isolines.length) return;
    ctx.save();
    this._clipToCityPolygons(ctx);

    const placedLabels = [];
    const minLabelDistPx = 76;

    for (const iso of cache.isolines) {
      if (!iso.segs.length) continue;

      ctx.beginPath();
      for (const [x1, y1, x2, y2] of iso.segs) {
        const p1 = this.worldToScreen(x1, y1);
        const p2 = this.worldToScreen(x2, y2);
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
      }

      if (iso.isThreshold) {
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = "#b91c1c";
        ctx.lineWidth = 2.0;
      } else {
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.42)";
        ctx.lineWidth = 1.05;
      }
      ctx.stroke();

      // Place up to 2 clean haloed inline labels per contour level
      ctx.setLineDash([]);
      ctx.font = iso.isThreshold
        ? "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      let placedForLevel = 0;
      const stride = Math.max(1, Math.floor(iso.segs.length / 7));
      for (let k = Math.floor(stride * 0.5); k < iso.segs.length && placedForLevel < 2; k += stride) {
        const [x1, y1, x2, y2] = iso.segs[k];
        const mid = this.worldToScreen((x1 + x2) * 0.5, (y1 + y2) * 0.5);
        if (mid.sx < 26 || mid.sx > this.width - 26 || mid.sy < 22 || mid.sy > this.height - 22) {
          continue;
        }
        const tooClose = placedLabels.some(
          (pt) => Math.hypot(pt.sx - mid.sx, pt.sy - mid.sy) < minLabelDistPx
        );
        if (tooClose) continue;

        ctx.lineWidth = 3.2;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.90)";
        ctx.strokeText(iso.label, mid.sx, mid.sy);
        ctx.fillStyle = iso.isThreshold ? "#991b1b" : "#0f172a";
        ctx.fillText(iso.label, mid.sx, mid.sy);

        placedLabels.push(mid);
        placedForLevel += 1;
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

    // 2. Interpolated surface: Filled Contour Plot (contourf) OR Discrete Grid Cells
    const cellW = Math.max(2, this.cellSizeX * this.scale + 0.85);
    const cellH = Math.max(2, this.cellSizeY * this.scale + 0.85);
    const halfW = cellW * 0.5;
    const halfH = cellH * 0.5;

    const contourCache =
      this.renderStyle === "contour" || this.overlays.contours
        ? this._ensureContourCache()
        : null;

    if (this.renderStyle === "contour" && contourCache) {
      ctx.save();
      this._clipToCityPolygons(ctx);
      const topLeft = this.worldToScreen(contourCache.minWx, contourCache.maxWy);
      const botRight = this.worldToScreen(contourCache.maxWx, contourCache.minWy);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(
        contourCache.canvas,
        topLeft.sx,
        topLeft.sy,
        Math.max(1, botRight.sx - topLeft.sx),
        Math.max(1, botRight.sy - topLeft.sy)
      );

      // AoA hatching mask cleanly clipped to city boundary
      if (this.overlays.aoaMask) {
        ctx.fillStyle = this.hatchPattern;
        for (const cell of this.projectedCells) {
          if (cell.within_aoa) continue;
          const { sx, sy } = this.worldToScreen(cell.wx, cell.wy);
          if (sx + halfW < 0 || sx - halfW > this.width || sy + halfH < 0 || sy - halfH > this.height) {
            continue;
          }
          ctx.fillRect(sx - halfW, sy - halfH, cellW, cellH);
        }
      }
      ctx.restore();
    } else {
      ctx.save();
      this._clipToCityPolygons(ctx);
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
      ctx.restore();
    }

    // 2b. Crisp Marching Squares Contour Isolines & Inline Labels
    if (this.overlays.contours && contourCache) {
      this._drawContourIsolines(ctx, contourCache);
    }

    // Highlight hovered grid cell / location
    if (this.hoveredItem && this.hoveredItem.type === "grid") {
      const c = this.hoveredItem.data;
      const { sx, sy } = this.worldToScreen(c.wx, c.wy);
      if (this.renderStyle === "contour") {
        ctx.beginPath();
        ctx.arc(sx, sy, 5, 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.strokeRect(sx - halfW, sy - halfH, cellW, cellH);
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1;
        ctx.strokeRect(sx - halfW - 1, sy - halfH - 1, cellW + 2, cellH + 2);
      }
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
