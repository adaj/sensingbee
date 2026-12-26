/**
 * SensingBee v2 Scientific Tables & SVG Chart Renderers.
 * Zero external charting libraries — crisp inline SVG & semantic HTML tables.
 */

export const MODEL_LABELS = {
  idw: "IDW",
  ordinary_kriging: "Ordinary Kriging",
  rfsi: "RFSI",
  hist_gb: "HistGB Spatial",
  regression_kriging: "Regression Kriging",
};

export const CV_LABELS = {
  loso: "LOSO Spatial CV",
  spatial_block: "Spatial Block CV",
  random_kfold: "Random K-Fold",
};

export const GEO_MODE_LABELS = {
  none: "No Geography",
  cell_count: "Cell Count (sjoin)",
  kde: "KDE (pts/km²)",
  fake_map_control: "Fake Map Control",
};

const GEO_MODE_ORDER = {
  none: 0,
  cell_count: 1,
  kde: 2,
  fake_map_control: 3,
};

const MODEL_COLORS = {
  idw: "#64748b",
  ordinary_kriging: "#0284c7",
  rfsi: "#059669",
  hist_gb: "#7c3aed",
  regression_kriging: "#d97706",
};

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmt(val, digits = 3) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return Number(val).toFixed(digits);
}

function fmtPct(val, digits = 1) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

function fmtMeters(m) {
  if (m === null || m === undefined || !Number.isFinite(m)) return "—";
  if (m >= 1000) return `${(m / 1000).toFixed(2)} km`;
  return `${Math.round(m)} m`;
}

export function formatModelName(modelKey) {
  return MODEL_LABELS[modelKey] || modelKey;
}

export function formatCvName(cvKey) {
  return CV_LABELS[cvKey] || cvKey;
}

export function formatGeoMode(modeKey) {
  return GEO_MODE_LABELS[modeKey] || modeKey;
}

export function formatCategoryName(name) {
  if (!name) return "";
  return String(name)
    .replace(/^kde_/, "")
    .replace(/_km2$/, "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function fmtSignedDelta(val, digits = 3) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return `<span class="delta-neutral">—</span>`;
  }
  const sign = val > 0 ? "+" : "";
  const cls = val < -1e-6 ? "delta-good" : val > 1e-6 ? "delta-bad" : "delta-neutral";
  return `<span class="${cls}">${sign}${Number(val).toFixed(digits)}</span>`;
}

export function renderGeoAblation(
  containerEl,
  geoAblationRows,
  geoWarnings = [],
  selectedBandwidthM = null
) {
  const warningsHtml =
    Array.isArray(geoWarnings) && geoWarnings.length > 0
      ? `<div class="geo-ablation-warnings">
          ${geoWarnings
            .map((w) => `<div class="warning-pill">${escapeHtml(w)}</div>`)
            .join("")}
        </div>`
      : "";

  if (!Array.isArray(geoAblationRows) || geoAblationRows.length === 0) {
    containerEl.innerHTML = `
      <div class="empty-state">
        Geo Ablation (Geohunter Placebo Control) was not run for this experiment. Enable <strong>Run Geo Ablation (KDE vs. Count vs. Fake Map)</strong> in the sidebar and re-run to test whether urban geography beats a Fake Map placebo.
      </div>
      ${warningsHtml}
    `;
    return;
  }

  // Identify primary comparison rows (matched to best KDE model)
  const kdeRows = geoAblationRows.filter((r) => r.geo_mode === "kde");
  const primaryKde = kdeRows.length
    ? [...kdeRows].sort((a, b) => a.rmse - b.rmse)[0]
    : null;
  const focusModel = primaryKde ? primaryKde.model : geoAblationRows[0].model;
  const modelRows = geoAblationRows.filter((r) => r.model === focusModel);

  const kdeRow = modelRows.find((r) => r.geo_mode === "kde") || null;
  const fakeRow = modelRows.find((r) => r.geo_mode === "fake_map_control") || null;
  const noneRow = modelRows.find((r) => r.geo_mode === "none") || null;

  const beatsFake = Boolean(kdeRow && fakeRow && kdeRow.rmse < fakeRow.rmse);
  const beatsNone = Boolean(kdeRow && noneRow && kdeRow.rmse < noneRow.rmse);
  const genuineSignal = Boolean(
    kdeRow && fakeRow && beatsFake && (noneRow ? beatsNone : true)
  );

  const deltaVsFake =
    kdeRow && fakeRow
      ? kdeRow.delta_rmse_vs_fake_map !== null &&
        kdeRow.delta_rmse_vs_fake_map !== undefined
        ? kdeRow.delta_rmse_vs_fake_map
        : kdeRow.rmse - fakeRow.rmse
      : null;

  const deltaVsNone =
    kdeRow && noneRow
      ? kdeRow.delta_rmse_vs_none !== null &&
        kdeRow.delta_rmse_vs_none !== undefined
        ? kdeRow.delta_rmse_vs_none
        : kdeRow.rmse - noneRow.rmse
      : null;

  const pctVsFake =
    deltaVsFake !== null && fakeRow && fakeRow.rmse > 1e-9
      ? (deltaVsFake / fakeRow.rmse) * 100
      : null;
  const pctVsNone =
    deltaVsNone !== null && noneRow && noneRow.rmse > 1e-9
      ? (deltaVsNone / noneRow.rmse) * 100
      : null;

  const bwVal = (kdeRow && kdeRow.selected_bandwidth_m) ?? selectedBandwidthM;
  const bwChip =
    bwVal !== null && bwVal !== undefined
      ? `<span class="verdict-chip">Optimal h*: ${Math.round(bwVal)} m</span>`
      : "";

  const fakeChip =
    deltaVsFake !== null
      ? `<span class="verdict-chip">&Delta;RMSE vs Fake Map: ${fmtSignedDelta(deltaVsFake, 3)}${
          pctVsFake !== null
            ? ` (${pctVsFake > 0 ? "+" : ""}${pctVsFake.toFixed(1)}%)`
            : ""
        }</span>`
      : "";

  const noneChip =
    deltaVsNone !== null
      ? `<span class="verdict-chip">&Delta;RMSE vs No Geo: ${fmtSignedDelta(deltaVsNone, 3)}${
          pctVsNone !== null
            ? ` (${pctVsNone > 0 ? "+" : ""}${pctVsNone.toFixed(1)}%)`
            : ""
        }</span>`
      : "";

  const verdictHtml = genuineSignal
    ? `
      <div class="verdict-banner verdict-verified">
        <div class="verdict-header">
          <div class="verdict-title">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" aria-hidden="true">
              <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
              <polyline points="22 4 12 14.01 9 11.01" />
            </svg>
            <span>Genuine Geographic Signal Verified</span>
          </div>
          <span class="badge badge-emerald">Geohunter Placebo Passed</span>
        </div>
        <p class="verdict-desc">
          True KDE urban density features (points/km&sup2;) outperform both the <strong>Fake Map Control</strong> (spatially-autocorrelated placebo) and the <strong>No Geography</strong> baseline under ${escapeHtml(formatCvName(kdeRow.cv_strategy))} for ${escapeHtml(formatModelName(focusModel))}.
        </p>
        <div class="verdict-metrics">
          ${fakeChip}
          ${noneChip}
          ${bwChip}
        </div>
      </div>
    `
    : `
      <div class="verdict-banner verdict-caution">
        <div class="verdict-header">
          <div class="verdict-title">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
            <span>No Reliable Gain Over Fake Map Placebo</span>
          </div>
          <span class="badge badge-amber">Spatial Memorization Caution</span>
        </div>
        <p class="verdict-desc">
          Real geographic KDE features did not beat both the spatially-autocorrelated <strong>Fake Map Control</strong> and the <strong>No Geography</strong> baseline for ${escapeHtml(formatModelName(focusModel))}. Apparent geographic gains may reflect spatial memorization rather than real urban-mechanism signal.
        </p>
        <div class="verdict-metrics">
          ${fakeChip}
          ${noneChip}
          ${bwChip}
        </div>
      </div>
    `;

  const sortedRows = [...geoAblationRows].sort((a, b) => {
    if (a.model !== b.model) return a.model.localeCompare(b.model);
    return (GEO_MODE_ORDER[a.geo_mode] ?? 99) - (GEO_MODE_ORDER[b.geo_mode] ?? 99);
  });

  const rowsHtml = sortedRows
    .map((r) => {
      const isHighlight =
        genuineSignal && r.geo_mode === "kde" && r.model === focusModel;
      const modeBadgeClass =
        r.geo_mode === "kde"
          ? "badge-teal"
          : r.geo_mode === "fake_map_control"
            ? "badge-amber"
            : "badge-slate";
      const rmseStr =
        r.geo_mode === "fake_map_control" &&
        r.rmse_std !== null &&
        r.rmse_std !== undefined &&
        Number.isFinite(r.rmse_std)
          ? `${fmt(r.rmse, 3)} &plusmn; ${fmt(r.rmse_std, 3)}`
          : fmt(r.rmse, 3);
      const bwStr =
        r.selected_bandwidth_m !== null &&
        r.selected_bandwidth_m !== undefined &&
        Number.isFinite(r.selected_bandwidth_m)
          ? `${Math.round(r.selected_bandwidth_m)} m`
          : "—";

      return `
        <tr class="${isHighlight ? "row-best" : ""}">
          <td>
            <span class="model-cell">
              <span class="badge ${modeBadgeClass}">${escapeHtml(formatGeoMode(r.geo_mode))}</span>
              ${isHighlight ? `<span class="badge badge-emerald">Verified</span>` : ""}
            </span>
          </td>
          <td>${escapeHtml(formatModelName(r.model))}</td>
          <td><span class="badge badge-slate">${escapeHtml(formatCvName(r.cv_strategy))}</span></td>
          <td class="num"><strong>${rmseStr}</strong></td>
          <td class="num">${fmt(r.mae, 3)}</td>
          <td class="num">${fmt(r.r2, 3)}</td>
          <td class="num">${bwStr}</td>
          <td class="num">${fmtSignedDelta(r.delta_rmse_vs_none, 3)}</td>
          <td class="num">${fmtSignedDelta(r.delta_rmse_vs_fake_map, 3)}</td>
        </tr>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    ${verdictHtml}
    <div class="table-scroll">
      <table class="sci-table">
        <thead>
          <tr>
            <th>Geo Mode</th>
            <th>Model</th>
            <th>CV Strategy</th>
            <th class="num">RMSE (&plusmn; std)</th>
            <th class="num">MAE</th>
            <th class="num">R&sup2;</th>
            <th class="num">Selected h*</th>
            <th class="num" title="Negative indicates error reduction vs No Geography">&Delta; RMSE vs None</th>
            <th class="num" title="Negative indicates genuine geographic gain over Fake Map placebo">&Delta; RMSE vs Fake Map</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
    ${warningsHtml}
  `;
}

export function renderLeakageComparison(bannerEl, spatialMetrics, leakageMetrics) {
  if (!Array.isArray(leakageMetrics) || leakageMetrics.length === 0) {
    bannerEl.hidden = true;
    bannerEl.innerHTML = "";
    return;
  }

  // Pair leakage entries (typically random_kfold) against primary metrics (typically loso/spatial_block)
  const spatialByModel = new Map();
  for (const m of spatialMetrics || []) {
    spatialByModel.set(m.model, m);
  }

  const comparisons = [];
  for (const leak of leakageMetrics) {
    const sp = spatialByModel.get(leak.model);
    if (sp && sp.cv_strategy !== leak.cv_strategy) {
      const rmseDropPct =
        sp.rmse > 1e-9 ? ((sp.rmse - leak.rmse) / sp.rmse) * 100 : 0;
      comparisons.push({ model: leak.model, spatial: sp, leak, rmseDropPct });
    } else if (!sp) {
      comparisons.push({ model: leak.model, spatial: null, leak, rmseDropPct: null });
    }
  }

  if (!comparisons.length) {
    bannerEl.hidden = true;
    bannerEl.innerHTML = "";
    return;
  }

  const cardsHtml = comparisons
    .map(({ model, spatial, leak, rmseDropPct }) => {
      const biasBadge =
        rmseDropPct !== null && Number.isFinite(rmseDropPct)
          ? `<span class="badge ${rmseDropPct > 5 ? "badge-rose" : "badge-amber"}">${
              rmseDropPct >= 0
                ? `${rmseDropPct.toFixed(1)}% RMSE optimism`
                : `${Math.abs(rmseDropPct).toFixed(1)}% higher RMSE`
            }</span>`
          : "";

      const spatialRow = spatial
        ? `<div class="leakage-card-row"><span>${escapeHtml(formatCvName(spatial.cv_strategy))}</span><span>RMSE ${fmt(spatial.rmse, 3)} &middot; R&sup2; ${fmt(spatial.r2, 3)}</span></div>`
        : "";
      const leakRow = `<div class="leakage-card-row"><span>${escapeHtml(formatCvName(leak.cv_strategy))}</span><span>RMSE ${fmt(leak.rmse, 3)} &middot; R&sup2; ${fmt(leak.r2, 3)}</span></div>`;

      return `
        <div class="leakage-card">
          <div class="leakage-card-model">
            <span>${escapeHtml(formatModelName(model))}</span>
            ${biasBadge}
          </div>
          ${spatialRow}
          ${leakRow}
        </div>
      `;
    })
    .join("");

  bannerEl.innerHTML = `
    <div class="leakage-header">
      <div class="leakage-title">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
        <span>Spatial CV vs. Random K-Fold Leakage Ablation</span>
      </div>
      <span class="badge badge-amber">Methodological Warning</span>
    </div>
    <p class="leakage-desc">
      Non-spatial Random K-Fold splits co-located observations across train and test folds, leaking local spatial autocorrelation and systematically underestimating true out-of-sensor interpolation error.
    </p>
    <div class="leakage-mini-grid">${cardsHtml}</div>
  `;
  bannerEl.hidden = false;
}

export function renderBenchmarkTable(containerEl, metrics, bestModel) {
  if (!Array.isArray(metrics) || metrics.length === 0) {
    containerEl.innerHTML = `<div class="empty-state">No model evaluation metrics returned.</div>`;
    return;
  }

  const sorted = [...metrics].sort((a, b) => a.rmse - b.rmse);
  const rowsHtml = sorted
    .map((m) => {
      const isBest = m.model === bestModel;
      const moranBadge =
        m.morans_i_residuals !== null && m.morans_i_residuals !== undefined
          ? `${fmt(m.morans_i_residuals, 3)}${
              Math.abs(m.morans_i_residuals) > 0.35
                ? ` <span class="badge badge-amber" title="Elevated residual spatial autocorrelation">AC</span>`
                : ""
            }`
          : "—";

      return `
        <tr class="${isBest ? "row-best" : ""}">
          <td>
            <span class="model-cell">
              <span>${escapeHtml(formatModelName(m.model))}</span>
              ${isBest ? `<span class="badge badge-emerald">Best</span>` : ""}
            </span>
          </td>
          <td><span class="badge badge-slate">${escapeHtml(formatCvName(m.cv_strategy))}</span></td>
          <td class="num"><strong>${fmt(m.rmse, 3)}</strong></td>
          <td class="num">${fmt(m.mae, 3)}</td>
          <td class="num">${fmt(m.r2, 3)}</td>
          <td class="num">${fmt(m.bias, 3)}</td>
          <td class="num">${moranBadge}</td>
          <td class="num">${fmtPct(m.picp, 1)}</td>
          <td class="num">${fmt(m.mpiw, 3)}</td>
          <td class="num">${fmt(m.fit_seconds, 2)}s</td>
          <td class="num">${m.n_eval_points ?? "—"}</td>
        </tr>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <table class="sci-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>CV Strategy</th>
          <th class="num">RMSE</th>
          <th class="num">MAE</th>
          <th class="num">R&sup2;</th>
          <th class="num">Bias</th>
          <th class="num" title="Global Moran's I of spatial CV residuals (closer to 0 means less unmodeled spatial structure)">Moran's I</th>
          <th class="num" title="Prediction Interval Coverage Probability">PICP</th>
          <th class="num" title="Mean Prediction Interval Width">MPIW</th>
          <th class="num">Runtime</th>
          <th class="num">N Eval</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function classifyFeature(featureName) {
  const lower = String(featureName).toLowerCase();
  if (lower.startsWith("kde_") || lower.startsWith("count_") || lower.endsWith("_km2")) {
    return { category: "Geohunter KDE / Urban", color: "#059669" };
  }
  if (lower.includes("aux_") || lower.includes("cross") || lower.includes("var_")) {
    return { category: "Cross-Sensor", color: "#7c3aed" };
  }
  if (lower.includes("dist") || lower.includes("nearest")) {
    return { category: "Distance", color: "#0284c7" };
  }
  if (
    lower.includes("idw") ||
    lower.includes("knn") ||
    lower.includes("nn_val") ||
    lower.includes("neighbor") ||
    lower.includes("nbr")
  ) {
    return { category: "Spatial Neighbor", color: "#2563eb" };
  }
  return { category: "Geohunter KDE / Urban", color: "#059669" };
}

export function renderFeatureImportanceChart(containerEl, items) {
  if (!Array.isArray(items) || items.length === 0) {
    containerEl.innerHTML = `
      <div class="empty-state">
        Feature importances are unavailable for the winning model (pure geostatistical models such as IDW or Ordinary Kriging do not expose tree-based feature weights).
      </div>
    `;
    return;
  }

  const topItems = [...items]
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 15);
  const maxVal = Math.max(1e-9, ...topItems.map((d) => Math.abs(d.importance)));

  const width = 760;
  const leftMargin = 205;
  const rightMargin = 72;
  const topMargin = 10;
  const rowHeight = 28;
  const barHeight = 16;
  const chartW = width - leftMargin - rightMargin;
  const height = topMargin + topItems.length * rowHeight + 14;

  const barsSvg = topItems
    .map((item, i) => {
      const y = topMargin + i * rowHeight;
      const val = Math.max(0, item.importance);
      const barW = Math.max(2, (val / maxVal) * chartW);
      const { color, category } = classifyFeature(item.feature);
      const label =
        item.feature.length > 28 ? `${item.feature.slice(0, 27)}…` : item.feature;

      return `
        <g>
          <title>${escapeHtml(item.feature)} (${category}): ${(val * 100).toFixed(2)}%</title>
          <text x="${leftMargin - 10}" y="${y + barHeight * 0.78}" text-anchor="end" fill="#334155" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${escapeHtml(label)}</text>
          <rect x="${leftMargin}" y="${y + 2}" width="${chartW}" height="${barHeight}" rx="3" fill="#f1f5f9" />
          <rect x="${leftMargin}" y="${y + 2}" width="${barW.toFixed(1)}" height="${barHeight}" rx="3" fill="${color}" />
          <text x="${(leftMargin + barW + 8).toFixed(1)}" y="${y + barHeight * 0.78}" fill="#0f172a" font-size="11.5" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${(val * 100).toFixed(1)}%</text>
        </g>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="chart-header">
      <span class="chart-title">Top Feature Importances (Normalized Weight)</span>
      <div class="chart-legend">
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#2563eb"></i>Spatial Neighbor</span>
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#0284c7"></i>Distance</span>
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#7c3aed"></i>Cross-Sensor</span>
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#059669"></i>Geohunter KDE / Urban</span>
      </div>
    </div>
    <svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Feature importance bar chart">
      <line x1="${leftMargin}" y1="${topMargin - 2}" x2="${leftMargin}" y2="${height - 10}" stroke="#cbd5e1" stroke-width="1" />
      ${barsSvg}
    </svg>
  `;
}

export function renderSparsityChart(containerEl, sparsityCurve) {
  if (!Array.isArray(sparsityCurve) || sparsityCurve.length === 0) {
    containerEl.innerHTML = `
      <div class="empty-state">
        Sparsity stress-test was not enabled for this run. Toggle <strong>Run sparsity stress-test</strong> in the left sidebar and re-run to measure RMSE degradation as sensors are subsampled.
      </div>
    `;
    return;
  }

  // Group points by model
  const byModel = new Map();
  for (const pt of sparsityCurve) {
    if (!byModel.has(pt.model)) byModel.set(pt.model, []);
    byModel.get(pt.model).push(pt);
  }
  for (const pts of byModel.values()) {
    pts.sort((a, b) => b.retained_fraction - a.retained_fraction);
  }

  const allFracs = Array.from(
    new Set(sparsityCurve.map((p) => p.retained_fraction))
  ).sort((a, b) => b - a);
  const allRmses = sparsityCurve.map((p) => p.rmse).filter(Number.isFinite);

  const width = 760;
  const height = 270;
  const margin = { top: 20, right: 32, bottom: 44, left: 62 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const minFrac = Math.min(...allFracs);
  const maxFrac = Math.max(...allFracs);
  const fracSpan = Math.max(0.05, maxFrac - minFrac);

  const rawMinY = Math.min(...allRmses);
  const rawMaxY = Math.max(...allRmses);
  const yPad = Math.max(0.05, (rawMaxY - rawMinY) * 0.14);
  const minY = Math.max(0, rawMinY - yPad);
  const maxY = rawMaxY + yPad;
  const ySpan = Math.max(1e-6, maxY - minY);

  // X goes from highest retained fraction (left, 100%) to lowest (right, 25%) to show degradation
  const xPos = (frac) =>
    allFracs.length === 1
      ? margin.left + plotW * 0.5
      : margin.left + ((maxFrac - frac) / fracSpan) * plotW;
  const yPos = (rmse) => margin.top + plotH - ((rmse - minY) / ySpan) * plotH;

  // Horizontal gridlines & Y ticks
  const yTicks = 5;
  let yGridSvg = "";
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + (i / yTicks) * ySpan;
    const y = yPos(val);
    yGridSvg += `
      <line x1="${margin.left}" y1="${y.toFixed(1)}" x2="${margin.left + plotW}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />
      <text x="${margin.left - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${val.toFixed(2)}</text>
    `;
  }

  // X axis ticks
  let xGridSvg = "";
  for (const f of allFracs) {
    const x = xPos(f);
    const samplePt = sparsityCurve.find((p) => p.retained_fraction === f);
    const nLabel = samplePt ? ` (n=${samplePt.n_sensors})` : "";
    xGridSvg += `
      <line x1="${x.toFixed(1)}" y1="${margin.top}" x2="${x.toFixed(1)}" y2="${margin.top + plotH}" stroke="#f1f5f9" stroke-width="1" />
      <text x="${x.toFixed(1)}" y="${margin.top + plotH + 18}" text-anchor="middle" fill="#475569" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${Math.round(f * 100)}%${nLabel}</text>
    `;
  }

  // Model polylines & data point circles
  let seriesSvg = "";
  const legendItems = [];
  for (const [model, pts] of byModel.entries()) {
    const color = MODEL_COLORS[model] || "#2563eb";
    legendItems.push(
      `<span class="chart-legend-item"><i class="chart-legend-swatch" style="background:${color}"></i>${escapeHtml(formatModelName(model))}</span>`
    );

    const pathD = pts
      .map((p, idx) => `${idx === 0 ? "M" : "L"}${xPos(p.retained_fraction).toFixed(1)},${yPos(p.rmse).toFixed(1)}`)
      .join(" ");

    const circles = pts
      .map((p) => {
        const cx = xPos(p.retained_fraction).toFixed(1);
        const cy = yPos(p.rmse).toFixed(1);
        return `
          <circle cx="${cx}" cy="${cy}" r="4.5" fill="${color}" stroke="#ffffff" stroke-width="1.8">
            <title>${escapeHtml(formatModelName(model))} @ ${Math.round(p.retained_fraction * 100)}% (${p.n_sensors} sensors): RMSE=${fmt(p.rmse, 3)}, MAE=${fmt(p.mae, 3)}, R²=${fmt(p.r2, 3)}</title>
          </circle>
        `;
      })
      .join("");

    seriesSvg += `
      <path d="${pathD}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />
      ${circles}
    `;
  }

  containerEl.innerHTML = `
    <div class="chart-header">
      <span class="chart-title">Sensor Density Stress-Test: Spatial CV RMSE vs. Retained Sensors</span>
      <div class="chart-legend">${legendItems.join("")}</div>
    </div>
    <svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Sparsity degradation line chart">
      ${yGridSvg}
      ${xGridSvg}
      <line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}" stroke="#94a3b8" stroke-width="1.2" />
      <line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#94a3b8" stroke-width="1.2" />
      ${seriesSvg}
      <text x="${margin.left + plotW * 0.5}" y="${height - 6}" text-anchor="middle" fill="#475569" font-size="11.5" font-weight="600">Retained Sensor Network Density (% of Sensors)</text>
      <text x="16" y="${margin.top + plotH * 0.5}" text-anchor="middle" fill="#475569" font-size="11.5" font-weight="600" transform="rotate(-90 16 ${margin.top + plotH * 0.5})">Spatial CV RMSE</text>
    </svg>
  `;
}

export function renderPlacementTable(containerEl, recommendations, handlers = {}) {
  if (!Array.isArray(recommendations) || recommendations.length === 0) {
    containerEl.innerHTML = `
      <div class="empty-state">
        No new sensor placements requested. Increase <strong>New Sensors</strong> in the sidebar to compute optimal monitoring locations.
      </div>
    `;
    return;
  }

  const rowsHtml = recommendations
    .map((rec) => {
      const aoaBadge = rec.outside_aoa
        ? `<span class="badge badge-rose">Outside AoA</span>`
        : `<span class="badge badge-emerald">Within AoA</span>`;
      return `
        <tr class="row-clickable" data-rank="${rec.rank}" title="Click to focus pin #${rec.rank} on the map">
          <td><span class="rank-pill">${rec.rank}</span></td>
          <td class="num">${fmt(rec.lat, 5)}</td>
          <td class="num">${fmt(rec.lon, 5)}</td>
          <td class="num">${fmt(rec.uncertainty_width, 3)}</td>
          <td class="num">${fmtMeters(rec.nearest_sensor_m)}</td>
          <td class="num"><strong>${fmt(rec.score, 3)}</strong></td>
          <td>${aoaBadge}</td>
        </tr>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <table class="sci-table">
      <thead>
        <tr>
          <th>Rank</th>
          <th class="num">Latitude</th>
          <th class="num">Longitude</th>
          <th class="num">Uncertainty Width</th>
          <th class="num">Nearest Sensor</th>
          <th class="num">Priority Score</th>
          <th>AoA Status</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  const rows = containerEl.querySelectorAll("tbody tr[data-rank]");
  for (const row of rows) {
    const rank = Number(row.dataset.rank);
    row.addEventListener("mouseenter", () => {
      if (handlers.onHover) handlers.onHover(rank);
    });
    row.addEventListener("mouseleave", () => {
      if (handlers.onHover) handlers.onHover(null);
    });
    row.addEventListener("click", () => {
      if (handlers.onSelect) handlers.onSelect(rank);
    });
  }
}
