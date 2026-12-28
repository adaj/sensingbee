/**
 * SensingBee Editorial Tables & SVG Chart Renderers.
 * Zero external charting libraries — Tufte hairline tables & restrained two-accent SVGs.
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
  kde: "Real OSM KDE",
  cell_count: "Cell Count",
  fake_map_control: "Fake Map",
  none: "No Geography",
};

const GEO_MODE_ORDER = {
  kde: 0,
  cell_count: 1,
  fake_map_control: 2,
  none: 3,
};

// Restrained scientific palette for multi-series sparsity lines
const SPARSITY_COLORS = {
  regression_kriging: "#0f766e",
  rfsi: "#334155",
  ordinary_kriging: "#94a3b8",
  idw: "#cbd5e1",
  hist_gb: "#d97706",
};

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function helpTipHtml(tip, ariaLabel = "Help") {
  return `<button type="button" class="help-tip" data-tip="${escapeHtml(tip)}" aria-label="${escapeHtml(ariaLabel)}">?</button>`;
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

function fmtSignedDelta(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return `<span class="delta-neutral">—</span>`;
  }
  const sign = val > 0 ? "+" : "−";
  const absStr = Math.abs(Number(val)).toFixed(digits);
  const cls = val < -1e-6 ? "delta-good" : val > 1e-6 ? "delta-bad" : "delta-neutral";
  return `<span class="${cls}">${val === 0 ? "0.00" : `${sign}${absStr}`}</span>`;
}

function fmtSignedPlain(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  if (Math.abs(val) < 1e-9) return "0.00";
  return `${val > 0 ? "+" : "−"}${Math.abs(val).toFixed(digits)}`;
}

/**
 * Computes the Geohunter placebo verdict summary shared between the
 * 1-line Takeaway Strip and the Geography Check editorial report.
 */
export function summarizeGeoAblation(geoAblationRows, selectedBandwidthM = null) {
  if (!Array.isArray(geoAblationRows) || geoAblationRows.length === 0) {
    return null;
  }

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

  const bandwidthM = (kdeRow && kdeRow.selected_bandwidth_m) ?? selectedBandwidthM;
  const cvStrategy = (kdeRow && kdeRow.cv_strategy) || modelRows[0]?.cv_strategy || "";

  return {
    focusModel,
    modelRows,
    kdeRow,
    fakeRow,
    noneRow,
    genuineSignal,
    deltaVsFake,
    deltaVsNone,
    pctVsFake,
    bandwidthM,
    cvStrategy,
  };
}

export function renderGeoAblation(
  containerEl,
  geoAblationRows,
  geoWarnings = [],
  selectedBandwidthM = null,
  options = {}
) {
  const verdictEl = options.verdictEl || null;
  const summary = summarizeGeoAblation(geoAblationRows, selectedBandwidthM);

  if (!summary) {
    if (verdictEl) verdictEl.innerHTML = "";
    containerEl.innerHTML = `
      <div class="section-micro-header">
        <span class="micro-label">Geography Ablation (Geohunter Control)</span>
      </div>
      <div class="empty-state">
        Placebo ablation was not enabled for this run. Verify whether real OSM KDE features beat a spatially-autocorrelated Fake Map placebo.
        ${
          options.onRunGeoAblation
            ? `<div class="empty-state-action"><button type="button" class="btn btn-outline btn-xs" id="btn-inline-geo-ablation">Enable &amp; run Geography Check</button></div>`
            : ""
        }
      </div>
    `;
    const btn = containerEl.querySelector("#btn-inline-geo-ablation");
    if (btn && options.onRunGeoAblation) {
      btn.addEventListener("click", () => options.onRunGeoAblation());
    }
    return;
  }

  const bwClause =
    summary.bandwidthM !== null &&
    summary.bandwidthM !== undefined &&
    Number.isFinite(summary.bandwidthM)
      ? ` (h* = ${Math.round(summary.bandwidthM)} m)`
      : "";

  const fakeClause =
    summary.deltaVsFake !== null
      ? `<strong>${fmtSignedPlain(summary.deltaVsFake, 2)} RMSE</strong>${
          summary.pctVsFake !== null ? ` (${fmtSignedPlain(summary.pctVsFake, 1)}%)` : ""
        }`
      : "";

  const noneClause =
    summary.deltaVsNone !== null
      ? ` and No Geography by <strong>${fmtSignedPlain(summary.deltaVsNone, 2)} RMSE</strong>`
      : "";

  const verdictHtml = summary.genuineSignal
    ? `
      <div class="verdict-callout">
        <span class="verdict-dot" aria-hidden="true"></span>
        <span class="verdict-lead">Real urban geography verified.</span>
        Under ${escapeHtml(formatCvName(summary.cvStrategy))}, OSM KDE${escapeHtml(bwClause)} improves ${escapeHtml(formatModelName(summary.focusModel))} over the Fake Map placebo by ${fakeClause}${noneClause}.
      </div>
    `
    : `
      <div class="verdict-callout verdict-caution">
        <span class="verdict-dot" aria-hidden="true"></span>
        <span class="verdict-lead">No reliable gain over Fake Map placebo.</span>
        Under ${escapeHtml(formatCvName(summary.cvStrategy))}, OSM KDE${escapeHtml(bwClause)} did not outperform spatially-autocorrelated placebo controls for ${escapeHtml(formatModelName(summary.focusModel))}${
          fakeClause ? ` (${fakeClause} vs. Fake Map)` : ""
        }; apparent geographic gains may reflect spatial memorization.
      </div>
    `;

  if (verdictEl) {
    verdictEl.innerHTML = verdictHtml;
  }

  const distinctModels = Array.from(new Set(geoAblationRows.map((r) => r.model)));
  const hasMultipleModels = distinctModels.length > 1;
  let showAllModels = false;

  const renderTable = () => {
    const activeRows = showAllModels
      ? [...geoAblationRows].sort((a, b) => {
          if (a.model !== b.model) {
            if (a.model === summary.focusModel) return -1;
            if (b.model === summary.focusModel) return 1;
            return a.model.localeCompare(b.model);
          }
          return (GEO_MODE_ORDER[a.geo_mode] ?? 99) - (GEO_MODE_ORDER[b.geo_mode] ?? 99);
        })
      : [...summary.modelRows].sort(
          (a, b) => (GEO_MODE_ORDER[a.geo_mode] ?? 99) - (GEO_MODE_ORDER[b.geo_mode] ?? 99)
        );

    const rowsHtml = activeRows
      .map((r) => {
        const isVerifiedKde =
          summary.genuineSignal &&
          r.geo_mode === "kde" &&
          r.model === summary.focusModel;

        const rmseStr =
          r.geo_mode === "fake_map_control" &&
          r.rmse_std !== null &&
          r.rmse_std !== undefined &&
          Number.isFinite(r.rmse_std)
            ? `${fmt(r.rmse, 2)} &plusmn; ${fmt(r.rmse_std, 2)}`
            : fmt(r.rmse, 2);

        const bwStr =
          r.selected_bandwidth_m !== null &&
          r.selected_bandwidth_m !== undefined &&
          Number.isFinite(r.selected_bandwidth_m)
            ? `${Math.round(r.selected_bandwidth_m)} m`
            : "—";

        const modelSub = showAllModels
          ? `<span class="row-sub-model">${escapeHtml(formatModelName(r.model))}</span>`
          : "";

        return `
          <tr class="${isVerifiedKde ? "row-best" : ""}" title="MAE: ${fmt(r.mae, 3)}">
            <td>
              <strong>${escapeHtml(formatGeoMode(r.geo_mode))}</strong>${
                isVerifiedKde ? `<span class="row-tag-best">Verified</span>` : ""
              }
              ${modelSub}
            </td>
            <td class="num">${isVerifiedKde ? `<strong>${rmseStr}</strong>` : rmseStr}</td>
            <td class="num">${fmt(r.r2, 3)}</td>
            <td class="num">${bwStr}</td>
            <td class="num">${fmtSignedDelta(r.delta_rmse_vs_none, 2)}</td>
            <td class="num">${fmtSignedDelta(r.delta_rmse_vs_fake_map, 2)}</td>
          </tr>
        `;
      })
      .join("");

    const microTitle = showAllModels
      ? `Placebo Ablation · All Models (${distinctModels.length}) · ${formatCvName(summary.cvStrategy)}`
      : `Placebo Ablation · ${formatModelName(summary.focusModel)} · ${formatCvName(summary.cvStrategy)}`;

    const toggleHtml = hasMultipleModels
      ? `<button type="button" class="table-action-link" data-action="toggle-ablation-models">${
          showAllModels
            ? `Show ${escapeHtml(formatModelName(summary.focusModel))} only`
            : `Show all models (${distinctModels.length})`
        }</button>`
      : "";

    containerEl.innerHTML = `
      ${verdictEl ? "" : `<div class="geo-verdict-slot">${verdictHtml}</div>`}
      <div class="section-micro-header">
        <span class="micro-label-group">
          <span class="micro-label">${escapeHtml(microTitle)}</span>
          ${helpTipHtml(
            "Compares real city map density against a shifted 'fake map' control to confirm gains come from true geography, not spatial memorization.",
            "About Placebo Ablation"
          )}
        </span>
      </div>
      <div class="table-scroll">
        <table class="sci-table">
          <thead>
            <tr>
              <th>Mode</th>
              <th class="num"><span class="th-help-wrap"><span>RMSE (&plusmn; std)</span>${helpTipHtml("Root Mean Squared Error on held-out sensors — lower is better.", "About RMSE")}</span></th>
              <th class="num"><span class="th-help-wrap"><span>R&sup2;</span>${helpTipHtml("Share of spatial variance explained on held-out sensors — closer to 1.0 is better.", "About R-squared")}</span></th>
              <th class="num"><span class="th-help-wrap"><span>h*</span>${helpTipHtml("Kernel smoothing radius in meters chosen strictly inside training folds.", "About h-star bandwidth")}</span></th>
              <th class="num" title="Negative indicates error reduction vs No Geography">&Delta; vs None</th>
              <th class="num"><span class="th-help-wrap"><span>&Delta; vs Fake</span>${helpTipHtml("Error change compared to the shifted-map placebo; negative values mean real urban geography helps.", "About Delta vs Fake")}</span></th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      ${toggleHtml}
    `;

    const toggleBtn = containerEl.querySelector('[data-action="toggle-ablation-models"]');
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        showAllModels = !showAllModels;
        renderTable();
      });
    }
  };

  renderTable();
}

function classifyFeatureTwoTone(featureName) {
  const lower = String(featureName).toLowerCase();
  const isUrban =
    lower.startsWith("kde_") ||
    lower.startsWith("count_") ||
    lower.endsWith("_km2") ||
    lower.includes("osm_") ||
    lower.includes("poi_") ||
    lower.includes("landuse") ||
    lower.includes("road") ||
    lower.includes("urban");
  if (isUrban) {
    return { category: "Urban KDE", color: "#0f766e" };
  }
  return { category: "Spatial / Aux", color: "#94a3b8" };
}

export function renderFeatureImportanceChart(containerEl, items) {
  if (!Array.isArray(items) || items.length === 0) {
    containerEl.innerHTML = `
      <div class="section-micro-header">
        <span class="micro-label">Top Feature Drivers</span>
      </div>
      <div class="empty-state">
        Feature weights are unavailable for pure geostatistical winners (IDW or Ordinary Kriging).
      </div>
    `;
    return;
  }

  const topItems = [...items]
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 10);
  const maxVal = Math.max(1e-9, ...topItems.map((d) => Math.abs(d.importance)));

  const width = 480;
  const leftMargin = 166;
  const rightMargin = 54;
  const topMargin = 6;
  const rowHeight = 26;
  const barHeight = 10;
  const chartW = width - leftMargin - rightMargin;
  const height = topMargin + topItems.length * rowHeight + 8;

  const barsSvg = topItems
    .map((item, i) => {
      const y = topMargin + i * rowHeight;
      const barY = y + Math.round((rowHeight - barHeight) * 0.5) - 2;
      const textY = y + rowHeight * 0.52;
      const val = Math.max(0, item.importance);
      const barW = Math.max(2, (val / maxVal) * chartW);
      const { color, category } = classifyFeatureTwoTone(item.feature);
      const label =
        item.feature.length > 23 ? `${item.feature.slice(0, 22)}…` : item.feature;

      return `
        <g>
          <title>${escapeHtml(item.feature)} (${category}): ${(val * 100).toFixed(2)}%</title>
          <text x="${leftMargin - 10}" y="${textY.toFixed(1)}" text-anchor="end" fill="#475569" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${escapeHtml(label)}</text>
          <rect x="${leftMargin}" y="${barY}" width="${chartW}" height="${barHeight}" rx="2" fill="#f1f5f9" />
          <rect x="${leftMargin}" y="${barY}" width="${barW.toFixed(1)}" height="${barHeight}" rx="2" fill="${color}" />
          <text x="${(leftMargin + chartW + 8).toFixed(1)}" y="${textY.toFixed(1)}" fill="#0f172a" font-size="11" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${(val * 100).toFixed(1)}%</text>
        </g>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="section-micro-header">
      <span class="micro-label-group">
        <span class="micro-label">Top Drivers (Normalized Importance)</span>
        ${helpTipHtml(
          "Relative contribution of urban map density (teal) and neighboring sensor or auxiliary covariates (slate) to the winning model.",
          "About Top Drivers"
        )}
      </span>
      <div class="chart-legend">
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#0f766e"></i>Urban KDE</span>
        <span class="chart-legend-item"><i class="chart-legend-swatch" style="background:#94a3b8"></i>Spatial / Aux</span>
      </div>
    </div>
    <svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Top feature drivers horizontal bar chart">
      ${barsSvg}
    </svg>
  `;
}

export function renderBenchmarkTable(containerEl, metrics, bestModel) {
  if (!Array.isArray(metrics) || metrics.length === 0) {
    containerEl.innerHTML = `<div class="empty-state">No model evaluation metrics returned.</div>`;
    return;
  }

  const sorted = [...metrics].sort((a, b) => a.rmse - b.rmse);
  const cvName = formatCvName(sorted[0].cv_strategy);

  const rowsHtml = sorted
    .map((m) => {
      const isBest = m.model === bestModel;
      const elevatedMoran =
        m.morans_i_residuals !== null &&
        m.morans_i_residuals !== undefined &&
        Math.abs(m.morans_i_residuals) > 0.35;

      const moranCell =
        m.morans_i_residuals !== null && m.morans_i_residuals !== undefined
          ? `${fmt(m.morans_i_residuals, 3)}${
              elevatedMoran
                ? `<span class="moran-warn-dot" title="Elevated residual spatial autocorrelation (|Moran's I| > 0.35)"></span>`
                : ""
            }`
          : "—";

      const rowTooltip = `Bias: ${fmt(m.bias, 3)} · Eval points: ${m.n_eval_points ?? "—"}`;

      return `
        <tr class="${isBest ? "row-best" : ""}" title="${escapeHtml(rowTooltip)}">
          <td>
            <strong>${escapeHtml(formatModelName(m.model))}</strong>${
              isBest ? `<span class="row-tag-best">Best</span>` : ""
            }
          </td>
          <td class="num">${isBest ? `<strong>${fmt(m.rmse, 3)}</strong>` : fmt(m.rmse, 3)}</td>
          <td class="num">${fmt(m.mae, 3)}</td>
          <td class="num">${fmt(m.r2, 3)}</td>
          <td class="num">${moranCell}</td>
          <td class="num">${fmtPct(m.picp, 1)}</td>
          <td class="num">${fmt(m.mpiw, 3)}</td>
          <td class="num">${fmt(m.fit_seconds, 2)}s</td>
        </tr>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="section-micro-header">
      <span class="micro-label">Spatial Cross-Validation Benchmark &middot; ${escapeHtml(cvName)}</span>
    </div>
    <table class="sci-table">
      <thead>
        <tr>
          <th>Model</th>
          <th class="num"><span class="th-help-wrap"><span>RMSE</span>${helpTipHtml("Root Mean Squared Error on held-out sensors — lower is better.", "About RMSE")}</span></th>
          <th class="num">MAE</th>
          <th class="num"><span class="th-help-wrap"><span>R&sup2;</span>${helpTipHtml("Share of spatial variance explained on held-out sensors — closer to 1.0 is better.", "About R-squared")}</span></th>
          <th class="num"><span class="th-help-wrap"><span>Moran's I</span>${helpTipHtml("Spatial autocorrelation remaining in prediction errors — closer to 0 is better.", "About Moran's I")}</span></th>
          <th class="num"><span class="th-help-wrap"><span>PICP</span>${helpTipHtml("Actual share of held-out sensors falling inside the 90% confidence band.", "About PICP")}</span></th>
          <th class="num"><span class="th-help-wrap"><span>MPIW</span>${helpTipHtml("Average width of the 90% confidence interval — narrower at equal coverage is better.", "About MPIW")}</span></th>
          <th class="num">Time</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

export function renderLeakageComparison(bannerEl, spatialMetrics, leakageMetrics) {
  if (!Array.isArray(leakageMetrics) || leakageMetrics.length === 0) {
    bannerEl.hidden = true;
    bannerEl.innerHTML = "";
    return;
  }

  const spatialByModel = new Map();
  for (const m of spatialMetrics || []) {
    spatialByModel.set(m.model, m);
  }

  const comparisons = [];
  for (const leak of leakageMetrics) {
    const sp = spatialByModel.get(leak.model);
    if (sp && sp.cv_strategy !== leak.cv_strategy && sp.rmse > 1e-9) {
      const rmseDropPct = ((sp.rmse - leak.rmse) / sp.rmse) * 100;
      comparisons.push({ model: leak.model, spatial: sp, leak, rmseDropPct });
    }
  }

  // Only surface the footnote when meaningful spatial leakage (> 5% optimism) is present
  const meaningful = comparisons.filter(
    (c) => Number.isFinite(c.rmseDropPct) && c.rmseDropPct > 5
  );
  if (!meaningful.length) {
    bannerEl.hidden = true;
    bannerEl.innerHTML = "";
    return;
  }

  const itemsHtml = meaningful
    .sort((a, b) => b.rmseDropPct - a.rmseDropPct)
    .map(
      ({ model, spatial, leak, rmseDropPct }) => `
        <span>
          ${escapeHtml(formatModelName(model))}:
          ${fmt(spatial.rmse, 2)} Spatial vs ${fmt(leak.rmse, 2)} Random
          <span class="leakage-opt">(&minus;${rmseDropPct.toFixed(1)}% optimistic)</span>
        </span>
      `
    )
    .join("");

  bannerEl.innerHTML = `
    <div>
      <strong>Spatial leakage note:</strong> Non-spatial Random K-Fold underestimates true out-of-sensor error by splitting correlated locations across train and test folds.
    </div>
    <div class="leakage-list">${itemsHtml}</div>
  `;
  bannerEl.hidden = false;
}

export function renderPlacementTable(containerEl, recommendations, handlers = {}) {
  if (!Array.isArray(recommendations) || recommendations.length === 0) {
    containerEl.innerHTML = `
      <div class="section-micro-header">
        <span class="micro-label">Recommended Monitoring Sites</span>
      </div>
      <div class="empty-state">
        No new sensor placements requested. Increase <strong>New Sensors</strong> in Configure to rank priority expansion sites.
      </div>
    `;
    return;
  }

  const rowsHtml = recommendations
    .map((rec) => {
      const aoaText = rec.outside_aoa
        ? `<span class="aoa-text-out">Outside AoA</span>`
        : `<span class="aoa-text-in">In AoA</span>`;
      return `
        <tr class="row-clickable" data-rank="${rec.rank}" title="Click to pan & highlight pin #${rec.rank} on the map">
          <td><span class="rank-marker">${rec.rank}</span></td>
          <td class="num">${fmt(rec.lat, 4)}, ${fmt(rec.lon, 4)}</td>
          <td class="num">${fmt(rec.uncertainty_width, 2)}</td>
          <td class="num">${fmtMeters(rec.nearest_sensor_m)}</td>
          <td class="num"><strong>${fmt(rec.score, 2)}</strong></td>
          <td>${aoaText}</td>
        </tr>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="section-micro-header">
      <span class="micro-label-group">
        <span class="micro-label">Recommended Monitoring Sites &middot; Click Row to Focus Map</span>
        ${helpTipHtml(
          "Greedy locations maximizing uncertainty reduction while keeping minimum spacing from existing sensors.",
          "About Recommended Monitoring Sites"
        )}
      </span>
    </div>
    <table class="sci-table">
      <thead>
        <tr>
          <th>#</th>
          <th class="num">Coordinates</th>
          <th class="num">CI Width</th>
          <th class="num">Nearest Gap</th>
          <th class="num">Score</th>
          <th>AoA</th>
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

export function renderSparsityChart(
  containerEl,
  sparsityCurve,
  bestModel = null,
  handlers = {}
) {
  if (!Array.isArray(sparsityCurve) || sparsityCurve.length === 0) {
    containerEl.innerHTML = `
      <div class="section-micro-header">
        <span class="micro-label-group">
          <span class="micro-label">Sparsity Degradation (RMSE vs. Retained Sensors)</span>
          ${helpTipHtml(
            "Shows how prediction error grows as sensors are progressively removed from the network.",
            "About Sparsity Degradation"
          )}
        </span>
      </div>
      <div class="empty-state">
        Sparsity stress-test was not enabled for this run. Measure how model RMSE degrades as sensors are subsampled (100% &rarr; 25%).
        ${
          handlers.onRunSparsity
            ? `<div class="empty-state-action"><button type="button" class="btn btn-outline btn-xs" id="btn-inline-run-sparsity">Enable &amp; run sparsity test</button></div>`
            : ""
        }
      </div>
    `;
    const btn = containerEl.querySelector("#btn-inline-run-sparsity");
    if (btn && handlers.onRunSparsity) {
      btn.addEventListener("click", () => handlers.onRunSparsity());
    }
    return;
  }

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

  const width = 520;
  const height = 248;
  const margin = { top: 14, right: 20, bottom: 40, left: 50 };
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

  const xPos = (frac) =>
    allFracs.length === 1
      ? margin.left + plotW * 0.5
      : margin.left + ((maxFrac - frac) / fracSpan) * plotW;
  const yPos = (rmse) => margin.top + plotH - ((rmse - minY) / ySpan) * plotH;

  const yTicks = 4;
  let yGridSvg = "";
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + (i / yTicks) * ySpan;
    const y = yPos(val);
    yGridSvg += `
      <line x1="${margin.left}" y1="${y.toFixed(1)}" x2="${margin.left + plotW}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />
      <text x="${margin.left - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${val.toFixed(1)}</text>
    `;
  }

  let xTicksSvg = "";
  for (const f of allFracs) {
    const x = xPos(f);
    const samplePt = sparsityCurve.find((p) => p.retained_fraction === f);
    const nLabel = samplePt ? ` (n=${samplePt.n_sensors})` : "";
    xTicksSvg += `
      <text x="${x.toFixed(1)}" y="${margin.top + plotH + 17}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${Math.round(f * 100)}%${nLabel}</text>
    `;
  }

  const fallbackPalette = ["#475569", "#94a3b8", "#d97706", "#0f172a"];
  let fallbackIdx = 0;

  let seriesSvg = "";
  const legendItems = [];
  for (const [model, pts] of byModel.entries()) {
    const isBest = bestModel && model === bestModel;
    const color = isBest
      ? "#0f766e"
      : SPARSITY_COLORS[model] || fallbackPalette[fallbackIdx++ % fallbackPalette.length];

    legendItems.push(
      `<span class="chart-legend-item"><i class="chart-legend-swatch" style="background:${color}"></i>${escapeHtml(formatModelName(model))}</span>`
    );

    const pathD = pts
      .map(
        (p, idx) =>
          `${idx === 0 ? "M" : "L"}${xPos(p.retained_fraction).toFixed(1)},${yPos(p.rmse).toFixed(1)}`
      )
      .join(" ");

    const circles = pts
      .map((p) => {
        const cx = xPos(p.retained_fraction).toFixed(1);
        const cy = yPos(p.rmse).toFixed(1);
        return `
          <circle cx="${cx}" cy="${cy}" r="${isBest ? 4 : 3.4}" fill="${color}" stroke="#ffffff" stroke-width="1.5">
            <title>${escapeHtml(formatModelName(model))} @ ${Math.round(p.retained_fraction * 100)}% (${p.n_sensors} sensors): RMSE=${fmt(p.rmse, 3)}, MAE=${fmt(p.mae, 3)}, R²=${fmt(p.r2, 3)}</title>
          </circle>
        `;
      })
      .join("");

    seriesSvg += `
      <path d="${pathD}" fill="none" stroke="${color}" stroke-width="${isBest ? 2.4 : 1.8}" stroke-linejoin="round" stroke-linecap="round" />
      ${circles}
    `;
  }

  containerEl.innerHTML = `
    <div class="section-micro-header">
      <span class="micro-label-group">
        <span class="micro-label">Sparsity Degradation (RMSE vs. Retained Sensors)</span>
        ${helpTipHtml(
          "Shows how prediction error grows as sensors are progressively removed from the network.",
          "About Sparsity Degradation"
        )}
      </span>
      <div class="chart-legend">${legendItems.join("")}</div>
    </div>
    <svg class="svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Sparsity degradation curve">
      ${yGridSvg}
      ${xTicksSvg}
      <line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#cbd5e1" stroke-width="1" />
      ${seriesSvg}
      <text x="${margin.left + plotW * 0.5}" y="${height - 4}" text-anchor="middle" fill="#64748b" font-size="10.5">Retained Sensors (% of Network)</text>
      <text x="13" y="${margin.top + plotH * 0.5}" text-anchor="middle" fill="#64748b" font-size="10.5" transform="rotate(-90 13 ${margin.top + plotH * 0.5})">Spatial CV RMSE</text>
    </svg>
  `;
}
