// Metrics core: the shared numeric helpers + run-wide statistics the bottom
// metrics dock (dock.js) renders from. No DOM here; dock.js owns presentation.
//
// Two reference frames, on purpose:
//   - WITHIN-SCENE badness: a value mapped 0..1 across the current scene's cells
//     and coloured by each metric's direction. Tells the relative story (which
//     edit in this scene moved this channel most).
//   - RUN-WIDE stats (percentiles, p98, medians): where a value sits across the
//     whole run. Restores absolute magnitude and cross-scene comparison, which
//     within-scene normalization alone hides.
// Every number traces to cell.metrics[name].value (or .skipped) and metric_info;
// nulls/skips are dropped, never counted as zero.

import { state, currentScene, currentCell, selectPreset } from "/static/viewer.js";

// good (consistent) -> mid -> bad (changed). Matches the CSS accent/warn/err.
const STOP_GOOD = [0x6f, 0xbf, 0x73];
const STOP_MID = [0xd8, 0xa3, 0x41];
const STOP_BAD = [0xd9, 0x63, 0x63];
const NEUTRAL = "var(--bg-3)";

// Category fill colours, mirroring viewer.css (SVG presentation attributes do
// not resolve CSS var(), so the data-driven ones are duplicated here).
export const CAT_COLOR = {
  calibration: "#9c9c9c",
  preserving: "#6fbf73",
  changing: "#d77ad0",
};

// Expected-band windows on the NORMALIZED geometry composite [0,1] (Expectation
// view). Distinct from the diff-mean (0..255) thresholds the sanity chip uses.
export const COMPOSITE_BANDS = {
  none: [0.0, 0.1],
  small: [0.05, 0.3],
  moderate: [0.25, 0.6],
  large: [0.5, 1.0],
};

export function lerp(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

// badness in [0,1] -> css rgb string. null -> neutral grey (no data / flat).
export function badnessColor(b) {
  if (b === null || b === undefined || Number.isNaN(b)) return NEUTRAL;
  const rgb = b < 0.5 ? lerp(STOP_GOOD, STOP_MID, b / 0.5)
                      : lerp(STOP_MID, STOP_BAD, (b - 0.5) / 0.5);
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

export function metricInfo(name) {
  return (state.manifest.metric_info || {})[name] || null;
}

// Ordered per-cell metric names present anywhere in this run, geometry before
// appearance, set-level excluded. Cached on the manifest so columns are stable.
export function metricColumns() {
  if (state.manifest._metricColumns) return state.manifest._metricColumns;
  const info = state.manifest.metric_info || {};
  const present = new Set();
  for (const scene of state.manifest.scenes) {
    for (const cell of scene.cells) {
      const m = cell.metrics;
      if (m) for (const k of Object.keys(m)) present.add(k);
    }
  }
  const groupRank = { geometry: 0, appearance: 1, set: 2 };
  const cols = [...present]
    .filter((n) => info[n] && info[n].group !== "set")
    .sort((a, b) => {
      const ga = groupRank[info[a].group] ?? 9;
      const gb = groupRank[info[b].group] ?? 9;
      if (ga !== gb) return ga - gb;
      return info[a].label.localeCompare(info[b].label);
    });
  state.manifest._metricColumns = cols;
  return cols;
}

export function geometryMetrics() {
  const info = state.manifest.metric_info || {};
  return metricColumns().filter((m) => info[m] && info[m].group === "geometry");
}

export function appearanceMetrics() {
  const info = state.manifest.metric_info || {};
  return metricColumns().filter((m) => info[m] && info[m].group === "appearance");
}

// Numeric score for a cell+metric, or null for missing/skipped/non-numeric.
export function rawValue(cell, metric) {
  const m = cell.metrics && cell.metrics[metric];
  if (!m || m.skipped || m.value === null || m.value === undefined) return null;
  return typeof m.value === "number" && Number.isFinite(m.value) ? m.value : null;
}

// For each metric column, min/max of finite values across the scene's ok cells.
export function sceneRanges(scene, cols) {
  const ranges = {};
  for (const metric of cols) {
    let lo = Infinity, hi = -Infinity, n = 0;
    for (const cell of scene.cells) {
      if (cell.status !== "ok") continue;
      const v = rawValue(cell, metric);
      if (v === null) continue;
      lo = Math.min(lo, v); hi = Math.max(hi, v); n += 1;
    }
    ranges[metric] = n > 0 ? { lo, hi, n } : null;
  }
  return ranges;
}

// badness 0..1 for a value within a scene range, respecting direction. null if
// no data or the scene is flat for this metric (nothing relative to show).
export function badness(value, range, lowerBetter) {
  if (value === null || range === null) return null;
  if (range.hi <= range.lo) return null;
  const norm = (value - range.lo) / (range.hi - range.lo);
  return lowerBetter ? norm : 1 - norm;
}

export function fmtValue(v, unit) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const abs = Math.abs(v);
  const s = abs >= 100 ? v.toFixed(1) : abs >= 1 ? v.toFixed(3) : v.toFixed(4);
  return unit ? `${s} ${unit}` : s;
}

// ----- run-wide statistics --------------------------------------------------

function percentile(sorted, q) {
  const n = sorted.length;
  if (n === 0) return null;
  if (n === 1) return sorted[0];
  const idx = q * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

// count of sorted values <= v, via upper-bound binary search.
function countLE(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Per-metric run-wide stats, memoized on the manifest (mirrors _metricColumns).
// Shape: { [metric]: {sorted, n, min, max, p50, p98} }, plus _composite
// {sorted,n,p50} and _okCells (total ok cell count run-wide).
export function ensureRunStats() {
  if (state.manifest._runStats) return state.manifest._runStats;
  const cols = metricColumns();
  const buckets = {};
  for (const m of cols) buckets[m] = [];
  let okCells = 0;
  for (const scene of state.manifest.scenes) {
    for (const cell of scene.cells) {
      if (cell.status !== "ok") continue;
      okCells += 1;
      for (const m of cols) {
        const v = rawValue(cell, m);
        if (v !== null) buckets[m].push(v);
      }
    }
  }
  const stats = {};
  for (const m of cols) {
    const arr = buckets[m].sort((a, b) => a - b);
    const n = arr.length;
    stats[m] = n === 0
      ? { sorted: arr, n: 0, min: null, max: null, p2: null, p50: null, p98: null }
      : {
          sorted: arr, n,
          min: arr[0], max: arr[n - 1],
          p2: percentile(arr, 0.02), p50: percentile(arr, 0.5), p98: percentile(arr, 0.98),
        };
  }
  state.manifest._runStats = stats;

  // Composite distribution (needs per-metric p98 above), for the scatter cross.
  const comps = [];
  for (const scene of state.manifest.scenes) {
    for (const cell of scene.cells) {
      if (cell.status !== "ok") continue;
      const c = geometryComposite(cell);
      if (c.value !== null) comps.push(c.value);
    }
  }
  comps.sort((a, b) => a - b);
  stats._composite = comps.length
    ? { sorted: comps, n: comps.length, p50: percentile(comps, 0.5) }
    : { sorted: comps, n: 0, p50: null };
  stats._okCells = okCells;
  return stats;
}

// Direction-normalized "more changed" quantity: lower_better metrics pass v
// through; higher_better (pyiqa_ssim) flips to 1-v, so larger always = "more
// changed". Used for the scatter axes so right/up is always more change.
export function moreChanged(metric, v) {
  if (v === null || v === undefined) return null;
  const info = metricInfo(metric);
  return info && !info.lower_better ? 1 - v : v;
}

// Run-wide p98 of the "more changed" quantity for a metric (stable axis max,
// robust to a single blown value). Falls back to 1 when finite nowhere.
export function axisMaxFor(metric) {
  const st = ensureRunStats()[metric];
  if (!st || st.n === 0) return 1;
  const info = metricInfo(metric);
  if (info && !info.lower_better) {
    const t = st.sorted.map((v) => 1 - v).sort((a, b) => a - b);
    return percentile(t, 0.98) || 1;
  }
  return st.p98 || st.max || 1;
}

// Direction-aware run percentile of v for metric m, in [0,1], where higher
// always means "more changed" (so lower_better grows with v, ssim is flipped).
// null when the metric is finite nowhere in the run.
export function runPercentile(metric, v) {
  if (v === null) return null;
  const st = ensureRunStats()[metric];
  if (!st || st.n === 0) return null;
  const p = countLE(st.sorted, v) / st.n;
  const info = metricInfo(metric);
  return info && !info.lower_better ? 1 - p : p;
}

// Mean of robustly-normalized present geometry metrics for a cell. Each metric
// is min-max scaled to its run (p2..p98) so the run FLOOR maps to ~0 (an
// identity edit reads ~0, not ~median) and the run ceiling to ~1, clamped.
// All geometry metrics are lower_better, so larger = worse; no per-metric flip.
// Returns {value: 0..1|null, k, total}.
export function geometryComposite(cell) {
  const geo = geometryMetrics();
  const stats = state.manifest._runStats; // may be mid-build; that's fine
  let sum = 0, k = 0;
  for (const m of geo) {
    const v = rawValue(cell, m);
    if (v === null) continue;
    const st = stats && stats[m];
    if (!st || st.n === 0) continue;
    const lo = st.p2 ?? st.min ?? 0;
    const hi = st.p98 ?? st.max ?? 1;
    const denom = hi - lo;
    sum += denom > 0 ? Math.max(0, Math.min(1, (v - lo) / denom)) : 0;
    k += 1;
  }
  return { value: k > 0 ? sum / k : null, k, total: geo.length };
}

// ----- selection ------------------------------------------------------------

// Select by cell identity (a scene can hold several cells per preset). null on
// cells filtered out of the current view.
export function selectByCell(cell) {
  const idx = state.filteredCells.indexOf(cell);
  if (idx >= 0) selectPreset(idx);
}

export { currentScene, currentCell };
