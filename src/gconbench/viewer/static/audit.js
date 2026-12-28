// Audit B: walk the false-positive inspection queue inside the viewer.
//
// `gconbench-calibrate failures` ranks the geometry-PRESERVED controls (same
// scene, fixed camera, only the lighting changed, so geometry is provably
// identical) by how much each metric drifted on them. Every item in that queue is
// a false positive by construction. This panel walks them.
//
// Two things it puts on screen that a CSV cannot:
//
//  1. The numbers next to the picture. While you look at the pair, the panel
//     shows what the metric read, and the fraction of
//     REAL editor edits the metric scored as more geometrically consistent than
//     this pair where nothing moved.
//  2. A verdict field. The locus (estimator vs comparator) and the mechanism are
//     judgments you can only make with the diagnostic layer in front of you, so
//     they are captured here and persisted SERVER-side to
//     runs/<run>/_auditB/notes.json, they are the raw material of the failure
//     cards, and must outlive the tab.
//
// Selecting an item jumps to the pair and switches to that metric's own
// diagnostic layer, so you are looking at the estimator's map (the depth, the
// vanishing points, the line field), not the scalar it collapsed to.

import { state } from "/static/viewer.js";
import { goToPair } from "/static/router.js";

const LOCI = ["", "comparator", "estimator", "both", "not-a-failure"];

export async function initAudit() {
  state.audit = { items: [], notes: {}, idx: -1, metric: null };
  try {
    const [q, n] = await Promise.all([
      fetch("/api/audit_queue").then((r) => (r.ok ? r.json() : { items: [] })),
      fetch("/api/audit_notes").then((r) => (r.ok ? r.json() : { notes: {} })),
    ]);
    state.audit.items = q.items || [];
    state.audit.notes = n.notes || {};
  } catch (e) {
    console.warn("audit: failed to load queue", e);
  }

  const section = document.getElementById("audit-section");
  if (!section) return;
  if (state.audit.items.length === 0) {
    // No queue for this run: hide the panel entirely rather than show an empty
    // one. Most runs have no Audit B queue.
    section.hidden = true;
    return;
  }
  section.hidden = false;

  const metrics = [...new Set(state.audit.items.map((i) => i.metric))].sort();
  state.audit.metric = metrics[0];
  const sel = document.getElementById("audit-metric");
  sel.innerHTML = "";
  for (const m of metrics) {
    const o = document.createElement("option");
    o.value = m;
    o.textContent = `${m} (${state.audit.items.filter((i) => i.metric === m).length})`;
    sel.appendChild(o);
  }
  sel.value = state.audit.metric;
  sel.addEventListener("change", () => {
    state.audit.metric = sel.value;
    state.audit.idx = -1;
    render();
  });

  document.getElementById("btn-audit-prev").addEventListener("click", () => step(-1));
  document.getElementById("btn-audit-next").addEventListener("click", () => step(+1));
  document.getElementById("btn-audit-save").addEventListener("click", saveNote);
  render();
}

/** Items of the currently selected metric, in queue order. */
function visible() {
  return state.audit.items.filter((i) => i.metric === state.audit.metric);
}

function noteKey(item) {
  // Keyed by metric AND pair: the same pair is queued by several metrics, and
  // each metric's verdict on it is a different judgment.
  return `${item.metric}::${item.pair_id}`;
}

export function step(delta) {
  const v = visible();
  if (v.length === 0) return;
  const next = state.audit.idx < 0 ? 0 : (state.audit.idx + delta + v.length) % v.length;
  open(next);
}

function open(idx) {
  const v = visible();
  const item = v[idx];
  if (!item) return;
  state.audit.idx = idx;
  // Land on the pair with the metric's OWN layer up, so the first thing seen is
  // what the estimator saw, not the score.
  const layer = (item.layers || "").split(";")[0] || null;
  goToPair(item.pair_id, { mode: "slider", layer });
  render();
}

async function saveNote() {
  const item = visible()[state.audit.idx];
  if (!item) return;
  const locus = document.getElementById("audit-locus").value;
  const text = document.getElementById("audit-note").value.trim();
  const key = noteKey(item);
  const note = locus || text ? { locus, note: text, ts: Date.now() } : null;
  try {
    const resp = await fetch("/api/audit_note", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key, note }),
    });
    if (!resp.ok) {
      flash("save failed: " + resp.status);
      return;
    }
    if (note) state.audit.notes[key] = note;
    else delete state.audit.notes[key];
    flash(note ? "verdict saved" : "verdict cleared");
    render();
  } catch (e) {
    console.warn("audit: save failed", e);
    flash("save failed");
  }
}

function render() {
  const v = visible();
  const item = v[state.audit.idx];
  const judged = v.filter((i) => state.audit.notes[noteKey(i)]).length;

  document.getElementById("audit-progress").textContent = `${judged} / ${v.length} judged`;

  const list = document.getElementById("audit-list");
  list.innerHTML = "";
  v.forEach((it, i) => {
    const li = document.createElement("li");
    li.className = "bookmark-item" + (i === state.audit.idx ? " active" : "");
    const done = state.audit.notes[noteKey(it)] ? "✓ " : "";
    const scene = String(it.scene || "").split("/").pop();
    li.innerHTML = `
      <div class="bm-line">${done}#${it.rank_raw} ${esc(scene)} · dir_${esc(it.ref_dir)}→dir_${esc(it.var_dir)}</div>
      <div class="bm-meta">${fmt(it.value, 4)} · above ${pct(it.edit_pct)} of real edits · ${esc(it.fp_class)}</div>`;
    li.addEventListener("click", () => open(i));
    list.appendChild(li);
  });

  const card = document.getElementById("audit-current");
  if (!item) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  document.getElementById("audit-stats").innerHTML = `
    <div class="audit-stat"><span class="k">value</span><span class="v">${fmt(item.value, 4)}</span></div>
    <div class="audit-stat"><span class="k">above</span><span class="v strong">${pct(item.edit_pct)} of real edits</span></div>
    <div class="audit-stat"><span class="k">floor pct</span><span class="v">${pct(item.floor_pct)}</span></div>
    <div class="audit-stat"><span class="k">resid z</span><span class="v">${fmt(item.resid_z, 2)}</span></div>
    <div class="audit-stat"><span class="k">class</span><span class="v">${esc(item.fp_class)}</span></div>
    <div class="audit-stat"><span class="k">queued by</span><span class="v">${esc(item.queued_by)}</span></div>`;

  const saved = state.audit.notes[noteKey(item)] || {};
  const locusSel = document.getElementById("audit-locus");
  locusSel.innerHTML = "";
  for (const l of LOCI) {
    const o = document.createElement("option");
    o.value = l;
    o.textContent = l || "Select a locus";
    locusSel.appendChild(o);
  }
  locusSel.value = saved.locus || "";
  document.getElementById("audit-note").value = saved.note || "";
}

function pct(x) {
  return x === null || x === undefined ? "-" : `${Math.round(x * 100)}%`;
}

function fmt(x, nd) {
  return x === null || x === undefined ? "-" : Number(x).toFixed(nd);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

function flash(msg) {
  const tag = document.getElementById("viewport-tag");
  if (!tag) return;
  tag.textContent = msg;
  clearTimeout(flash._t);
  flash._t = setTimeout(() => { tag.textContent = ""; }, 1600);
}
