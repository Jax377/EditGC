// Flag individual edits for regeneration during review.
//
// Unlike bookmarks (localStorage, per-browser), regeneration flags are persisted
// SERVER-SIDE to runs/<run_id>/regen_flags.json via POST /api/regen_flag, so the
// generation CLI can retrigger them directly:
//   gconbench-generate --config <run>.yaml --regenerate-flagged runs/<run>/regen_flags.json
//
// Flags live on the shared `state` object (state.regenFlags: Set of pair_ids,
// state.regenRecords: {pair_id: record}) so sidebar.js can show markers without
// importing this module (no cycle).

import { state, currentCell, currentScene, selectScene, selectPreset } from "/static/viewer.js";
import { renderSidebar, renderMetadata } from "/static/sidebar.js";

export async function initRegen() {
  state.regenFlags = new Set();
  state.regenRecords = {};
  try {
    const resp = await fetch("/api/regen_flags");
    if (resp.ok) {
      const data = await resp.json();
      state.regenRecords = data.flags || {};
      state.regenFlags = new Set(Object.keys(state.regenRecords));
    }
  } catch (e) {
    console.warn("regen: failed to load flags", e);
  }
  document.getElementById("btn-regen-toggle")?.addEventListener("click", toggleRegenFlag);
  document.getElementById("btn-regen-clear")?.addEventListener("click", clearAllFlags);
  renderPanel();
}

export async function toggleRegenFlag() {
  const scene = currentScene();
  const cell = currentCell();
  if (!scene || !cell) return;
  if (!cell.pair_id) {
    flashTag("can't flag a failed cell (no pair_id)");
    return;
  }
  const meta = state.manifest.preset_meta || {};
  const record = {
    provider_id: cell.provider_id,
    preset_name: cell.preset_name,
    prompt_text: (meta[cell.preset_name] || {}).prompt_text || "",
    sample_idx: cell.sample_idx,
    scene_label: scene.scene_label,
    ts: Date.now(),
  };
  const out = await postFlag(cell.pair_id, "toggle", record);
  if (!out) return;
  if (out.flagged) {
    state.regenFlags.add(cell.pair_id);
    state.regenRecords[cell.pair_id] = record;
    flashTag("⚑ flagged for regeneration");
  } else {
    state.regenFlags.delete(cell.pair_id);
    delete state.regenRecords[cell.pair_id];
    flashTag("unflagged");
  }
  afterChange();
}

async function clearAllFlags() {
  const ids = [...state.regenFlags];
  if (ids.length === 0) return;
  if (!confirm(`Clear all ${ids.length} regeneration flag(s)?`)) return;
  for (const pid of ids) {
    const out = await postFlag(pid, "remove", null);
    if (out) {
      state.regenFlags.delete(pid);
      delete state.regenRecords[pid];
    }
  }
  afterChange();
}

async function postFlag(pairId, action, record) {
  try {
    const resp = await fetch("/api/regen_flag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pair_id: pairId, action, record: record || {} }),
    });
    if (!resp.ok) {
      flashTag("flag failed: " + resp.status);
      return null;
    }
    return await resp.json();
  } catch (e) {
    console.warn("regen: request failed", e);
    flashTag("flag request failed");
    return null;
  }
}

function afterChange() {
  renderPanel();
  renderSidebar();   // repaint per-cell flag markers
  renderMetadata();  // repaint the current-cell badge
}

function jumpTo(pairId) {
  for (let si = 0; si < state.manifest.scenes.length; si++) {
    const ci = state.manifest.scenes[si].cells.findIndex((c) => c.pair_id === pairId);
    if (ci >= 0) {
      selectScene(si);
      queueMicrotask(() => {
        const pi = state.filteredCells.findIndex((c) => c.pair_id === pairId);
        if (pi >= 0) selectPreset(pi);
      });
      return;
    }
  }
}

function renderPanel() {
  const count = document.getElementById("regen-count");
  const list = document.getElementById("regen-list");
  if (count) count.textContent = state.regenFlags.size;
  if (!list) return;
  list.innerHTML = "";
  for (const [pid, rec] of Object.entries(state.regenRecords)) {
    const li = document.createElement("li");
    li.className = "bookmark-item";
    li.innerHTML = `
      <div class="bm-line">${escapeText(rec.scene_label || "")} · ${escapeText(rec.preset_name || "")}</div>
      <div class="bm-meta">${escapeText(rec.provider_id || "")}</div>`;
    li.addEventListener("click", () => jumpTo(pid));
    li.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      postFlag(pid, "remove", null).then((out) => {
        if (out) {
          state.regenFlags.delete(pid);
          delete state.regenRecords[pid];
          afterChange();
        }
      });
    });
    list.appendChild(li);
  }
}

function flashTag(msg) {
  const tag = document.getElementById("viewport-tag");
  if (!tag) return;
  tag.textContent = msg;
  clearTimeout(flashTag._t);
  flashTag._t = setTimeout(() => { tag.textContent = ""; }, 1600);
}

function escapeText(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}
