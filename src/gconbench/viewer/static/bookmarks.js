// localStorage-backed bookmarks, scoped per run_id so they don't bleed across
// generation runs.

import { state, selectScene, selectPreset, currentCell, currentScene } from "/static/viewer.js";
import { setMode, currentMode } from "/static/modes.js";
import { requestRender } from "/static/viewport.js";

function storageKey() {
  return `gconbench:bookmarks:${state.manifest.run_id}`;
}

export function initBookmarks() {
  load();
  document.getElementById("btn-bm-add").addEventListener("click", addBookmark);
  document.getElementById("btn-bm-export").addEventListener("click", exportBookmarks);
}

export function addBookmark() {
  const scene = currentScene();
  const cell = currentCell();
  if (!scene || !cell) return;
  const bm = {
    ts: Date.now(),
    scene_item_id: scene.item_id,
    scene_label: scene.scene_label,
    preset_name: cell.preset_name,
    pair_id: cell.pair_id || null,
    mode: currentMode(),
    viewport: { ...state.viewport },
    slider_pct: state.sliderPct,
  };
  state.bookmarks ??= [];
  state.bookmarks.unshift(bm);
  persist();
  render();
}

function removeBookmark(idx) {
  state.bookmarks.splice(idx, 1);
  persist();
  render();
}

function persist() {
  try {
    localStorage.setItem(storageKey(), JSON.stringify(state.bookmarks));
  } catch (e) {
    console.warn("bookmarks: persist failed", e);
  }
}

function load() {
  try {
    const raw = localStorage.getItem(storageKey());
    state.bookmarks = raw ? JSON.parse(raw) : [];
  } catch (e) {
    state.bookmarks = [];
  }
  render();
}

function render() {
  const list = document.getElementById("bookmark-list");
  const count = document.getElementById("bm-count");
  list.innerHTML = "";
  count.textContent = state.bookmarks.length;
  state.bookmarks.forEach((bm, idx) => {
    const li = document.createElement("li");
    li.className = "bookmark-item";
    li.innerHTML = `
      <div class="bm-line">${escapeText(bm.scene_label)} · ${escapeText(bm.preset_name)}</div>
      <div class="bm-meta">${bm.mode} · z=${bm.viewport.zoom.toFixed(2)} · ${new Date(bm.ts).toLocaleString()}</div>
    `;
    li.addEventListener("click", () => restore(bm));
    li.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      if (confirm(`Delete bookmark "${bm.scene_label} · ${bm.preset_name}"?`)) {
        removeBookmark(idx);
      }
    });
    list.appendChild(li);
  });
}

function restore(bm) {
  const sceneIdx = state.manifest.scenes.findIndex((s) => s.item_id === bm.scene_item_id);
  if (sceneIdx < 0) {
    console.warn("bookmarks: scene no longer in manifest", bm.scene_item_id);
    return;
  }
  selectScene(sceneIdx);
  // Defer preset selection until filteredCells is rebuilt by selectScene.
  queueMicrotask(() => {
    // Prefer the exact pair (multi-provider runs hold several cells per
    // preset); fall back to preset name for bookmarks saved before pair_id
    // was recorded.
    let presetIdx = bm.pair_id
      ? state.filteredCells.findIndex((c) => c.pair_id === bm.pair_id)
      : -1;
    if (presetIdx < 0) {
      presetIdx = state.filteredCells.findIndex((c) => c.preset_name === bm.preset_name);
    }
    if (presetIdx >= 0) selectPreset(presetIdx);
    setMode(bm.mode);
    state.viewport = { ...bm.viewport };
    state.sliderPct = bm.slider_pct ?? 0.5;
    state.hasInteracted = true;
    document.getElementById("viewport-host").classList.add("has-interacted");
    requestRender();
  });
}

function exportBookmarks() {
  const blob = new Blob([JSON.stringify(state.bookmarks, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `bookmarks_${state.manifest.run_id}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function escapeText(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}
