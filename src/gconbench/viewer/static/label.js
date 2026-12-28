// Label mode: blind hand audit of geometry changes (see label_server.py).
// The page knows only opaque item ids; images come from /api/label/img/<item>/a|b.
"use strict";

const TYPES = ["added", "removed", "duplicated", "moved", "reshaped"];
const TYPE_KEYS = { a: "added", r: "removed", d: "duplicated", m: "moved", s: "reshaped" };
const COLORS = {
  added: "#4fd1c5", removed: "#f6ad55", duplicated: "#b794f4",
  moved: "#63b3ed", reshaped: "#f687b3", null: "#ff7a7a",
};
const FLICKER_MS = 500;

const S = {
  set: "", queue: [], labels: {}, idx: 0,
  imgA: null, imgB: null, fw: 1, fh: 1,
  mode: "toggle", showB: false, flicker: null, slider: 0.5,
  view: { z: 1, cx: 0.5, cy: 0.5 },
  cur: null, sel: -1, drag: null,
  shownAt: 0, accum: 0, dirty: false,
};

const $ = (id) => document.getElementById(id);
const canvases = [$("c0"), $("c1")];

// ---------------------------------------------------------------- geometry

function layout(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) {
    cv.width = Math.round(r.width * dpr);
    cv.height = Math.round(r.height * dpr);
  }
  const fit = Math.min(r.width / S.fw, r.height / S.fh);
  const scale = fit * S.view.z;
  return {
    dpr, scale,
    ox: r.width / 2 - S.view.cx * S.fw * scale,
    oy: r.height / 2 - S.view.cy * S.fh * scale,
    w: r.width, h: r.height,
  };
}

// css px on canvas -> normalized frame coords
function toFrame(L, px, py) {
  return [(px - L.ox) / (L.scale * S.fw), (py - L.oy) / (L.scale * S.fh)];
}
function toCanvas(L, nx, ny) {
  return [L.ox + nx * S.fw * L.scale, L.oy + ny * S.fh * L.scale];
}
const clamp01 = (v) => Math.min(1, Math.max(0, v));

// ---------------------------------------------------------------- drawing

function drawImage(ctx, L, img) {
  ctx.drawImage(img, 0, 0, img.naturalWidth, img.naturalHeight,
    L.ox, L.oy, S.fw * L.scale, S.fh * L.scale);
}

function drawBoxes(ctx, L) {
  if (!S.cur) return;
  S.cur.boxes.forEach((b, i) => {
    const [x0, y0] = toCanvas(L, b.x0, b.y0);
    const [x1, y1] = toCanvas(L, b.x1, b.y1);
    ctx.save();
    ctx.strokeStyle = COLORS[b.type] || COLORS.null;
    ctx.lineWidth = i === S.sel ? 3 : 2;
    ctx.setLineDash(b.source === "suggested" && !b.edited ? [7, 5] : []);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.font = "12px system-ui";
    const tag = `${i + 1} ${b.type || "type?"}${b.unsure ? " ?" : ""}`;
    ctx.fillRect(x0, y0 - 16, ctx.measureText(tag).width + 8, 16);
    ctx.fillStyle = "#111";
    ctx.fillText(tag, x0 + 4, y0 - 4);
    if (i === S.sel) {
      for (const [cx, cy] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
        ctx.fillStyle = "#fff";
        ctx.fillRect(cx - 4, cy - 4, 8, 8);
      }
    }
    ctx.restore();
  });
  if (S.drag && S.drag.kind === "draw") {
    const [x0, y0] = toCanvas(L, S.drag.x0, S.drag.y0);
    const [x1, y1] = toCanvas(L, S.drag.x1, S.drag.y1);
    ctx.strokeStyle = "#fff";
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
  }
}

function render() {
  if (!S.imgA || !S.imgB) return;
  canvases.forEach((cv, k) => {
    if (k === 1 && S.mode !== "side") return;
    const L = layout(cv);
    const ctx = cv.getContext("2d");
    ctx.setTransform(L.dpr, 0, 0, L.dpr, 0, 0);
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, L.w, L.h);
    ctx.imageSmoothingQuality = "high";
    if (S.mode === "side") {
      drawImage(ctx, L, k === 0 ? S.imgA : S.imgB);
    } else if (S.mode === "toggle") {
      drawImage(ctx, L, S.showB ? S.imgB : S.imgA);
    } else {
      drawImage(ctx, L, S.imgA);
      const [sx] = toCanvas(L, S.slider, 0);
      ctx.save();
      ctx.beginPath();
      ctx.rect(sx, 0, L.w - sx, L.h);
      ctx.clip();
      drawImage(ctx, L, S.imgB);
      ctx.restore();
      ctx.fillStyle = "#fff";
      ctx.fillRect(sx - 1, 0, 2, L.h);
      ctx.fillRect(sx - 6, L.h / 2 - 14, 12, 28);
    }
    drawBoxes(ctx, L);
  });
  $("which").textContent = S.mode === "toggle" ? (S.showB ? "B" : "A") : "";
  $("tag0").textContent = S.mode === "side" ? "A" : S.mode === "slider" ? "A | B" : "";
}

// ---------------------------------------------------------------- panel

function renderPanel() {
  const c = S.cur;
  if (!c) return;
  document.querySelectorAll('#whole input').forEach((r) => { r.checked = r.value === c.whole; });
  $("content").checked = c.content_changed;
  $("broken").checked = c.broken;
  const ol = $("boxes");
  ol.innerHTML = "";
  c.boxes.forEach((b, i) => {
    const li = document.createElement("li");
    li.className = (i === S.sel ? "sel " : "") + (b.type ? "" : "untyped");
    li.style.borderLeftColor = COLORS[b.type] || COLORS.null;
    const src = b.source === "suggested" ? (b.edited ? "suggested, edited" : "suggested") : "drawn";
    li.innerHTML = `<div class="row"><b>${i + 1}</b><span class="src">${src}</span>
      <label><input type="checkbox" ${b.unsure ? "checked" : ""}> unsure</label>
      <button title="X">delete</button></div><div class="types"></div>`;
    const types = li.querySelector(".types");
    TYPES.forEach((t) => {
      const bt = document.createElement("button");
      bt.textContent = t;
      if (b.type === t) bt.classList.add("on");
      bt.onclick = (e) => { e.stopPropagation(); setType(i, t); };
      types.appendChild(bt);
    });
    li.querySelector("input").onchange = (e) => { b.unsure = e.target.checked; touch(b); };
    li.querySelector(".row button").onclick = (e) => { e.stopPropagation(); delBox(i); };
    li.onclick = () => { S.sel = i; renderAll(); };
    ol.appendChild(li);
  });
  $("box-hint").style.display = c.boxes.length ? "none" : "block";
  const done = Object.keys(S.labels).length;
  const secs = Object.values(S.labels).map((r) => r.secs).sort((a, b) => a - b);
  const med = secs.length ? secs[Math.floor(secs.length / 2)] : null;
  $("progress").textContent = `item ${Math.min(S.idx + 1, S.queue.length)} of ${S.queue.length}`
    + ` · ${done} labelled` + (med !== null ? ` · median ${med.toFixed(0)} s` : "");
  $("prev").disabled = S.idx === 0;
}

function renderAll() { render(); renderPanel(); }

function touch(b) { if (b) b.edited = true; S.dirty = true; renderAll(); }
function setType(i, t) { S.cur.boxes[i].type = t; touch(S.cur.boxes[i]); }
function delBox(i) {
  S.cur.boxes.splice(i, 1);
  S.sel = -1;
  S.dirty = true;
  renderAll();
}

function status(msg, err = false) {
  $("status").textContent = msg;
  $("status").className = err ? "err" : "";
}

// ---------------------------------------------------------------- items

function fromSuggestion(sug) {
  return {
    whole: sug && sug.whole ? sug.whole : null,
    boxes: (sug && sug.boxes ? sug.boxes : []).map((b) => ({
      x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1, type: b.type || null,
      unsure: false, source: "suggested", edited: false,
    })),
    content_changed: false,
    broken: false,
  };
}

function loadImage(src) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = () => rej(new Error("image failed: " + src));
    im.src = src;
  });
}

async function show(idx) {
  stopFlicker();
  S.idx = idx;
  S.sel = -1;
  S.view = { z: 1, cx: 0.5, cy: 0.5 };
  S.showB = false;
  S.dirty = false;
  document.body.classList.toggle("finished", idx >= S.queue.length);
  if (idx >= S.queue.length) {
    S.cur = null;
    status("");
    renderPanel();
    return;
  }
  const it = S.queue[idx];
  const saved = S.labels[it.item];
  S.cur = saved ? structuredClone(saved.label) : fromSuggestion(it.suggestion);
  status(saved ? "already labelled; saving again replaces it" : "");
  const id = encodeURIComponent(it.item);
  try {
    [S.imgA, S.imgB] = await Promise.all([
      loadImage(`/api/label/img/${id}/a`), loadImage(`/api/label/img/${id}/b`),
    ]);
  } catch (_) {
    return status("Images did not load: the label server is not reachable. Reload when it is back.", true);
  }
  S.fw = S.imgA.naturalWidth;
  S.fh = S.imgA.naturalHeight;
  S.accum = 0;
  S.shownAt = performance.now();
  renderAll();
  const nx = S.queue[idx + 1];
  if (nx) {
    const n = encodeURIComponent(nx.item);
    new Image().src = `/api/label/img/${n}/a`;
    new Image().src = `/api/label/img/${n}/b`;
  }
}

function elapsed() {
  return (S.accum + (document.hidden ? 0 : performance.now() - S.shownAt)) / 1000;
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) S.accum += performance.now() - S.shownAt;
  else S.shownAt = performance.now();
});

async function submit() {
  const c = S.cur;
  if (!c) return;
  if (!c.whole) return status("Pick the whole-picture answer first (Q, W, E).", true);
  const untyped = c.boxes.findIndex((b) => !b.type);
  if (untyped >= 0) {
    S.sel = untyped;
    renderAll();
    return status(`Box ${untyped + 1} has no type.`, true);
  }
  const label = {
    whole: c.whole,
    content_changed: c.content_changed,
    broken: c.broken,
    boxes: c.boxes.map((b) => ({
      x0: +clamp01(b.x0).toFixed(4), y0: +clamp01(b.y0).toFixed(4),
      x1: +clamp01(b.x1).toFixed(4), y1: +clamp01(b.y1).toFixed(4),
      type: b.type, unsure: !!b.unsure, source: b.source, edited: !!b.edited,
    })),
  };
  const item = S.queue[S.idx].item;
  const secs = elapsed();
  let r;
  try {
    r = await fetch("/api/label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ set: S.set, item, label, secs }),
    });
  } catch (_) {
    return status("Not saved: the label server is not reachable. This label is still on the page.", true);
  }
  if (!r.ok) return status("Not saved: " + (await r.text()), true);
  S.labels[item] = { item, label, secs };
  show(S.idx + 1);
}

// ---------------------------------------------------------------- view modes

function setMode(m) {
  stopFlicker();
  S.mode = m;
  document.body.classList.toggle("side", m === "side");
  document.querySelectorAll("#bar .modes button")
    .forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  try { localStorage.setItem("label_mode", m); } catch (_) { /* private window */ }
  requestAnimationFrame(render);
}
function stopFlicker() { if (S.flicker) { clearInterval(S.flicker); S.flicker = null; } }
function toggleFlicker() {
  if (S.flicker) return stopFlicker();
  if (S.mode !== "toggle") setMode("toggle");
  S.flicker = setInterval(() => { S.showB = !S.showB; render(); }, FLICKER_MS);
}

// ---------------------------------------------------------------- mouse

function hitBox(nx, ny) {
  const bs = S.cur ? S.cur.boxes : [];
  for (let i = bs.length - 1; i >= 0; i--) {
    const b = bs[i];
    if (nx >= b.x0 && nx <= b.x1 && ny >= b.y0 && ny <= b.y1) return i;
  }
  return -1;
}

function hitCorner(L, px, py) {
  if (S.sel < 0) return null;
  const b = S.cur.boxes[S.sel];
  const corners = { x0y0: [b.x0, b.y0], x1y0: [b.x1, b.y0], x0y1: [b.x0, b.y1], x1y1: [b.x1, b.y1] };
  for (const [k, [nx, ny]] of Object.entries(corners)) {
    const [cx, cy] = toCanvas(L, nx, ny);
    if (Math.abs(px - cx) <= 8 && Math.abs(py - cy) <= 8) return k;
  }
  return null;
}

canvases.forEach((cv) => {
  cv.addEventListener("contextmenu", (e) => e.preventDefault());
  cv.addEventListener("mousedown", (e) => {
    if (!S.cur) return;
    const L = layout(cv);
    const r = cv.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const [nx, ny] = toFrame(L, px, py);
    if (e.button === 2 || e.button === 1) {
      S.drag = { kind: "pan", px, py, cx: S.view.cx, cy: S.view.cy, L, cv };
      return;
    }
    if (S.mode === "slider") {
      const [sx] = toCanvas(L, S.slider, 0);
      if (Math.abs(px - sx) <= 8) { S.drag = { kind: "slider", L, cv }; return; }
    }
    const corner = hitCorner(L, px, py);
    if (corner) { S.drag = { kind: "resize", corner, L, cv }; return; }
    S.drag = { kind: "draw", x0: nx, y0: ny, x1: nx, y1: ny, px, py, L, cv };
  });
});

window.addEventListener("mousemove", (e) => {
  const d = S.drag;
  if (!d) return;
  const r = d.cv.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  const [nx, ny] = toFrame(d.L, px, py);
  if (d.kind === "pan") {
    S.view.cx = d.cx - (px - d.px) / (d.L.scale * S.fw);
    S.view.cy = d.cy - (py - d.py) / (d.L.scale * S.fh);
  } else if (d.kind === "slider") {
    S.slider = clamp01(nx);
  } else if (d.kind === "resize") {
    const b = S.cur.boxes[S.sel];
    if (d.corner.includes("x0")) b.x0 = clamp01(nx); else b.x1 = clamp01(nx);
    if (d.corner.includes("y0")) b.y0 = clamp01(ny); else b.y1 = clamp01(ny);
    b.edited = true;
    S.dirty = true;
  } else {
    d.x1 = nx;
    d.y1 = ny;
    d.moved = Math.hypot(px - d.px, py - d.py) > 4;
  }
  render();
});

window.addEventListener("mouseup", () => {
  const d = S.drag;
  S.drag = null;
  if (!d) return;
  if (d.kind === "resize") {
    const b = S.cur.boxes[S.sel];
    [b.x0, b.x1] = [Math.min(b.x0, b.x1), Math.max(b.x0, b.x1)];
    [b.y0, b.y1] = [Math.min(b.y0, b.y1), Math.max(b.y0, b.y1)];
    renderAll();
  } else if (d.kind === "draw") {
    if (!d.moved) {
      S.sel = hitBox(d.x0, d.y0);
    } else {
      const b = {
        x0: clamp01(Math.min(d.x0, d.x1)), y0: clamp01(Math.min(d.y0, d.y1)),
        x1: clamp01(Math.max(d.x0, d.x1)), y1: clamp01(Math.max(d.y0, d.y1)),
        type: null, unsure: false, source: "drawn", edited: true,
      };
      if (b.x1 - b.x0 > 0.004 && b.y1 - b.y0 > 0.004) {
        S.cur.boxes.push(b);
        S.sel = S.cur.boxes.length - 1;
        S.dirty = true;
        status("Pick a type: A added, R removed, D duplicated, M moved, S reshaped.");
      }
    }
    renderAll();
  } else {
    render();
  }
});

canvases.forEach((cv) => cv.addEventListener("wheel", (e) => {
  e.preventDefault();
  const L = layout(cv);
  const r = cv.getBoundingClientRect();
  const [nx, ny] = toFrame(L, e.clientX - r.left, e.clientY - r.top);
  const f = Math.exp(-e.deltaY * 0.0015);
  const z = Math.min(16, Math.max(1, S.view.z * f));
  const k = S.view.z / z;
  S.view.cx = nx + (S.view.cx - nx) * k;
  S.view.cy = ny + (S.view.cy - ny) * k;
  S.view.z = z;
  render();
}, { passive: false }));

// ---------------------------------------------------------------- keys + controls

window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || $("help").open) return;
  const k = e.key.toLowerCase();
  const c = S.cur;
  if (k === " ") { e.preventDefault(); stopFlicker(); if (S.mode !== "toggle") setMode("toggle"); S.showB = !S.showB; render(); return; }
  if (k === "enter") { e.preventDefault(); submit(); return; }
  if (k === "arrowleft") { if (S.idx > 0) show(S.idx - 1); return; }
  if (k === "arrowright") { if (S.idx < S.queue.length) show(S.idx + 1); return; }
  if (k === "1") return setMode("toggle");
  if (k === "2") return setMode("slider");
  if (k === "3") return setMode("side");
  if (k === "f") return toggleFlicker();
  if (k === "0") { S.view = { z: 1, cx: 0.5, cy: 0.5 }; render(); return; }
  if (k === "?") { $("help").showModal(); return; }
  if (!c) return;
  if (k === "q" || k === "w" || k === "e") {
    c.whole = { q: "unchanged", w: "moved", e: "unsure" }[k];
    S.dirty = true;
    return renderAll();
  }
  if (k === "c") { c.content_changed = !c.content_changed; S.dirty = true; return renderAll(); }
  if (k === "b") { c.broken = !c.broken; S.dirty = true; return renderAll(); }
  if (S.sel >= 0) {
    if (TYPE_KEYS[k]) { setType(S.sel, TYPE_KEYS[k]); status(""); return; }
    if (k === "u") { const b = c.boxes[S.sel]; b.unsure = !b.unsure; return touch(b); }
    if (k === "x" || k === "delete" || k === "backspace") { e.preventDefault(); return delBox(S.sel); }
  }
});

document.querySelectorAll("#whole input").forEach((r) => r.addEventListener("change", () => {
  S.cur.whole = r.value; S.dirty = true; renderAll();
}));
$("content").onchange = (e) => { S.cur.content_changed = e.target.checked; S.dirty = true; };
$("broken").onchange = (e) => { S.cur.broken = e.target.checked; S.dirty = true; };
$("submit").onclick = submit;
$("prev").onclick = () => { if (S.idx > 0) show(S.idx - 1); };
$("help-btn").onclick = () => $("help").showModal();
document.querySelectorAll("#bar .modes button").forEach((b) => { b.onclick = () => setMode(b.dataset.mode); });
window.addEventListener("resize", () => render());
// Keys drive the page: a focused button or checkbox would also eat Space and Enter.
document.addEventListener("click", (e) => {
  if (e.target.closest("button, input")) e.target.blur();
});

// ---------------------------------------------------------------- boot

(async function boot() {
  const [q, labels] = await Promise.all([
    fetch("/api/label/queue").then((r) => r.json()),
    fetch("/api/label/labels").then((r) => r.json()),
  ]);
  S.set = q.set;
  S.queue = q.items;
  S.labels = labels;
  let mode = "toggle";
  try { mode = localStorage.getItem("label_mode") || "toggle"; } catch (_) { /* private window */ }
  setMode(mode);
  // #item=N (the "item N of M" number) opens that item, e.g. to recheck a saved label.
  const fromHash = () => {
    const m = /item=(\d+)/.exec(location.hash);
    const n = m ? Number(m[1]) : 0;
    return n >= 1 && n <= S.queue.length ? n - 1 : -1;
  };
  window.addEventListener("hashchange", () => { const i = fromHash(); if (i >= 0) show(i); });
  const first = S.queue.findIndex((it) => !S.labels[it.item]);
  const jump = fromHash();
  await show(jump >= 0 ? jump : first < 0 ? S.queue.length : first);
})().catch((err) => status(String(err), true));
