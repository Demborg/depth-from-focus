// Desktop viewer: pairs with the phone (QR + encrypted MQTT handshake + LAN WebRTC, from stopmotion),
// triggers a fast focus sweep, runs depth-from-focus on the GPU (WebGPU), and renders a point cloud levelled
// with the phone's orientation sensor.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RemoteLink } from "./net/link.js";
import { pairString, parsePairString } from "./net/signal.js";
import { unpackPoints, unpackResult, unpackAifJpeg } from "./net/pack.js";
import { laggedDiopters } from "./lag.js";
import { focalPx, makeLevelTransform, urlOpts, captureOrientation, buildCloudBuffers, composeBackgroundImage, frustumPositions, formatDist } from "./cloud.js";
import { createSplatRenderer } from "./splat.js";

const $ = (id) => document.getElementById(id);

function disposeObj(obj) {
  if (!obj) return;
  scene.remove(obj);
  obj.geometry?.dispose();
  if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
  else obj.material?.dispose();
}

const ui = {
  log(...a) { const s = a.map((x) => (typeof x === "string" ? x : JSON.stringify(x))).join(" "); $("log").textContent = (s + "\n" + $("log").textContent).slice(0, 4000); console.log("[viewer]", s); },
  status(text, cls = "") { $("status-text").textContent = text; $("status").className = "status " + cls; },
};
window.viewerLog = ui.log;

// ---------------------------------------------------------------- 3D scene
// Point colours are camera sRGB bytes: pass them straight through instead of colour-managing them.
THREE.ColorManagement.enabled = false;
const renderer = new THREE.WebGLRenderer({ canvas: $("gl"), antialias: true });
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.setPixelRatio(devicePixelRatio);
const scene = new THREE.Scene();
// Scene background follows the page theme (--scene-bg in site.css).
const sceneBg = () => { scene.background = new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue("--scene-bg").trim() || "#0f1115"); };
sceneBg();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", sceneBg);
const camera = new THREE.PerspectiveCamera(50, 1, 0.005, 50);
camera.position.set(0, 0.2, 0.6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 0.02;
let cloud = null, grid = null, phoneGizmo = null;
const splatRenderer = createSplatRenderer(renderer);
let renderMode = new URLSearchParams(location.search).get("render") === "dots" || !splatRenderer ? "dots" : "splats";

function resize() {
  const r = $("gl").getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
function renderFrame() {
  controls.update();
  measure.frame();
  if (renderMode === "splats" && splatRenderer && cloud?.visible) {
    splatRenderer.render(scene, camera, cloud);
  } else {
    renderer.render(scene, camera);
  }
}
renderer.setAnimationLoop(renderFrame);

// ---------------------------------------------------------------- capture state
// Depth runs in a module worker (web/dff-worker.js): frames are decoded off the main thread and
// processed as they arrive, so the page stays responsive and little work is left after the sweep.
const worker = new Worker(new URL("./dff-worker.js", import.meta.url), { type: "module" });
let capture = null; // { meta, result, colours }
let pending = null; // capture in progress (frames arriving over the wire)
let phoneOrientation = null; // from the phone's hello; frame 0 of each sweep carries a fresh one
let onWorker = () => {}, ingestSeq = 0;
worker.onmessage = ({ data }) => onWorker(data);
worker.onerror = (e) => ui.log("worker error:", e.message);

function newIngest({ lag = true, orientation = null, frames = 40 } = {}) {
  let chain = Promise.resolve(), tFinish = 0;
  const mySeq = ++ingestSeq;
  worker.postMessage({ type: "begin", opts: { frames, ...urlOpts() }, lag });
  startLive(orientation);
  const progress = new Promise((res, rej) => {
    onWorker = (m) => {
      if (m.type === "points") addLivePoints(m);
      if (m.type === "pushed") $("s-wasm").textContent = `frame ${m.n} · ${(live?.count ?? 0).toLocaleString()} points so far`;
      if (m.type === "result" && m.seq === mySeq) res(m);
      if (m.type === "error") { ui.log("worker:", m.message); ui.status(`Depth failed: ${m.message}`, "bad"); rej(new Error(m.message)); }
    };
  });
  return {
    // Decode in capture order (createImageBitmap runs off-thread) and hand the bitmap to the worker.
    add(i, blob, meta) {
      if (i === 0 && meta?.orientation && live) live.orientation = meta.orientation;
      chain = chain.then(async () => {
        const bitmap = await createImageBitmap(blob);
        worker.postMessage({ type: "frame", i, bitmap, meta }, [bitmap]);
      });
      return chain;
    },
    async finish(meta) {
      await chain;
      const t = meta.frames.every((f) => f.t_req_ms != null) && meta.params?.settle === 0;
      const dio = t ? laggedDiopters(meta.frames, undefined, meta.focus_cmds) : meta.frames.map((f) => 1 / f.focus_requested);
      tFinish = performance.now();
      worker.postMessage({ type: "finish", diopters: dio });
      const m = await progress;
      const waited = performance.now() - tFinish;
      const liveCount = live?.count ?? 0;
      stopLive();
      // Re-frame on the refined cloud unless the user has taken over the camera: the live framing
      // was based on the first points to arrive (the nearest surfaces), so it is off-centre.
      capture = { meta, result: m.result, colours: m.colours, framed: framedOnce && userMoved };
      const r = m.result, ori = captureOrientation(meta);
      $("s-sweep").textContent = `${meta.frames.length} frames · ${(meta.total_ms / 1000).toFixed(1)} s`;
      $("s-wasm").textContent = `+${(waited / 1000).toFixed(2)} s${t ? ", lag-corr." : ""}`;
      $("s-ori").textContent = ori ? ori.source.replace("Sensor", "") : "none";
      ui.log(`${liveCount.toLocaleString()} points streamed during the sweep, then refined`);
      ui.log(`depth ${r.w}x${r.h}: per-frame ${(r.pushMs / 1000).toFixed(1)} s in background, volume ${(r.finishMs / 1000).toFixed(2)} s, waited ${(waited / 1000).toFixed(2)} s after last frame`);
      syncDepthToggle(r);
      build();
      return { waited, r };
    },
  };
}

// ---------------------------------------------------------------- live points during a sweep
// Points arrive in batches as soon as each pixel's focus peak is behind the sweep (decided from
// raw curves); they are drawn into a preallocated buffer and replaced by the refined cloud at the end.
let live = null, framedOnce = false, userMoved = false;
controls.addEventListener("start", () => { userMoved = true; });

function startLive(orientation) {
  stopLive();
  measure.clear();
  if (cloud) cloud.visible = false;
  live = { orientation, count: 0 };
}

function stopLive() {
  disposeObj(live?.points);
  live = null;
  if (cloud) cloud.visible = true;
}

function addLivePoints(m) {
  if (!live) return;
  if (!live.points) {
    const n = m.w * m.h;
    live.pos = new Float32Array(n * 3);
    live.col = new Float32Array(n * 3);
    live.f = focalPx(m.w, m.h);
    live.cx = m.w / 2; live.cy = m.h / 2; live.w = m.w;
    const T = makeTransform({ orientation: live.orientation });
    live.M = [T(1, 0, 0), T(0, 1, 0), T(0, 0, 1)];
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(live.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("color", new THREE.BufferAttribute(live.col, 3).setUsage(THREE.DynamicDrawUsage));
    g.setDrawRange(0, 0);
    live.points = new THREE.Points(g, new THREE.PointsMaterial({ size: view.size, sizeAttenuation: false, vertexColors: true }));
    live.points.frustumCulled = false;
    scene.add(live.points);
    $("empty").hidden = true;
    disposeObj(phoneGizmo);
    phoneGizmo = frustum(T, live.f, m.w, m.h);
    scene.add(phoneGizmo);
  }
  const { pos, col, f, cx, cy, w, M: [c0, c1, c2] } = live;
  const start = live.count;
  let k = start;
  for (let i = 0; i < m.px.length; i++) {
    const z = m.z[i];
    if (!(z > 0 && z < 6)) continue;
    const p = m.px[i], x = p % w, y = (p - x) / w;
    const X = ((x + 0.5 - cx) / f) * z, Y = ((y + 0.5 - cy) / f) * z, o = k * 3;
    pos[o] = c0[0] * X + c1[0] * Y + c2[0] * z;
    pos[o + 1] = c0[1] * X + c1[1] * Y + c2[1] * z;
    pos[o + 2] = c0[2] * X + c1[2] * Y + c2[2] * z;
    col[o] = m.rgb[i * 3] / 255; col[o + 1] = m.rgb[i * 3 + 1] / 255; col[o + 2] = m.rgb[i * 3 + 2] / 255;
    k++;
  }
  live.count = k;
  const g = live.points.geometry;
  for (const name of ["position", "color"]) {
    const a = g.getAttribute(name);
    a.clearUpdateRanges?.();
    a.addUpdateRange(start * 3, (k - start) * 3);
    a.needsUpdate = true;
  }
  g.setDrawRange(0, k);
  // Frame the view on the first capture once there is enough to look at.
  if (!framedOnce && k > 4000) {
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < k; i++) { sx += pos[i * 3]; sy += pos[i * 3 + 1]; sz += pos[i * 3 + 2]; }
    controls.target.set(sx / k, sy / k, sz / k);
    camera.position.set(0.3, 0.22, 0.05); // just beside and above the phone, so depth reads
    framedOnce = true;
  }
}

// ---------------------------------------------------------------- geometry
const initLayers = new URLSearchParams(location.search).get("layers");
const view = { depth: "smooth", layers: ["both", "front", "back", "bg2d"].includes(initLayers) ? initLayers : "both", conf: 1.6, size: 2, level: true, edge: 0.02, blob: 0.002 };
const makeTransform = (meta) => makeLevelTransform(view.level ? captureOrientation(meta) : null);

function syncLayerToggle(r) {
  const hasL2 = !!(r?.diopter2 && r?.conf2 && r?.colours2);
  $("layer-toggle").hidden = !hasL2;
  if (!hasL2) view.layers = "front";
  document.querySelectorAll("[data-layer]").forEach((o) => {
    const on = o.dataset.layer === view.layers;
    o.setAttribute("aria-pressed", on);
    o.classList.toggle("outline", !on);
  });
}

function syncDepthToggle(r) {
  const distinct = !!(r?.diopter && r?.diopterSmooth && r.diopter !== r.diopterSmooth);
  $("depth-toggle").hidden = !distinct;
  if (!distinct) {
    view.depth = "smooth";
    document.querySelectorAll("[data-depth]").forEach((o) => {
      const on = o.dataset.depth === "smooth";
      o.setAttribute("aria-pressed", on);
      o.classList.toggle("outline", !on);
    });
  }
  syncLayerToggle(r);
}

let lastBuildMs = 0;

function drawBg2d(r, colours) {
  const cv = $("bg2d");
  const { w, h, rgb } = composeBackgroundImage(r, colours, view.conf);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let p = 0, i = 0, j = 0; p < w * h; p++, i += 3, j += 4) {
    d[j] = rgb[i]; d[j + 1] = rgb[i + 1]; d[j + 2] = rgb[i + 2]; d[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function build() {
  if (!capture) return;
  const tb = performance.now();
  $("empty").hidden = true;
  const { result: r, colours, meta } = capture;
  const isBg2d = view.layers === "bg2d" && !!(r.diopter2 && r.conf2);
  $("bg2d").hidden = !isBg2d;
  $("gl").hidden = isBg2d;
  if (isBg2d) {
    drawBg2d(r, colours);
    lastBuildMs = performance.now() - tb;
    return;
  }
  const d = view.depth === "smooth" ? r.diopterSmooth : r.diopter;
  const T = makeTransform(meta);
  const buf = buildCloudBuffers(r, d, colours, T, view);
  const { count: k, count2 = 0, f, pos, col, zs, px } = buf;
  disposeObj(cloud);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  if (splatRenderer) {
    g.setAttribute("aPx", new THREE.BufferAttribute(px, 2));
    splatRenderer.setCloud(g, buf);
    splatRenderer.setScale(view.size * 0.65);
  }
  const mat = new THREE.PointsMaterial({ size: view.size, sizeAttenuation: false, vertexColors: true });
  cloud = new THREE.Points(g, mat);
  scene.add(cloud);
  lastBuildMs = performance.now() - tb;
  $("s-pts").textContent = count2 > 0 ? `${k.toLocaleString()} (+${count2.toLocaleString()} L2)` : k.toLocaleString();
  // Percentiles from every 16th point: plenty for a range readout, and cheap at full res.
  const sample = (get) => { const a = new Float32Array(Math.ceil(k / 16)); for (let i = 0, j = 0; i < k; i += 16) a[j++] = get(i); return a.sort(); };
  const sorted = sample((i) => zs[i]);
  const q = (t) => sorted[Math.floor(t * (sorted.length - 1))] ?? 0;
  $("s-range").textContent = sorted.length ? `${(q(0.02) * 100).toFixed(0)}–${(q(0.98) * 100).toFixed(0)} cm` : "–";

  // Horizontal grid at the lowest dense level (the table when levelled), and the phone itself.
  const xs = sample((i) => pos[i * 3]), ys = sample((i) => pos[i * 3 + 1]), zsW = sample((i) => pos[i * 3 + 2]);
  const med = (a) => a[a.length >> 1] ?? 0;
  const floor = ys[Math.floor(0.03 * (ys.length - 1))] ?? -0.3;
  const cx = med(xs), cy = med(ys), cz = med(zsW);
  disposeObj(grid);
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  grid = new THREE.GridHelper(2, 40, dark ? 0x3a3f2a : 0xb9b3cc, dark ? 0x22252b : 0xdcd9e4);
  grid.position.set(cx, floor, cz);
  scene.add(grid);
  disposeObj(phoneGizmo);
  phoneGizmo = frustum(T, f, r.w, r.h);
  scene.add(phoneGizmo);

  if (!capture.framed) {
    framedOnce = true;
    const dist = Math.max(0.28, Math.hypot(cx, cy, cz));
    controls.target.set(cx, cy, cz);
    camera.position.set(dist * 0.45, dist * 0.30, dist * 0.10); // beside and above the phone, so depth reads
    capture.framed = true;
  }
}

function frustum(T, f, w, h) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(frustumPositions(T, f, w, h, 0.06), 3));
  const accent = matchMedia("(prefers-color-scheme: dark)").matches ? 0xe6e08a : 0x8a6fd1;
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: accent }));
}

// ---------------------------------------------------------------- controls
const bindRange = (id, out, fmt, fn) => { const el = $(id); const upd = () => { $(out).textContent = fmt(+el.value); fn(+el.value); }; el.addEventListener("input", upd); upd(); };
bindRange("r-near", "o-near", (v) => `${v} cm`, () => {});
bindRange("r-far", "o-far", (v) => `${v} cm`, () => {});
bindRange("r-conf", "o-conf", (v) => v.toFixed(2), (v) => { view.conf = v; build(); });
bindRange("r-edge", "o-edge", (v) => (v > 0 ? `${v.toFixed(1)}%` : "off"), (v) => { view.edge = v / 100; build(); });
bindRange("r-blob", "o-blob", (v) => (v > 0 ? `${v.toFixed(2)}%` : "off"), (v) => { view.blob = v / 100; build(); });
bindRange("r-size", "o-size", (v) => v.toFixed(2), (v) => {
  view.size = v;
  if (cloud) cloud.material.size = v;
  splatRenderer?.setScale(v * 0.65);
});
$("c-level").addEventListener("change", (e) => { view.level = e.target.checked; measure.clear(); if (capture) capture.framed = false; build(); });
document.querySelectorAll("[data-depth]").forEach((b) => b.addEventListener("click", () => {
  view.depth = b.dataset.depth;
  document.querySelectorAll("[data-depth]").forEach((o) => { o.setAttribute("aria-pressed", o === b); o.classList.toggle("outline", o !== b); });
  build();
}));
function setLayerMode(mode) {
  if (!["both", "front", "back", "bg2d"].includes(mode)) return;
  view.layers = mode;
  syncLayerToggle(capture?.result);
  build();
  renderFrame();
}
document.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => setLayerMode(b.dataset.layer)));
function syncRenderToggle() {
  document.querySelectorAll("[data-render]").forEach((o) => {
    const on = o.dataset.render === renderMode;
    o.setAttribute("aria-pressed", on);
    o.classList.toggle("outline", !on);
  });
}
function setRenderMode(mode) {
  renderMode = mode === "splats" && splatRenderer ? "splats" : "dots";
  syncRenderToggle();
  renderFrame();
}
if (!splatRenderer) $("render-toggle").hidden = true;
document.querySelectorAll("[data-render]").forEach((b) => b.addEventListener("click", () => setRenderMode(b.dataset.render)));
syncRenderToggle();

// ---------------------------------------------------------------- replay a stored stack (?stack=id)
async function replay(id) {
  ui.status(`Loading ${id}…`);
  const meta = await fetch(`stacks/${id}/meta.json`).then((r) => r.json());
  if (meta.fast) {
    const [depthBuf, aifBlob] = await Promise.all([
      fetch(`stacks/${id}/depth.bin`).then((r) => r.arrayBuffer()),
      fetch(`stacks/${id}/aif.jpg`).then((r) => r.blob()),
    ]);
    const [res, aif] = await Promise.all([unpackResult(depthBuf, meta.fast.compressed), unpackAifJpeg(aifBlob)]);
    capture = { meta, result: res, colours: aif.rgb, framed: false };
    const ori = captureOrientation(meta);
    $("s-sweep").textContent = `${meta.frames.length} frames · ${(meta.total_ms / 1000).toFixed(1)} s`;
    $("s-wasm").textContent = `phone +${((meta.fast.finishWallMs ?? meta.fast.finishMs ?? 0) / 1000).toFixed(2)} s`;
    $("s-ori").textContent = ori ? ori.source.replace("Sensor", "") : "none";
    syncDepthToggle(res);
    build();
    window.viewer.lastReplay = { r: res };
    ui.status(`Replaying ${id}`, "linked");
    return;
  }
  const blobs = await Promise.all(meta.frames.map((f) => fetch(`stacks/${id}/${f.file}`).then((r) => r.blob())));
  const lag = meta.frames.every((f) => f.t_req_ms != null) && meta.params?.settle === 0;
  const ingest = newIngest({ lag, orientation: captureOrientation(meta), frames: meta.frames.length });
  // ?realtime feeds frames at their original capture times, like a live sweep.
  const realtime = new URLSearchParams(location.search).has("realtime");
  const t0 = performance.now();
  for (const [i, b] of blobs.entries()) {
    if (realtime) await new Promise((r) => setTimeout(r, Math.max(0, meta.frames[i].t_ms - (performance.now() - t0))));
    ingest.add(i, b, meta.frames[i]);
  }
  window.viewer.lastReplay = await ingest.finish(meta);
  ui.status(`Replaying ${id}`, "linked");
}

// ---------------------------------------------------------------- saving sweeps (dev server)
// On localhost, ticking "Save raw frames" (or ?raw) switches paired sweeps into raw archival mode
// (60 full JPEGs + IMU telemetry written to data/stacks/<id>/ for replays and demo videos).
// Otherwise paired sweeps compute full-res depth on the phone and stream live preview points +
// the final depth map + one all-in-focus JPEG (~3x faster handheld capture, ~6x less bandwidth).
const SAVE = ["localhost", "127.0.0.1"].includes(location.hostname);
let wantRaw = SAVE && new URLSearchParams(location.search).has("raw");
let phoneFastDepth = false;
let incomingAif = null;
let saving = null; // { id, uploads }
if (SAVE && $("l-raw")) {
  $("l-raw").hidden = false;
  $("c-raw").checked = wantRaw;
  $("c-raw").addEventListener("change", (e) => {
    wantRaw = e.target.checked;
    if (link.wire?.open) link.wire.send({ type: "config", raw: wantRaw });
  });
}
function save(path, body, type) {
  if (!saving) return;
  saving.uploads.push(fetch(`/api/${path}`, { method: "POST", headers: { "Content-Type": type }, body })
    .then((r) => { if (!r.ok) throw new Error(`${path}: ${r.status}`); })
    .catch((e) => ui.log("save failed:", e.message)));
}

// ---------------------------------------------------------------- pairing
const link = new RemoteLink();
const LINK_TEXT = { starting: "Starting…", waiting: "Waiting for phone", connecting: "Linking…", linked: "Phone linked", error: "No pairing broker" };

function phoneUrl(pairing) {
  // When running the local dev server on localhost, point the QR code at the HTTPS Pages capture
  // page so the phone can scan wirelessly (and gets a secure context for camera + IMU sensors),
  // while WebRTC streams back directly over LAN.
  const u = new URL("capture.html", SAVE ? "https://demborg.se/depth-from-focus/" : location.href);
  u.hash = "pair=" + pairString(pairing);
  return u.href;
}

link.addEventListener("state", () => {
  ui.status(LINK_TEXT[link.state] ?? link.state, link.state === "linked" ? "linked" : link.state === "error" ? "bad" : "");
  $("pairbox").hidden = link.state === "linked" || !link.pairing;
  $("livebox").hidden = link.state !== "linked";
  $("b-sweep").disabled = link.state !== "linked";
});
link.addEventListener("track", (e) => { $("preview").srcObject = e.detail; $("preview").play().catch(() => {}); });
link.addEventListener("wire", (e) => {
  const wire = e.detail;
  wire.addEventListener("message", async ({ detail: m }) => {
    if (m.type === "hello") {
      phoneOrientation = m.orientation;
      phoneFastDepth = !!m.fastDepth;
      if (SAVE) wire.send({ type: "config", raw: wantRaw });
      ui.log("phone:", m.settings?.width + "x" + m.settings?.height, m.orientation?.source ?? "no orientation", phoneFastDepth ? "(on-phone depth)" : "(raw frames)");
    }
    if (m.type === "sweep-start") {
      if (m.orientation) phoneOrientation = m.orientation;
      const raw = m.raw ?? !phoneFastDepth;
      incomingAif = null;
      if (raw) {
        pending = newIngest({ lag: m.params?.settle === 0, orientation: phoneOrientation, frames: m.params?.n ?? 40 });
        saving = SAVE ? { id: m.id, uploads: [] } : null;
      } else {
        pending = null;
        saving = SAVE ? { id: m.id, uploads: [] } : null;
        startLive(phoneOrientation);
      }
      $("b-sweep").disabled = true;
      $("prog").value = 0;
      ui.status("Sweeping (from phone)…", "linked");
    }
    if (m.type === "progress") { $("prog").max = m.n; $("prog").value = m.k; }
    if (m.type === "points") {
      const pts = unpackPoints(await m.file.arrayBuffer());
      addLivePoints(pts);
      $("s-wasm").textContent = `${(live?.count ?? 0).toLocaleString()} live points`;
    }
    if (m.type === "aif") {
      save(`blob?stack=${saving?.id}&name=aif.jpg`, m.file, "image/jpeg");
      incomingAif = unpackAifJpeg(m.file);
    }
    if (m.type === "result") {
      ui.status("Unpacking depth…", "linked");
      const meta = m.meta;
      if (saving) {
        const s = saving;
        saving = null;
        const fastMeta = { ...meta, fast: { compressed: m.compressed, pushMs: m.pushMs, finishMs: m.finishMs, finishWallMs: m.finishWallMs, packMs: m.packMs } };
        s.uploads.push(fetch(`/api/blob?stack=${s.id}&name=depth.bin`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: m.file }));
        s.uploads.push(fetch(`/api/meta?stack=${s.id}`, { method: "POST", body: JSON.stringify(fastMeta) }));
        Promise.all(s.uploads).then(() => ui.log(`saved fast capture data/stacks/${s.id}`));
      }
      try {
        if (!incomingAif) throw new Error("missing all-in-focus image");
        const [res, aif] = await Promise.all([unpackResult(await m.file.arrayBuffer(), m.compressed), incomingAif]);
        const liveCount = live?.count ?? 0;
        stopLive();
        capture = { meta, result: res, colours: aif.rgb, framed: framedOnce && userMoved };
        const ori = captureOrientation(meta);
        $("s-sweep").textContent = `${meta.frames.length} frames · ${(meta.total_ms / 1000).toFixed(1)} s`;
        $("s-wasm").textContent = `phone +${((m.finishWallMs ?? m.finishMs ?? 0) / 1000).toFixed(2)} s`;
        $("s-ori").textContent = ori ? ori.source.replace("Sensor", "") : "none";
        ui.log(`${liveCount.toLocaleString()} live preview points, then refined ${res.w}x${res.h} (${(m.file.size / 1024).toFixed(0)} KB depth, ${m.packMs ?? 0} ms pack)`);
        if (meta.perf) ui.log("perf:", JSON.stringify(meta.perf));
        syncDepthToggle(res);
        build();
        ui.status("Phone linked", "linked");
      } catch (err) {
        stopLive();
        ui.log("unpack failed:", String(err));
        ui.status(`Unpack failed: ${err.message}`, "bad");
      } finally {
        incomingAif = null;
        $("b-sweep").disabled = false;
      }
    }
    if (m.type === "frame") {
      pending ??= newIngest({ lag: true, orientation: phoneOrientation, frames: 40 });
      pending.add(m.i, m.file, m.meta);
      save(`frame?stack=${saving?.id}&i=${m.i}`, m.file, "image/jpeg");
    }
    if (m.type === "meta") {
      const meta = m.meta ?? JSON.parse(await m.file.text());
      const ingest = pending;
      pending = null;
      if (saving) {
        const s = saving;
        saving = null;
        s.uploads.push(fetch(`/api/meta?stack=${s.id}`, { method: "POST", body: JSON.stringify(meta) }));
        Promise.all(s.uploads).then(() => ui.log(`saved data/stacks/${s.id} · demo: demo.html?stack=${s.id}`));
      }
      ui.status("Computing depth…", "linked");
      await new Promise((r) => setTimeout(r, 20));
      try {
        await ingest?.finish(meta);
        ui.status("Phone linked", "linked");
      } catch (err) {
        stopLive();
        ui.log("depth failed:", String(err));
      } finally {
        $("b-sweep").disabled = false;
      }
    }
    if (m.type === "error") { ui.log("phone error:", m.message); stopLive(); $("b-sweep").disabled = false; }
  });
});

$("b-sweep").addEventListener("click", () => {
  if (!link.wire) return;
  const near = +$("r-near").value / 100, far = +$("r-far").value / 100;
  // Sweep far -> near (lo > hi) at n=60 with sqrt-diopter spacing (denser in 0.6-2 D, crisp in 4-8 D).
  const lo = Math.max(near, far), hi = Math.min(near, far), n = 60, spacing = "sqrt";
  const raw = wantRaw || !phoneFastDepth;
  const id = new Date().toISOString().replace(/[:.]/g, "-");
  incomingAif = null;
  if (raw) {
    pending = newIngest({ lag: true, orientation: phoneOrientation, frames: n });
    saving = SAVE ? { id, uploads: [] } : null;
  } else {
    pending = null;
    saving = SAVE ? { id, uploads: [] } : null;
    startLive(phoneOrientation);
  }
  $("b-sweep").disabled = true;
  $("prog").value = 0;
  ui.status("Sweeping…", "linked");
  link.wire.send({ type: "sweep", params: { n, lo, hi, spacing, settle: 0, skip: 0, id, raw } });
});
// ---------------------------------------------------------------- measuring
// Click two points on the cloud to measure the straight-line distance between them (metres, in
// the levelled world frame, so the vertical component is height above/below). Picking is done in
// screen space: the nearest-to-camera point within a few pixels of the cursor.
const measure = (() => {
  const accent = () => (matchMedia("(prefers-color-scheme: dark)").matches ? 0xe6e08a : 0x8a6fd1);
  const segs = []; // { a, b, line, label }
  let on = false, first = null, firstDot = null, hover = null, hoverXY = null;
  const dotMat = () => new THREE.PointsMaterial({ size: 9, sizeAttenuation: false, color: accent(), depthTest: false, transparent: true });
  const dot = (v) => {
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute([v.x, v.y, v.z], 3));
    const d = new THREE.Points(g, dotMat()); d.renderOrder = 10; scene.add(d); return d;
  };
  hover = dot(new THREE.Vector3()); hover.visible = false; hover.material.opacity = 0.6;

  function activeCloud() {
    if (live?.points) return { pos: live.pos, n: live.count };
    if (cloud?.visible) { const a = cloud.geometry.getAttribute("position"); return { pos: a.array, n: a.count }; }
    return null;
  }

  function pick(clientX, clientY, radius = 7) {
    const c = activeCloud(); if (!c) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    const px = clientX - rect.left, py = clientY - rect.top, W = rect.width, H = rect.height;
    camera.updateMatrixWorld();
    const e = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const r2 = radius * radius, { pos, n } = c;
    let best = -1, bestW = Infinity;
    for (let i = 0; i < n; i++) {
      const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
      const w = e[3] * x + e[7] * y + e[11] * z + e[15];
      if (w <= 0 || w >= bestW) continue;
      const sx = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / w * 0.5 + 0.5) * W;
      const sy = (0.5 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / w * 0.5) * H;
      const dx = sx - px, dy = sy - py;
      if (dx * dx + dy * dy <= r2) { best = i; bestW = w; }
    }
    return best < 0 ? null : new THREE.Vector3(pos[best * 3], pos[best * 3 + 1], pos[best * 3 + 2]);
  }

  function addSeg(a, b) {
    const g = new THREE.BufferGeometry().setFromPoints([a, b]);
    const line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: accent(), depthTest: false, transparent: true }));
    line.renderOrder = 10; scene.add(line);
    const label = document.createElement("div"); label.className = "mlabel"; label.textContent = formatDist(a.distanceTo(b));
    $("labels").append(label);
    segs.push({ a, b, line, label, dots: [dot(a), dot(b)] });
    list();
  }
  function list() {
    $("m-list").innerHTML = segs.map(({ a, b }) => {
      const d = b.clone().sub(a), hz = Math.hypot(d.x, d.z);
      return `<li>${formatDist(a.distanceTo(b))} <span>· horiz ${formatDist(hz)} · vert ${formatDist(Math.abs(d.y))}</span></li>`;
    }).join("");
    $("b-mclear").disabled = !segs.length && !first;
  }
  function clearFirst() { disposeObj(firstDot); first = firstDot = null; }
  function clear() {
    clearFirst();
    for (const s of segs) { disposeObj(s.line); s.dots.forEach(disposeObj); s.label.remove(); }
    segs.length = 0; list();
  }
  function setOn(v) {
    on = v; if (!on) { clearFirst(); hover.visible = false; list(); }
    const b = $("b-measure"); b.setAttribute("aria-pressed", on); b.classList.toggle("outline", !on);
    document.querySelector("main.view").classList.toggle("measuring", on);
    $("hint-text").textContent = on ? "click two points to measure · drag still orbits · Esc to stop"
      : "drag to orbit · right-drag to pan · scroll to zoom · M to measure";
  }
  function click(x, y) {
    const p = pick(x, y); if (!p) return;
    if (!first) { first = p; firstDot = dot(p); list(); return; }
    const a = first; clearFirst(); addSeg(a, p);
  }
  // Labels follow their segment midpoints; the hover dot snaps to the point under the cursor.
  const v = new THREE.Vector3();
  function frame() {
    const rect = renderer.domElement.getBoundingClientRect();
    for (const s of segs) {
      v.copy(s.a).add(s.b).multiplyScalar(0.5).project(camera);
      const vis = v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2;
      s.label.hidden = !vis;
      if (vis) { s.label.style.left = `${(v.x * 0.5 + 0.5) * rect.width}px`; s.label.style.top = `${(0.5 - v.y * 0.5) * rect.height}px`; }
    }
    if (on && hoverXY) {
      const p = pick(hoverXY[0], hoverXY[1]); hoverXY = null;
      hover.visible = !!p;
      if (p) { hover.geometry.getAttribute("position").setXYZ(0, p.x, p.y, p.z); hover.geometry.getAttribute("position").needsUpdate = true; }
    }
  }

  const el = renderer.domElement;
  let down = null;
  el.addEventListener("pointerdown", (e) => { if (e.button === 0) down = [e.clientX, e.clientY]; });
  el.addEventListener("pointerup", (e) => {
    if (on && down && e.button === 0 && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) click(e.clientX, e.clientY);
    down = null;
  });
  el.addEventListener("pointermove", (e) => { if (on && e.buttons === 0) hoverXY = [e.clientX, e.clientY]; });
  el.addEventListener("pointerleave", () => { hover.visible = false; });
  $("b-measure").addEventListener("click", () => setOn(!on));
  $("b-mclear").addEventListener("click", clear);
  addEventListener("keydown", (e) => {
    if (e.target.closest?.("input, textarea")) return;
    if (e.key === "m" || e.key === "M") setOn(!on);
    else if (e.key === "Escape") { if (first) { clearFirst(); list(); } else setOn(false); }
  });
  return { clear, frame, get segments() { return segs.map(({ a, b }) => ({ a: a.toArray(), b: b.toArray(), d: a.distanceTo(b) })); }, pick, click, setOn };
})();
// Main-thread long tasks (>50 ms), for checking that depth work stays off the page.
const longTasks = [];
try { new PerformanceObserver((l) => longTasks.push(...l.getEntries().map((e) => Math.round(e.duration)))).observe({ type: "longtask" }); } catch {}
window.viewer = {
  longTasks, measure, sweep: () => $("b-sweep").click(), link, camera, controls, renderer, renderFrame,
  get capture() { return capture; }, get cloud() { return cloud; }, get buildMs() { return lastBuildMs; },
  get renderMode() { return renderMode; },
  setRenderMode,
  get layerMode() { return view.layers; },
  setLayerMode,
  get bgCanvas() { return $("bg2d"); },
};

const stackId = new URLSearchParams(location.search).get("stack");
if (stackId) {
  replay(stackId).catch((e) => ui.log("replay failed:", String(e)));
} else {
  link.start(parsePairString(sessionStorage.getItem("dff.pair"))).then((pairing) => {
    sessionStorage.setItem("dff.pair", pairString(pairing));
    const url = phoneUrl(pairing);
    const qr = qrcode(0, "M"); qr.addData(url); qr.make();
    $("qr").innerHTML = qr.createSvgTag({ cellSize: 4, margin: 0, scalable: true });
    $("pairurl").textContent = url;
    $("pairbox").hidden = false;
    window.viewer.phoneUrl = url;
  }).catch((e) => { ui.status(e.message, "bad"); });
}
