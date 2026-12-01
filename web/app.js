// depth-from-focus capture page. Everything is exposed on window.dff so it can be
// driven remotely over Chrome DevTools Protocol (tools/cdp.mjs) as well as by buttons.
import { CameraLink } from "./net/link.js";
import { pairFromUrl } from "./net/signal.js";
import { packPoints, packResult, packAifJpeg } from "./net/pack.js";
import { laggedDiopters, PIXEL9_GRAB_LAG_MS } from "./lag.js";
import { urlOpts, captureOrientation } from "./cloud.js";
import { createPhone3D } from "./phone3d.js";

const out = document.getElementById("out");
if (new URLSearchParams(location.search).has("debug")) out.hidden = false;
const statusEl = document.getElementById("status");
const status = (t) => { statusEl.textContent = t; };
let lastDebugText = "";
statusEl.style.cursor = "pointer";
statusEl.title = "Tap to copy debug telemetry";
statusEl.addEventListener("click", async () => {
  if (!lastDebugText) return;
  const prev = statusEl.textContent;
  try {
    await navigator.clipboard.writeText(lastDebugText);
    status("copied debug!");
  } catch {
    out.hidden = false;
    status("see debug log");
  }
  setTimeout(() => { if (statusEl.textContent === "copied debug!") status(prev); }, 1400);
});
const video = document.getElementById("v");
const state = { stream: null, track: null };

function log(...args) {
  const msg = args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ");
  out.textContent = (msg + "\n" + out.textContent).slice(0, 8000);
  console.log("[dff]", msg);
}

async function post(path, body, type = "application/json") {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": type }, body });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
}

const remoteLog = (obj) => (["localhost", "127.0.0.1"].includes(location.hostname) ? post("/api/log", JSON.stringify(obj)).catch(() => {}) : undefined);

function nextFrame() {
  return new Promise((res) => video.requestVideoFrameCallback((now, meta) => res(meta)));
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The highlight canvas follows the stream's aspect (it turns with the screen).
function fitStage() {
  const s = state.track?.getSettings();
  if (!s?.width) return;
  const hl = document.getElementById("hl"), long = 240, short = 135;
  [hl.width, hl.height] = s.width > s.height ? [long, short] : [short, long];
}
screen.orientation?.addEventListener("change", () => setTimeout(fitStage, 300));


function statsMs(arr) {
  if (!arr.length) return { med: 0, min: 0, max: 0 };
  const s = [...arr].sort((a, b) => a - b);
  return { med: +s[s.length >> 1].toFixed(1), min: +s[0].toFixed(1), max: +s[s.length - 1].toFixed(1) };
}

async function measureFps(samples = 6) {
  const dts = [];
  let prev = await nextFrame(), prevT = performance.now();
  for (let i = 0; i < samples; i++) {
    const cur = await nextFrame(), curT = performance.now();
    const dt = (cur?.mediaTime != null && prev?.mediaTime != null && cur.mediaTime > prev.mediaTime)
      ? (cur.mediaTime - prev.mediaTime) * 1000 : curT - prevT;
    if (dt > 1 && dt < 500) dts.push(dt);
    prev = cur; prevT = curT;
  }
  const st = statsMs(dts);
  return { fps: st.med > 0 ? +(1000 / st.med).toFixed(1) : 0, ...st };
}

async function start({ width = 1920, height = 1080 } = {}) {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  const baseVideo = { facingMode: { exact: "environment" }, width: { ideal: width }, height: { ideal: height } };
  // Requesting min: 55 makes Android Camera2 pick the fixed [60, 60] AE FPS range instead of
  // variable [15, 60], holding 60 fps even in dim indoor light by bumping ISO instead of shutter.
  state.fpsConstraint = "min55";
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...baseVideo, frameRate: { min: 55, ideal: 60 } },
    });
  } catch {
    state.fpsConstraint = "ideal60";
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...baseVideo, frameRate: { ideal: 60 } },
    });
  }
  state.track = state.stream.getVideoTracks()[0];
  state.track.addEventListener("ended", () => { syncSweepBtn(); });
  video.srcObject = state.stream;
  await video.play();
  const fps = await measureFps(6);
  state.startFps = fps;
  const info = caps();
  log(`camera started ${info.settings.width}x${info.settings.height} @ ${fps.fps}fps (${state.fpsConstraint}, dt med=${fps.med} min=${fps.min} max=${fps.max}ms, set=${info.settings.frameRate}, exp=${((info.settings.exposureTime ?? 0) / 10).toFixed(1)}ms, iso=${info.settings.iso})`);
  fitStage();
  syncSweepBtn();
  status(`ready · ${Math.round(fps.fps)}fps`);
  lastDebugText = JSON.stringify({
    stage: "start", res: `${info.settings.width}x${info.settings.height}`, fpsConstraint: state.fpsConstraint,
    startFps: fps, capFps: info.capabilities.frameRate, setFps: info.settings.frameRate,
    expMs: +((info.settings.exposureTime ?? 0) / 10).toFixed(1), iso: info.settings.iso,
  });
  remoteLog({ kind: "caps", ...info, startFps: fps, fpsConstraint: state.fpsConstraint });
  return info;
}

function stopCamera() {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  state.track = null;
  video.pause();
  video.srcObject = null;
  syncSweepBtn();
}

function caps() {
  const t = state.track;
  return { label: t.label, capabilities: t.getCapabilities(), settings: t.getSettings() };
}

// Lock exposure + white balance at their current auto values so brightness doesn't drift mid-sweep.
// When maxExpMs > 0 (fast 60 fps sweeps), cap shutter time to <= maxExpMs and scale ISO up
// proportionally so indoor auto-exposure (e.g. 30 ms @ ISO 100) doesn't cap the sensor at 30 fps.
// Exposure and white balance are applied in separate constraint calls because Android Chrome
// reports colorTemperature = 0 in auto mode, which can reject a bundled manual-mode constraint.
async function lockAuto({ maxExpMs = 0 } = {}) {
  const c = state.track.getCapabilities();
  const s = state.track.getSettings();
  const clampStep = (v, r) => {
    const cl = Math.min(r.max, Math.max(r.min, v));
    return r.step ? Math.round((cl - r.min) / r.step) * r.step + r.min : cl;
  };
  if (c.exposureMode?.includes("manual")) {
    const exp = { exposureMode: "manual" };
    let targetExp = s.exposureTime, targetIso = s.iso;
    const maxExpUnits = maxExpMs * 10; // W3C exposureTime is in 100 us units
    if (maxExpMs > 0 && targetExp > maxExpUnits && targetIso && c.iso && c.exposureTime) {
      targetIso = clampStep(targetIso * (targetExp / maxExpUnits), c.iso);
      targetExp = clampStep(s.exposureTime * (s.iso / targetIso), c.exposureTime);
    } else {
      if (targetExp && c.exposureTime) targetExp = clampStep(targetExp, c.exposureTime);
      if (targetIso && c.iso) targetIso = clampStep(targetIso, c.iso);
    }
    if (targetExp && c.exposureTime) exp.exposureTime = targetExp;
    if (targetIso && c.iso) exp.iso = targetIso;
    try { await state.track.applyConstraints({ advanced: [exp] }); } catch (e) { log("lockAuto exp failed", String(e)); }
  }
  if (c.whiteBalanceMode?.includes("manual") && c.colorTemperature && s.colorTemperature >= c.colorTemperature.min && s.colorTemperature <= c.colorTemperature.max) {
    try {
      await state.track.applyConstraints({ advanced: [{ whiteBalanceMode: "manual", colorTemperature: clampStep(s.colorTemperature, c.colorTemperature) }] });
    } catch (e) {
      log("lockAuto wb failed", String(e));
    }
  }
  return { ...state.track.getSettings(), _origExp: s.exposureTime, _origIso: s.iso };
}

// Restore continuous AF/AE/AWB after a sweep so the viewfinder and subsequent sweeps adapt normally.
async function unlockAuto() {
  if (!state.track || state.track.readyState !== "live") return;
  const c = state.track.getCapabilities();
  for (const key of ["focusMode", "exposureMode", "whiteBalanceMode"]) {
    if (c[key]?.includes("continuous")) {
      try { await state.track.applyConstraints({ advanced: [{ [key]: "continuous" }] }); } catch {}
    }
  }
}

async function setFocus(d) {
  await state.track.applyConstraints({ advanced: [{ focusMode: "manual", focusDistance: d }] });
}

async function grab(canvas, quality) {
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.convertToBlob({ type: "image/jpeg", quality });
}

// Discrete sweep: for each focus distance, set, wait `settle` ms + `skip` fresh frames, grab.
// In-focus highlight during a sweep: a cheap focus measure (modified Laplacian, 5x5 box) on a
// 270x480 copy of each grabbed frame, compared with each pixel's best so far. Pixels at their
// sharpest glow green; pixels whose peak has clearly passed keep a faint teal tint.
function makeHighlighter(canvasEl) {
  const w = canvasEl.width, h = canvasEl.height, n = w * h;
  const src = new OffscreenCanvas(w, h);
  const sctx = src.getContext("2d", { willReadFrequently: true });
  const octx = canvasEl.getContext("2d");
  const out = octx.createImageData(w, h);
  const gray = new Float32Array(n), ml = new Float32Array(n), tmp = new Float32Array(n), m = new Float32Array(n);
  const best = new Float32Array(n);
  let frames = 0;
  octx.clearRect(0, 0, w, h);
  canvasEl.style.opacity = 1;
  const boxH = (a, b, r) => { for (let y = 0; y < h; y++) { let acc = 0; const o = y * w; for (let x = -r; x <= r; x++) acc += a[o + Math.min(w - 1, Math.max(0, x))]; for (let x = 0; x < w; x++) { b[o + x] = acc; acc += a[o + Math.min(w - 1, x + r + 1)] - a[o + Math.max(0, x - r)]; } } };
  const boxV = (a, b, r) => { for (let x = 0; x < w; x++) { let acc = 0; for (let y = -r; y <= r; y++) acc += a[Math.min(h - 1, Math.max(0, y)) * w + x]; for (let y = 0; y < h; y++) { b[y * w + x] = acc; acc += a[Math.min(h - 1, y + r + 1) * w + x] - a[Math.max(0, y - r) * w + x]; } } };
  return {
    frame(image) {
      sctx.drawImage(image, 0, 0, w, h);
      const d = sctx.getImageData(0, 0, w, h).data;
      for (let p = 0, i = 0; p < n; p++, i += 4) gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        const p = y * w + x, c = 2 * gray[p];
        ml[p] = Math.abs(c - gray[p - 1] - gray[p + 1]) + Math.abs(c - gray[p - w] - gray[p + w]);
      }
      boxH(ml, tmp, 2); boxV(tmp, m, 2);
      let mean = 0;
      for (let p = 0; p < n; p++) mean += m[p];
      mean /= n;
      const tex = 1.5 * mean; // ignore flat regions (sensor noise only)
      frames++;
      const o = out.data;
      for (let p = 0, i = 0; p < n; p++, i += 4) {
        const v = m[p];
        if (v > best[p]) best[p] = v;
        let a = 0, g = 0;
        if (frames > 1 && best[p] > tex) {
          if (v >= 0.88 * best[p]) { a = 150; g = 1; }      // at (or within 12% of) its sharpest
          else if (v < 0.6 * best[p]) { a = 45; g = 0; }    // peak has passed: captured
        }
        o[i] = g ? 60 : 40; o[i + 1] = g ? 255 : 190; o[i + 2] = g ? 120 : 200; o[i + 3] = a;
      }
      octx.putImageData(out, 0, 0);
    },
    done() { canvasEl.style.opacity = 0; },
  };
}

// Where sweep frames go: the dev server (python3 server.py, reached over adb reverse on
// localhost), a paired viewer over WebRTC, or nowhere (standalone demo: just the highlight).
const devServer = ["localhost", "127.0.0.1"].includes(location.hostname);
const serverSink = (id) => devServer
  ? {
      frame: (i, blob) => post(`/api/frame?stack=${id}&i=${i}`, blob, "image/jpeg"),
      meta: (obj) => post(`/api/meta?stack=${id}`, JSON.stringify(obj)),
    }
  : { frame: async () => {}, meta: async () => {} };

let sweeping = false, computing = false;

async function sweep({ n = 30, settle = 150, skip = 2, quality = 0.95, lo, hi, id, lock = true, spacing = "diopter", raw, sink, onProgress, onPoints, onResult } = {}) {
  if (sweeping || computing) throw new Error("sweep already in progress");
  if (!cameraLive()) await start();
  else if (video.paused) { await video.play(); await nextFrame(); }
  const c = state.track.getCapabilities();
  if (!c.focusDistance) throw new Error("no focusDistance capability");
  lo ??= c.focusDistance.min;
  hi ??= c.focusDistance.max;
  id ??= new Date().toISOString().replace(/[:.]/g, "-");
  // Raw mode encodes & uploads full JPEGs (for dev stack archival); fast mode grabs straight
  // from <video> at ~30 fps and lets the phone's WebGPU worker compute depth on raw frames.
  raw ??= devServer && !onResult;
  sink ??= raw ? serverSink(id) : null;
  view3d.hide();
  const fast60 = !raw && settle === 0 && skip === 0;
  const tail = !raw && settle === 0;
  const maxTail = fast60 ? 28 : (tail ? 14 : 0);
  const s0 = state.track.getSettings();
  let vW = video.videoWidth || s0.width, vH = video.videoHeight || s0.height;
  // Live CPU highlight does a ~18 ms GPU->CPU readback; skip it during 60 fps fast sweeps
  // (and when paired) so the main thread never stalls the 16.7 ms frame budget.
  const highlight = (!fast60 && (raw || !onPoints) && document.getElementById("hl")) ? makeHighlighter(document.getElementById("hl")) : null;
  sweeping = true;
  syncSweepBtn();
  let imuRec = null, local = null, metaObj = null;
  try {
    const canvas = raw ? new OffscreenCanvas(vW, vH) : null;
    const frames = [];
    const uploads = [];
    const t0 = performance.now();
    imuRec = raw ? recordImu(t0) : null;
    // Park at lo. On Android Chrome Camera2, switching exposureMode to "manual" forces
    // SENSOR_FRAME_DURATION to 33 ms (30 fps), whereas manual focusMode alone stays at 60 fps
    // and full 1080x1920. Measure live FPS right after setFocus(lo) (so a dark startup frame
    // doesn't stick us in 30 fps) and skip manual exposure whenever the stream is >= 45 fps.
    await setFocus(lo);
    let locked = null, lockedFps = null, expMode = "locked";
    if (fast60) {
      local = localDepth.begin(n + maxTail, { onPoints, early: !!onPoints, lag: true, width: vW, height: vH });
      await sleep(280);
      lockedFps = await measureFps(5);
      if (lock && lockedFps.fps < 45) {
        locked = await lockAuto({ maxExpMs: 15 });
        expMode = "locked30";
      } else {
        locked = state.track.getSettings();
        expMode = lockedFps.fps >= 45 ? "autoFor60" : "unlocked";
      }
    } else {
      local = localDepth.begin(n + maxTail, { onPoints, early: !!onPoints, lag: settle === 0, width: vW, height: vH });
      locked = lock ? await lockAuto() : null;
      await sleep(500);
    }
    const reqAtU = (u) => (spacing === "diopter" ? 1 / (1 / lo + (1 / hi - 1 / lo) * u) : lo + (hi - lo) * u);
    const reqAt = (idx) => reqAtU(Math.min(idx, n - 1) / Math.max(1, n - 1));
    let focusCmds = null;
    const tSweep0 = performance.now();
    if (fast60) {
      // Decoupled continuous sweep: grab every camera frame at native FPS (up to 60 fps) using
      // zero-copy VideoFrame while pacing applyConstraints(focusDistance) at ~30 Hz (32 ms/step)
      // so Camera2 never stalls mid-sweep while the VCM lens glides smoothly through focus.
      const frameMs = Math.min(40, Math.max(15, lockedFps?.med || 33.3));
      // Target ~50 sweep frames (+ ~18 tail = ~68 total) at 60 fps (~0.85 s sweep + 0.3 s tail),
      // keeping total frame count & Mali finishMs right in the 1.1 s sweet spot.
      const sweepFrames = frameMs < 22 ? Math.min(n, 50) : n;
      const sweepMs = Math.max(650, sweepFrames * frameMs);
      const maxFrames = n + maxTail + 12;
      focusCmds = [{ t_req_ms: tSweep0 - t0, focus_requested: lo, t_apply_ms: 0 }];
      let focusDone = false, tLastReq = Infinity;
      const driveFocus = (async () => {
        while (true) {
          const ta = performance.now();
          const u = Math.min(1, (ta - tSweep0) / sweepMs);
          const req = reqAtU(u);
          await setFocus(req);
          const tb = performance.now();
          focusCmds.push({ t_req_ms: ta - t0, focus_requested: req, t_apply_ms: tb - ta });
          if (u >= 1) { tLastReq = ta; break; }
          const dt = tb - ta;
          if (dt < 32) await sleep(32 - dt);
        }
        focusDone = true;
      })();
      let useVf = typeof VideoFrame === "function";
      for (let i = 0; i < maxFrames; i++) {
        const meta = await nextFrame();
        const now = performance.now();
        const isTail = focusDone;
        if (isTail && now - tLastReq >= PIXEL9_GRAB_LAG_MS + 50) break;
        const tGrab = now - t0;
        let frameObj = null;
        if (useVf) {
          try {
            const vf = new VideoFrame(video);
            if (vf.displayWidth === vW && vf.displayHeight === vH) frameObj = vf;
            else { vf.close(); useVf = false; }
          } catch { useVf = false; }
        }
        if (!frameObj) frameObj = await createImageBitmap(video);
        const st = state.track.getSettings();
        const lastCmd = focusCmds[focusCmds.length - 1];
        const f = {
          file: `${String(i).padStart(3, "0")}.jpg`,
          focus_requested: lastCmd.focus_requested,
          focus_reported: st.focusDistance,
          t_req_ms: lastCmd.t_req_ms,
          t_grab_ms: tGrab,
          orientation: i === 0 ? orientation.snapshot() : undefined,
          t_ms: performance.now() - t0,
          media_time: meta?.mediaTime,
          frame_ts: meta?.captureTime ?? meta?.presentationTime,
          expected_display_ts: meta?.expectedDisplayTime,
        };
        frames.push(f);
        local.frame(i, frameObj, f);
        const prog = focusDone ? n : Math.min(n, Math.round(((now - tSweep0) / sweepMs) * n));
        onProgress?.(prog, n);
        status(isTail ? "finishing…" : `sweeping ${Math.min(100, Math.round((prog / n) * 100))}%`);
      }
      await driveFocus;
    } else {
      const startFocus = (idx) => {
        const req = reqAt(idx), ta = performance.now();
        const p = setFocus(req).then(() => ({ req, ta, tb: performance.now() }));
        return { req, ta, p };
      };
      let tLastReq = 0;
      let pendingFocus = startFocus(0);
      for (let i = 0; i < n + maxTail; i++) {
        const isTail = i >= n;
        if (isTail && performance.now() - tLastReq >= PIXEL9_GRAB_LAG_MS + 50) break;
        let req, ta, tb;
        if (!isTail) {
          ({ req, ta, tb } = await pendingFocus.p);
          if (i === n - 1) tLastReq = ta;
        } else {
          req = hi; ta = tb = performance.now();
        }
        if (!isTail && settle > 0) await sleep(settle);
        let meta;
        for (let k = 0; k <= (isTail ? 0 : skip); k++) meta = await nextFrame();
        // Record arrival time immediately (before createImageBitmap / highlight / JPEG encode)
        // so per-frame CPU jitter never leaks into lens-lag relabelling.
        const tGrab = performance.now() - t0;
        let blob = null, bitmap;
        if (raw) {
          blob = await grab(canvas, quality);
          highlight?.frame(canvas);
          bitmap = await createImageBitmap(canvas);
        } else {
          bitmap = await createImageBitmap(video);
        }
        // Kick off the next focus step now so applyConstraints (~12 ms) overlaps highlight & worker post.
        if (i + 1 < n) pendingFocus = startFocus(i + 1);
        if (!raw && (i % 6) === 0) highlight?.frame(bitmap);
        const st = state.track.getSettings();
        const f = {
          file: `${String(i).padStart(3, "0")}.jpg`,
          focus_requested: req,
          focus_reported: st.focusDistance,
          t_req_ms: ta - t0,
          t_grab_ms: tGrab,
          orientation: i === 0 ? orientation.snapshot() : undefined,
          t_apply_ms: tb - ta,
          t_ms: performance.now() - t0,
          media_time: meta?.mediaTime,
          frame_ts: meta?.captureTime ?? meta?.presentationTime,
          expected_display_ts: meta?.expectedDisplayTime,
        };
        frames.push(f);
        if (raw && sink) uploads.push(sink.frame(i, blob, f));
        local.frame(i, bitmap, f);
        onProgress?.(Math.min(i + 1, n), n);
        status(isTail ? `finishing…` : `sweeping ${i + 1}/${n}`);
        log(`frame ${i + 1}/${n}${isTail ? " (tail)" : ""} req=${req.toFixed(3)} rep=${st.focusDistance}`);
      }
    }
    const sweepWallMs = performance.now() - tSweep0;
    const imu = imuRec ? imuRec.stop() : null;
    imuRec = null;
    if (uploads.length) await Promise.all(uploads);
    const dtMedia = [], dtGrab = [];
    for (let i = 1; i < frames.length; i++) {
      const a = frames[i - 1], b = frames[i];
      if (a.media_time != null && b.media_time != null) dtMedia.push((b.media_time - a.media_time) * 1000);
      if (a.t_grab_ms != null && b.t_grab_ms != null) dtGrab.push(b.t_grab_ms - a.t_grab_ms);
    }
    const dm = statsMs(dtMedia), dg = statsMs(dtGrab);
    const bigGaps = dtMedia.filter((v) => v > 25).sort((a, b) => b - a).slice(0, 6).map((v) => +v.toFixed(1));
    const applySt = statsMs((focusCmds ?? frames).map((x) => x.t_apply_ms).filter((v) => v > 0));
    const perf = {
      fpsConstraint: state.fpsConstraint,
      startFps: state.startFps?.fps ?? 0,
      lockedFps: lockedFps?.fps ?? 0,
      expMode,
      sweepFps: dm.med > 0 ? +(1000 / dm.med).toFixed(1) : 0,
      dtMedia: dm, dtGrab: dg, bigGaps,
      frames: frames.length,
      cmds: focusCmds ? focusCmds.length - 1 : frames.length,
      applyMs: applySt,
      sweepMs: Math.round(sweepWallMs),
      expMs: `${((locked?._origExp ?? 0) / 10).toFixed(1)}->${((locked?.exposureTime ?? 0) / 10).toFixed(1)}`,
      iso: `${locked?._origIso ?? 0}->${locked?.iso ?? 0}`,
      setFps: state.track.getSettings().frameRate,
    };
    metaObj = {
      id, width: vW, height: vH, params: { n, settle, skip, quality, lo, hi, spacing, raw, fast60 },
      t0_ms: t0, total_ms: performance.now() - t0, locked, caps: caps(), frames,
      ...(focusCmds ? { focus_cmds: focusCmds } : {}),
      perf,
      orientation: frames[0]?.orientation ?? orientation.snapshot(),
      ...(imu ? { imu } : {}),
    };
    if (raw && sink) await sink.meta(metaObj);
    log(`sweep ${perf.sweepFps}fps (dt=${dm.med}/${dm.min}/${dm.max}ms) n=${perf.frames} cmds=${perf.cmds}(apply=${applySt.med}ms) exp=${perf.expMs}ms iso=${perf.iso} sweep=${perf.sweepMs}ms`);
  } finally {
    imuRec?.stop();
    highlight?.done();
    sweeping = false;
    await unlockAuto();
    syncSweepBtn();
  }
  status("computing depth…");
  computing = true;
  syncSweepBtn();
  local.finish(metaObj)
    .then(async (r) => {
      if (metaObj.perf) {
        metaObj.perf.gpu = {
          res: `${r.result.w}x${r.result.h}`,
          pushMs: Math.round(r.pushMs),
          msPerFrame: +(r.pushMs / Math.max(1, metaObj.frames.length)).toFixed(1),
          finishMs: Math.round(r.finishWallMs),
        };
        const p = metaObj.perf;
        lastDebugText = JSON.stringify(p);
        window.dff.lastDebug = p;
        log("DEBUG:", lastDebugText);
      }
      showResult(r, metaObj);
      if (onResult) await onResult(r, metaObj);
    })
    .catch((e) => {
      log("depth failed", String(e));
      status(`depth failed: ${e.message}`);
      if (onResult && pairedWire?.open) pairedWire.send({ type: "error", message: String(e) });
    })
    .finally(() => {
      computing = false;
      syncSweepBtn();
    });
  return { id, total_ms: metaObj.total_ms, frames: metaObj.frames.length };
}

// On-device depth: the same WebGPU worker as the desktop viewer, fed each sweep frame as it is
// grabbed, so the per-frame work overlaps the sweep and the phone can show the result in 3D.
const localDepth = (() => {
  let worker = null, onMsg = () => {}, rejectPending = null, seq = 0;
  const get = () => {
    if (!worker) {
      worker = new Worker(new URL("./dff-worker.js", import.meta.url), { type: "module" });
      worker.onmessage = ({ data }) => onMsg(data);
      worker.onerror = (e) => log("worker error:", e.message);
    }
    return worker;
  };
  return {
    begin(frames = 40, { onPoints = null, early = false, lag = true, width = 0, height = 0 } = {}) {
      const w = get();
      rejectPending?.(new Error("superseded by new sweep"));
      rejectPending = null;
      let pushMs = 0;
      const mySeq = ++seq;
      w.postMessage({ type: "begin", opts: { frames, width, height, ...urlOpts() }, lag, early });
      const result = new Promise((res, rej) => {
        rejectPending = rej;
        onMsg = (m) => {
          if (m.type === "points") onPoints?.(m);
          if (m.type === "pushed") pushMs += m.ms;
          if (m.type === "result" && m.seq === mySeq) { rejectPending = null; res({ ...m, pushMs }); }
          if (m.type === "error") { rejectPending = null; rej(new Error(m.message)); }
        };
      });
      return {
        frame(i, bitmap, meta) { w.postMessage({ type: "frame", i, bitmap, meta }, [bitmap]); },
        // Lens-lag relabelling only for continuous (settle = 0) sweeps, as in the viewer.
        async finish(meta) {
          const lag = meta.params.settle === 0 && meta.frames.every((f) => f.t_req_ms != null);
          const t = performance.now();
          w.postMessage({ type: "finish", diopters: lag ? laggedDiopters(meta.frames, undefined, meta.focus_cmds) : meta.frames.map((f) => 1 / f.focus_requested) });
          const r = await result;
          const finishWallMs = performance.now() - t;
          log(`depth ${r.result.w}x${r.result.h}: ${(r.pushMs / 1000).toFixed(1)} s per-frame work, +${(finishWallMs / 1000).toFixed(2)} s after the sweep`);
          return { ...r, finishWallMs };
        },
      };
    },
  };
})();

const stage = document.getElementById("stage");
const view3d = createPhone3D(stage, { get q() { return orientation.q; } }, { labelsEl: document.getElementById("labels3d") });
let lastPointsText = "";
function updateHint3d() {
  const h = document.getElementById("hint3d");
  if (!view3d.visible) { h.hidden = true; return; }
  h.hidden = false;
  if (view3d.measuring) h.textContent = view3d.top ? "tap 2 points · drag handles · pan/pinch" : "tap 2 points · drag handles · orbit/pinch";
  else if (view3d.top) h.textContent = "drag to pan · pinch to zoom";
  else if (view3d.tilt) h.textContent = "tilt to look around · touch to orbit";
  else h.textContent = "drag to orbit · pinch to zoom · double-tap to reset";
}
function showResult({ result, colours }, meta) {
  // Release camera hardware while inspecting 3D standalone (frees ISP/GPU/battery);
  // when paired over WebRTC, keep the track alive for desktop preview and pause local <video>.
  if (!pairing && !pairedWire) stopCamera();
  else video.pause();
  const capOri = captureOrientation(meta);
  const { points } = view3d.show(result, colours, { screenAngle: capOri?.angle ?? 0, orientation: capOri });
  stage.classList.add("in3d");
  document.getElementById("legend").hidden = true;
  document.getElementById("bar3d").hidden = false;
  document.getElementById("bar").hidden = true;
  const fpsTag = meta?.perf?.sweepFps ? ` · ${Math.round(meta.perf.sweepFps)}fps` : "";
  lastPointsText = `${Math.round(points / 1000)}k pts${fpsTag}`;
  status(lastPointsText);
  updateHint3d();
  log(`3D view: ${points.toLocaleString()} points`);
}
function showCamera() {
  view3d.hide();
  stage.classList.remove("in3d");
  document.getElementById("legend").hidden = false;
  document.getElementById("bar3d").hidden = true;
  document.getElementById("bar").hidden = false;
  document.getElementById("hint3d").hidden = true;
  document.getElementById("b-mclear").hidden = true;
  if (!cameraLive()) {
    status("starting camera…");
    start().catch((e) => { syncSweepBtn(); status("tap to start camera"); log("ERR", String(e)); });
  } else {
    video.play().catch(() => {});
    setTimeout(fitStage);
    status("ready");
  }
}
const setPressed = (id, on) => {
  const b = document.getElementById(id);
  b.setAttribute("aria-pressed", on);
  b.classList.toggle("outline", !on);
};
view3d.onTilt = () => updateHint3d();
view3d.onTop = (on) => { setPressed("b-top", on); updateHint3d(); };
view3d.onSplats = (on) => { setPressed("b-splats", on); };
if (!view3d.splatsSupported) document.getElementById("b-splats").hidden = true;
else setPressed("b-splats", view3d.splats);
view3d.onMeasure = ({ on, count, pending, summary }) => {
  setPressed("b-measure", on);
  document.getElementById("b-mclear").hidden = count === 0 && !pending;
  if (summary) {
    status(summary.levelled ? `${summary.total} (↔${summary.horiz} ↕${summary.vert})` : summary.total);
  } else if (pending) {
    status("tap 2nd point");
  } else if (view3d.visible) {
    status(lastPointsText);
  }
  updateHint3d();
};
document.getElementById("b-camera").onclick = showCamera;

// Dev: run a stored stack (dev server /stacks/<id>) through the on-device depth and 3D view.
async function replay(id) {
  const meta = await fetch(`stacks/${id}/meta.json`).then((r) => r.json());
  const local = localDepth.begin(meta.frames.length, { lag: meta.params?.settle === 0 });
  for (const [i, f] of meta.frames.entries()) {
    const bitmap = await createImageBitmap(await fetch(`stacks/${id}/${f.file}`).then((r) => r.blob()));
    local.frame(i, bitmap, f);
  }
  showResult(await local.finish(meta), meta);
}
document.getElementById("b-top").onclick = () => view3d.setTop(!view3d.top);
document.getElementById("b-measure").onclick = () => view3d.setMeasure(!view3d.measuring);
document.getElementById("b-splats").onclick = () => view3d.setSplats(!view3d.splats);
document.getElementById("b-mclear").onclick = () => view3d.clearMeasure();

// Probe lens settling: jump between two focus values and record per-frame sharpness of a
// center crop, so we can see how many frames/ms the lens needs to settle.
async function settleProbe({ a, b, frames = 20, crop = 256 } = {}) {
  if (!state.track) await start();
  const c = state.track.getCapabilities().focusDistance;
  a ??= c.min;
  b ??= c.max;
  const s = state.track.getSettings();
  const cv = new OffscreenCanvas(crop, crop);
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  const sharp = () => {
    ctx.drawImage(video, (s.width - crop) / 2, (s.height - crop) / 2, crop, crop, 0, 0, crop, crop);
    const d = ctx.getImageData(0, 0, crop, crop).data;
    let acc = 0;
    for (let y = 1; y < crop - 1; y++)
      for (let x = 1; x < crop - 1; x++) {
        const i = (y * crop + x) * 4;
        const lap = 4 * d[i + 1] - d[i + 1 - 4] - d[i + 1 + 4] - d[i + 1 - crop * 4] - d[i + 1 + crop * 4];
        acc += lap * lap;
      }
    return acc / (crop * crop);
  };
  const result = {};
  for (const [from, to] of [[a, b], [b, a]]) {
    await setFocus(from);
    await sleep(800);
    const t0 = performance.now();
    await setFocus(to);
    const series = [];
    for (let k = 0; k < frames; k++) {
      const m = await nextFrame();
      series.push({ t: performance.now() - t0, media_time: m.mediaTime, sharp: sharp(), rep: state.track.getSettings().focusDistance });
    }
    result[`${from}->${to}`] = series;
  }
  remoteLog({ kind: "settle", result });
  return result;
}

// Phone orientation in world space. AbsoluteOrientationSensor gives a quaternion [x, y, z, w]
// rotating device coordinates (x right, y up, z out of the screen) into Earth coordinates
// (x east, y north, z up). Falls back to the deviceorientationabsolute event (Euler angles).
const orientation = {
  q: null, source: null, samples: 0, onReading: null,
  start() {
    try {
      const s = new AbsoluteOrientationSensor({ frequency: 60, referenceFrame: "device" });
      s.addEventListener("reading", () => {
        this.q = [...s.quaternion]; this.source = "AbsoluteOrientationSensor"; this.samples++;
        this.onReading?.(this.q, s.timestamp);
      });
      s.addEventListener("error", (e) => { log("orientation sensor:", e.error?.name); this.fallback(); });
      s.start();
    } catch (e) {
      this.fallback();
    }
  },
  fallback() {
    addEventListener("deviceorientationabsolute", (e) => {
      if (e.alpha == null) return;
      this.q = eulerToQuat(e.alpha, e.beta, e.gamma); this.source = "deviceorientationabsolute"; this.samples++;
      this.onReading?.(this.q, e.timeStamp);
    });
  },
  snapshot() { return this.q ? { quaternion: this.q, source: this.source, screen: screen.orientation?.type, angle: screen.orientation?.angle ?? 0 } : null; },
};

// High-rate IMU telemetry recorder (only active during a sweep; saved in meta.json for offline
// alignment/motion experiments without affecting the live depth pipeline).
function recordImu(t0) {
  const data = { t0_ms: t0, screenAngle: screen.orientation?.angle ?? 0, absOri: [], relOri: [], gyro: [], linAcc: [], acc: [], dm: [], errors: {} };
  const sensors = [];
  const add = (key, Ctor, opts, read) => {
    if (typeof Ctor !== "function") { data.errors[key] = "unsupported"; return; }
    try {
      const s = new Ctor(opts);
      s.addEventListener("reading", () => data[key].push([+(performance.now() - t0).toFixed(2), s.timestamp, ...read(s)]));
      s.addEventListener("error", (e) => { data.errors[key] = e.error?.name ?? String(e); });
      s.start();
      sensors.push(s);
    } catch (e) {
      data.errors[key] = e.name ?? String(e);
    }
  };
  add("relOri", window.RelativeOrientationSensor, { frequency: 60, referenceFrame: "device" }, (s) => [...s.quaternion]);
  add("gyro", window.Gyroscope, { frequency: 60, referenceFrame: "device" }, (s) => [s.x, s.y, s.z]);
  add("linAcc", window.LinearAccelerationSensor, { frequency: 60, referenceFrame: "device" }, (s) => [s.x, s.y, s.z]);
  add("acc", window.Accelerometer, { frequency: 60, referenceFrame: "device" }, (s) => [s.x, s.y, s.z]);
  const onDm = (e) => {
    const a = e.acceleration, g = e.accelerationIncludingGravity, r = e.rotationRate;
    data.dm.push([+(performance.now() - t0).toFixed(2), e.timeStamp, a?.x, a?.y, a?.z, g?.x, g?.y, g?.z, r?.alpha, r?.beta, r?.gamma]);
  };
  addEventListener("devicemotion", onDm);
  orientation.onReading = (q, ts) => data.absOri.push([+(performance.now() - t0).toFixed(2), ts, ...q]);
  return {
    stop() {
      orientation.onReading = null;
      removeEventListener("devicemotion", onDm);
      for (const s of sensors) { try { s.stop(); } catch {} }
      log(`imu: relOri=${data.relOri.length} absOri=${data.absOri.length} gyro=${data.gyro.length} linAcc=${data.linAcc.length} acc=${data.acc.length} dm=${data.dm.length}`);
      return data;
    },
  };
}

// W3C DeviceOrientation Z-X'-Y'' intrinsic angles (degrees) -> quaternion [x, y, z, w].
function eulerToQuat(alpha, beta, gamma) {
  const r = Math.PI / 180, [a, b, g] = [alpha * r / 2, beta * r / 2, gamma * r / 2];
  const [ca, sa, cb, sb, cg, sg] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(g), Math.sin(g)];
  return [
    cg * sb * ca - sg * cb * sa,
    sg * cb * ca + cg * sb * sa,
    cg * cb * sa + sg * sb * ca,
    cg * cb * ca - sg * sb * sa,
  ];
}
orientation.start();

// Paired mode: opened from the viewer's QR (#pair=...). Streams the live preview to the viewer
// and runs sweeps (triggered from either the viewer or the phone's Sweep button). By default the
// phone computes WebGPU depth directly on raw camera frames and streams live preview points +
// the final depth map + one all-in-focus JPEG; when `raw: true` (dev archival), it sends full
// sweep JPEGs + IMU telemetry instead.
let pairedWire = null, pairedWantRaw = false;
const pairedSink = (wire) => ({
  frame: async (i, blob, meta) => wire.send({ type: "frame", i, meta }, blob),
  meta: async (obj) => wire.send({ type: "meta" }, new Blob([JSON.stringify(obj)], { type: "application/json" })),
});
const pairedFastHooks = (wire) => ({
  onPoints(d) {
    if (!wire.open) return;
    const { count, blob } = packPoints(d);
    wire.send({ type: "points", w: d.w, h: d.h, count }, blob);
  },
  async onResult({ result, colours, pushMs, finishWallMs }, meta) {
    if (!wire.open) return;
    const t0 = performance.now();
    const [aifBlob, packed] = await Promise.all([
      packAifJpeg(colours, result.w, result.h),
      packResult(result),
    ]);
    const packMs = Math.round(performance.now() - t0);
    log(`wire send: aif ${(aifBlob.size / 1024).toFixed(0)} KB + depth ${(packed.blob.size / 1024).toFixed(0)} KB (${packMs} ms pack)`);
    wire.send({ type: "aif", w: result.w, h: result.h }, aifBlob);
    const { imu, ...wireMeta } = meta;
    wire.send(
      { type: "result", w: result.w, h: result.h, compressed: packed.compressed, meta: wireMeta, pushMs, finishMs: result.finishMs, finishWallMs, packMs },
      packed.blob
    );
  },
});
async function startPaired(pairing) {
  const info = await start();
  log("pairing with viewer…");
  const link = new CameraLink(pairing, state.stream);
  link.addEventListener("state", () => log("link:", link.state));
  link.addEventListener("wire", (e) => {
    const wire = (pairedWire = e.detail);
    const send = (m) => wire.send(m);
    send({ type: "hello", caps: info.capabilities, settings: info.settings, orientation: orientation.snapshot(), fastDepth: true });
    wire.addEventListener("message", async ({ detail: m }) => {
      if (m.type === "config") pairedWantRaw = !!m.raw;
      if (m.type === "sweep") {
        const raw = !!m.params?.raw;
        try {
          await sweep({
            ...m.params, raw,
            ...(raw ? { sink: pairedSink(wire) } : pairedFastHooks(wire)),
            onProgress: (k, n) => send({ type: "progress", k, n }),
          });
        } catch (err) {
          send({ type: "error", message: String(err) });
        }
      }
      if (m.type === "orientation") send({ type: "orientation", orientation: orientation.snapshot() });
    });
  });
  await link.start();
  window.dffLink = link;
}

window.dff = { start, caps, lockAuto, unlockAuto, setFocus, sweep, settleProbe, log, orientation, view3d, showCamera, replay };
const sweepBtn = document.getElementById("sweep");
const cameraLive = () => state.track?.readyState === "live";
function syncSweepBtn() {
  sweepBtn.textContent = cameraLive() ? "Sweep" : "Start camera";
  sweepBtn.disabled = sweeping || computing;
}
const pairing = pairFromUrl(location.href);
const replayId = new URLSearchParams(location.search).get("stack");
if (pairing) {
  startPaired(pairing).catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
} else if (replayId) {
  replay(replayId).catch((e) => log("replay failed", String(e)));
} else {
  start().catch((e) => { syncSweepBtn(); status("tap to start camera"); log("auto-start:", String(e)); });
}
// The same fast continuous sweep the viewer asks for (lens lag is corrected afterwards).
// When paired over WebRTC, tapping Sweep on the phone also streams live points + result to desktop.
sweepBtn.onclick = () => {
  if (sweeping || computing) return;
  if (!cameraLive()) return start().catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
  const params = { n: 60, lo: 0.12, hi: 1.6, settle: 0, skip: 0 };
  if (pairedWire?.open) {
    const wire = pairedWire;
    const raw = pairedWantRaw;
    const id = new Date().toISOString().replace(/[:.]/g, "-");
    wire.send({ type: "sweep-start", id, params: { ...params, raw }, orientation: orientation.snapshot(), raw });
    return sweep({
      ...params, id, raw,
      ...(raw ? { sink: pairedSink(wire) } : pairedFastHooks(wire)),
      onProgress: (k, n) => wire.send({ type: "progress", k, n }),
    }).catch((err) => { wire.send({ type: "error", message: String(err) }); log("ERR", String(err)); });
  }
  return sweep(params).catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
};
window.addEventListener("error", (e) => remoteLog({ kind: "error", msg: String(e.message) }));
remoteLog({ kind: "loaded", ua: navigator.userAgent });
