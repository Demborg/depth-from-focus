// depth-from-focus capture page. Everything is exposed on window.dff so it can be
// driven remotely over Chrome DevTools Protocol (tools/cdp.mjs) as well as by buttons.
import { CameraLink } from "./net/link.js";
import { pairFromUrl } from "./net/signal.js";
import { packPoints, packResult, packAifJpeg } from "./net/pack.js";
import { laggedDiopters, autoGrabLagMs, PIXEL9_GRAB_LAG_MS, PIXEL9_GRAB_LAG_60_MS } from "./lag.js";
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

const urlParams = new URLSearchParams(location.search);
const remoteUpload = urlParams.has("upload");
const devServer = ["localhost", "127.0.0.1"].includes(location.hostname) || remoteUpload;
const remoteLog = (obj) => (devServer ? post("/api/log", JSON.stringify(obj)).catch(() => {}) : undefined);

function nextFrame() {
  return new Promise((res) => video.requestVideoFrameCallback((now, meta) => res(meta)));
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The highlight canvas follows the stream's aspect (it turns with the screen).
function fitStage() {
  const s = state.track?.getSettings();
  if (!s?.width) return;
  const hl = document.getElementById("hl"), long = 240;
  const short = Math.max(1, Math.round(long * Math.min(s.width, s.height) / Math.max(s.width, s.height)));
  [hl.width, hl.height] = s.width > s.height ? [long, short] : [short, long];
}
screen.orientation?.addEventListener("change", () => setTimeout(fitStage, 300));


function statsMs(arr) {
  if (!arr.length) return { med: 0, min: 0, max: 0 };
  const s = [...arr].sort((a, b) => a - b);
  return { med: +s[s.length >> 1].toFixed(1), min: +s[0].toFixed(1), max: +s[s.length - 1].toFixed(1) };
}

// Measure live video cadence over `samples` intervals via requestVideoFrameCallback.
async function measureFps(samples = 5) {
  const dts = [];
  let prev = await nextFrame();
  let tPrev = performance.now();
  for (let i = 0; i < samples; i++) {
    const cur = await nextFrame();
    const tCur = performance.now();
    const dm = prev?.mediaTime != null && cur?.mediaTime != null ? (cur.mediaTime - prev.mediaTime) * 1000 : 0;
    dts.push(dm > 1 ? dm : tCur - tPrev);
    prev = cur; tPrev = tCur;
  }
  const st = statsMs(dts);
  return { fps: st.med > 0 ? +(1000 / st.med).toFixed(1) : 0, ...st };
}

// Lightweight 32x32 mean-luma probe called ONLY outside the frame loop (before & after a sweep)
// to measure true scene brightness drift during unlocked-exposure sweeps without stalling rVFC.
let lumaCanvas = null, lumaCtx = null;
function sampleVideoLuma() {
  if (!video.videoWidth || !video.videoHeight) return null;
  lumaCanvas ??= new OffscreenCanvas(32, 32);
  lumaCtx ??= lumaCanvas.getContext("2d", { willReadFrequently: true });
  lumaCtx.drawImage(video, 0, 0, 32, 32);
  const d = lumaCtx.getImageData(0, 0, 32, 32).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return +(sum / (1024 * 255)).toFixed(4);
}

let starting = null;
async function start({ width, height, fps } = {}) {
  if (starting) return starting;
  starting = (async () => {
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    const wantW = width ?? (urlParams.has("w") ? +urlParams.get("w") : 1920);
    const wantH = height ?? (urlParams.has("h") ? +urlParams.get("h") : 1440);
    const wantFps = fps ?? (urlParams.has("fps") ? +urlParams.get("fps") : 60);
    const baseVideo = {
      facingMode: { exact: "environment" },
      width: { ideal: wantW },
      height: { ideal: wantH },
      aspectRatio: { ideal: wantW / wantH },
    };
    // Requesting min: 55 makes Android Camera2 pick the fixed [60, 60] AE FPS range instead of
    // variable [15, 60], holding 60 fps indoors by bumping ISO rather than extending shutter.
    const attempts = wantFps >= 55
      ? [
          ["min55", { ...baseVideo, frameRate: { min: 55, ideal: 60 } }],
          ["ideal60", { ...baseVideo, frameRate: { ideal: 60 } }],
          ["default", baseVideo],
        ]
      : [
          [`ideal${wantFps}`, { ...baseVideo, frameRate: { ideal: wantFps } }],
          ["default", baseVideo],
        ];
    let stream = null, lastErr = null;
    for (const [tag, vConstraints] of attempts) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: vConstraints });
        state.fpsConstraint = tag;
        break;
      } catch (e) { lastErr = e; }
    }
    if (!stream) throw lastErr ?? new Error("getUserMedia failed");
    // If the tab went into the background while getUserMedia was pending, release immediately.
    if (document.hidden && !pairing && !pairedWire) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error("tab hidden");
    }
    state.stream = stream;
    state.track = stream.getVideoTracks()[0];
    state.track.addEventListener("ended", () => { syncSweepBtn(); });
    video.srcObject = stream;
    await video.play();
    localDepth.warm();
    state.startFps = await measureFps(5);
    const info = caps();
    log(`camera started ${info.settings.width}x${info.settings.height} @ ${state.startFps.fps}fps (${state.fpsConstraint}, set=${info.settings.frameRate ?? "?"}, exp=${((info.settings.exposureTime ?? 0) / 10).toFixed(1)}ms, iso=${info.settings.iso})`);
    fitStage();
    syncSweepBtn();
    status(`ready · ${Math.round(state.startFps.fps)}fps`);
    lastDebugText = JSON.stringify({
      stage: "start", res: `${info.settings.width}x${info.settings.height}`,
      fpsConstraint: state.fpsConstraint, startFps: state.startFps,
      setFps: info.settings.frameRate,
      expMs: +((info.settings.exposureTime ?? 0) / 10).toFixed(1), iso: info.settings.iso,
    });
    remoteLog({ kind: "caps", ...info, fpsConstraint: state.fpsConstraint, startFps: state.startFps });
    return info;
  })();
  try {
    return await starting;
  } finally {
    starting = null;
  }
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
// localhost or ?upload=1 over an authenticated tunnel), a paired viewer over WebRTC, or nowhere.
const serverSink = (id) => {
  if (!devServer) return { frame: async () => {}, meta: async () => {} };
  let sent = 0, total = 0;
  return {
    frame: (i, blob) => {
      total++;
      return post(`/api/frame?stack=${id}&i=${i}`, blob, "image/jpeg").then(() => {
        sent++;
        if (remoteUpload && !sweeping) status(`uploading ${sent}/${total}…`);
      });
    },
    meta: (obj) => post(`/api/meta?stack=${id}`, JSON.stringify(obj)),
  };
};

// Map normalised sweep progress u in [0, 1] to focus distance (m) under uniform diopter,
// sqrt-diopter (denser in 0.5-2 D, coarser in 4-8 D), log-diopter (constant dz/z), or distance.
function focusAt(lo, hi, u, spacing = "diopter") {
  const d0 = 1 / lo, d1 = 1 / hi;
  if (spacing === "sqrt") {
    const s0 = Math.sqrt(d0), s1 = Math.sqrt(d1);
    const s = s0 + (s1 - s0) * u;
    return 1 / (s * s);
  }
  if (spacing === "logd") return 1 / (d0 * Math.pow(d1 / d0, u));
  if (spacing === "diopter") return 1 / (d0 + (d1 - d0) * u);
  return lo + (hi - lo) * u;
}

let sweeping = false, computing = false;

async function sweep({ n = 30, settle = 150, skip = 2, quality = 0.95, lo, hi, id, lock = "auto", spacing = "diopter", lagMs, raw, sink, onProgress, onPoints, onResult } = {}) {
  if (sweeping || computing) throw new Error("sweep already in progress");
  if (!cameraLive()) await start();
  else if (video.paused) { await video.play(); await nextFrame(); }
  const c = state.track.getCapabilities();
  if (!c.focusDistance) throw new Error("no focusDistance capability");
  lo ??= c.focusDistance.min;
  hi ??= c.focusDistance.max;
  id ??= new Date().toISOString().replace(/[:.]/g, "-");
  // Raw mode encodes & uploads full JPEGs (for dev stack archival); fast mode grabs straight
  // from <video> at native 60 fps (unlocked AE) or 30 fps (locked AE) into the WebGPU worker.
  raw ??= devServer && !onResult;
  sink ??= raw ? serverSink(id) : null;
  view3d.hide();
  const fast = !raw && settle === 0 && skip === 0;
  const skipLead = fast && !onPoints;
  const maxTail = (!raw && settle === 0) ? 14 : 0;
  const maxAlloc = fast ? n + 24 : n + maxTail;
  const s0 = state.track.getSettings();
  let vW = video.videoWidth || s0.width, vH = video.videoHeight || s0.height;
  // Live CPU highlight does a GPU->CPU readback; skip it during fast sweeps (and when paired)
  // so the main thread never stalls the frame cadence.
  const highlight = (!fast && (raw || !onPoints) && document.getElementById("hl")) ? makeHighlighter(document.getElementById("hl")) : null;
  sweeping = true;
  syncSweepBtn();
  let imuRec = null, local = null, metaObj = null, finishP = null;
  let driverP = null, aborted = false;
  try {
    const canvas = raw ? new OffscreenCanvas(vW, vH) : null;
    const frames = [];
    const uploads = [];
    const t0 = performance.now();
    imuRec = raw ? recordImu(t0) : null;
    local = localDepth.begin(maxAlloc, { onPoints, early: !!onPoints, lag: settle === 0, width: vW, height: vH });
    // Park at lo and decide exposure mode. On Pixel 9 Android Camera2, exposureMode: "manual"
    // forces SENSOR_FRAME_DURATION to 33.3 ms (30 fps cap), whereas manual focusMode with
    // continuous AE stays locked at 60 fps 1080p (Weber ML drifts <3 mD per +-5% AE shift).
    // Overlap settle (~240 ms) with live FPS measurement so 60 fps stays unlocked and 30 fps
    // locks manual exposure cleanly.
    const tPark0 = performance.now();
    await setFocus(lo);
    let locked = null, lockedFps = null, expMode = "locked";
    if (fast && (lock === "auto" || lock === false)) {
      const preWait = 200 - (performance.now() - tPark0);
      if (preWait > 0) await sleep(preWait);
      await nextFrame(); // flush any focusMode:manual Camera2 stall before measuring live FPS
      lockedFps = await measureFps(4);
      if (lock === false || lockedFps.fps >= 45) {
        const sNow = state.track.getSettings();
        locked = { ...sNow, _origExp: sNow.exposureTime, _origIso: sNow.iso };
        expMode = lockedFps.fps >= 45 ? "auto60" : "unlocked";
      } else {
        locked = await lockAuto({ maxExpMs: 30 });
        expMode = "locked30";
        await nextFrame();
      }
    } else {
      locked = lock ? await lockAuto({ maxExpMs: fast ? 30 : 0 }) : null;
      expMode = lock ? "locked30" : "unlocked";
      const remPark = 280 - (performance.now() - tPark0);
      if (remPark > 0) await sleep(remPark);
      if (fast) await nextFrame();
    }
    const parkWallMs = Math.round(performance.now() - tPark0);
    const useDecoupled = fast && (lockedFps?.fps ?? 0) >= 45;
    const frameMs = useDecoupled ? Math.min(22, Math.max(15, lockedFps.med || 16.67)) : 33.3;
    const explicitLagMs = lagMs ?? (urlParams.has("lag") ? +urlParams.get("lag") : null);
    // Conservative lead/tail bounds during capture; exact lag is resolved from recorded media_time
    // cadence after the sweep so mid-sweep 60/50/30 fps AE shifts never mis-label or clip the tail.
    const leadLagMs = explicitLagMs ?? (useDecoupled ? PIXEL9_GRAB_LAG_60_MS : PIXEL9_GRAB_LAG_MS);
    const tailLagMs = explicitLagMs ?? PIXEL9_GRAB_LAG_MS;
    const reqAt = (idx) => focusAt(lo, hi, Math.min(idx, n - 1) / Math.max(1, n - 1), spacing);
    const lumaBefore = sampleVideoLuma();
    const tSweep0 = performance.now();
    const tRamp0 = tSweep0 - t0;
    let skippedLead = 0;
    let focusCmds = null;

    if (useDecoupled) {
      // Decoupled 60 fps continuous sweep: grab every 16.7 ms camera frame via rVFC without
      // awaiting applyConstraints, while an async driver paces focusDistance at ~50 Hz so ~11 ms
      // Camera2 constraint calls never drop frames while the VCM glides smoothly through focus.
      const sweepTargetMs = Math.max(250, (n - 1) * frameMs);
      focusCmds = [{ t_req_ms: Math.max(0, tRamp0 - frameMs), focus_requested: lo, t_apply_ms: 0 }];
      let focusDone = false, tLastReq = Infinity, focusErr = null;
      driverP = (async () => {
        try {
          const stepMs = 20;
          const nCmds = Math.max(2, Math.round(sweepTargetMs / stepMs));
          for (let ci = 1; ci <= nCmds; ci++) {
            if (aborted) break;
            const wait = tSweep0 + (ci / nCmds) * sweepTargetMs - performance.now();
            if (wait > 1) await sleep(wait);
            if (aborted) break;
            const u = ci === nCmds ? 1 : Math.min(1, (performance.now() - tSweep0) / sweepTargetMs);
            const req = focusAt(lo, hi, u, spacing);
            const ta = performance.now();
            await setFocus(req);
            const tb = performance.now();
            focusCmds.push({ t_req_ms: ta - t0, focus_requested: req, t_apply_ms: tb - ta });
            if (ci === nCmds) tLastReq = ta;
          }
        } catch (e) {
          focusErr = e;
        } finally {
          focusDone = true;
          if (!Number.isFinite(tLastReq)) tLastReq = performance.now();
        }
      })();

      const leadLeadWindow = 2.5 * frameMs;
      const maxIter = maxAlloc + Math.ceil((tailLagMs + 120) / frameMs);
      for (let it = 0; it < maxIter; it++) {
        const meta = await nextFrame();
        const now = performance.now();
        const tGrab = now - t0;
        const isTail = focusDone;
        if (skipLead && !isTail && tGrab - leadLagMs < tRamp0 - leadLeadWindow) {
          skippedLead++;
          const prog = Math.min(n, Math.round(((now - tSweep0) / sweepTargetMs) * n));
          onProgress?.(prog, n);
          status(`sweeping ${Math.min(100, Math.round((prog / n) * 100))}%`);
          continue;
        }
        if (frames.length >= maxAlloc) break;
        const frameObj = await createImageBitmap(video);
        const fi = frames.length;
        const st = state.track.getSettings();
        const lastCmd = focusCmds[focusCmds.length - 1];
        const f = {
          file: `${String(fi).padStart(3, "0")}.jpg`,
          focus_requested: lastCmd.focus_requested,
          focus_reported: st.focusDistance,
          exp_ms: st.exposureTime != null ? +(st.exposureTime / 10).toFixed(2) : undefined,
          iso: st.iso,
          t_req_ms: lastCmd.t_req_ms,
          t_grab_ms: tGrab,
          orientation: fi === 0 ? orientation.snapshot() : undefined,
          t_apply_ms: lastCmd.t_apply_ms,
          t_ms: performance.now() - t0,
          media_time: meta?.mediaTime,
          frame_ts: meta?.captureTime ?? meta?.presentationTime,
          expected_display_ts: meta?.expectedDisplayTime,
        };
        frames.push(f);
        local.frame(fi, frameObj, f);
        const prog = isTail ? n : Math.min(n, Math.round(((now - tSweep0) / sweepTargetMs) * n));
        onProgress?.(prog, n);
        status(isTail ? "finishing…" : `sweeping ${Math.min(100, Math.round((prog / n) * 100))}%`);
        if (isTail && tGrab - (tLastReq - t0) >= tailLagMs + 25) break;
      }
      aborted = true;
      await driverP;
      driverP = null;
      if (focusErr) throw focusErr;
    } else {
      const startFocus = (idx) => {
        const req = reqAt(idx), ta = performance.now();
        const p = setFocus(req).then(() => ({ req, ta, tb: performance.now() }));
        return { req, ta, p };
      };
      // In standalone fast mode (skipLead) the lens is already parked at lo and focus_cmds holds the
      // full timeline, so start the ramp at step 1 instead of spending a frame re-requesting lo.
      // Keep step 0 in paired early-point mode so dff-worker's streamDecided(metas) sees lo at i=0.
      const firstCmd = skipLead && n > 1 ? 1 : 0;
      focusCmds = fast ? (firstCmd ? [{ t_req_ms: Math.max(0, tRamp0 - frameMs), focus_requested: lo, t_apply_ms: 0 }] : []) : null;
      let tLastReq = 0;
      let pendingFocus = startFocus(firstCmd);
      const totalSteps = (n - firstCmd) + maxTail;
      for (let step = 0; step < totalSteps; step++) {
        const cmdIdx = firstCmd + step;
        const isTail = cmdIdx >= n;
        if (isTail && tLastReq > 0 && frames.length > 0 && performance.now() - tLastReq >= tailLagMs + 20) break;
        // In fast continuous mode, arm requestVideoFrameCallback BEFORE awaiting pendingFocus.p so
        // an occasional >33 ms applyConstraints spike never misses the next 30 fps frame boundary.
        const fastFrameP = fast ? nextFrame().then((meta) => ({ meta, tGrab: performance.now() - t0 })) : null;
        let req, ta, tb;
        if (!isTail) {
          ({ req, ta, tb } = await pendingFocus.p);
          focusCmds?.push({ t_req_ms: ta - t0, focus_requested: req, t_apply_ms: tb - ta });
          if (cmdIdx === n - 1) tLastReq = ta;
        } else {
          req = hi; ta = tb = performance.now();
        }
        let meta, tGrab;
        if (fastFrameP) {
          ({ meta, tGrab } = await fastFrameP);
        } else {
          if (!isTail && settle > 0) await sleep(settle);
          for (let k = 0; k <= (isTail ? 0 : skip); k++) meta = await nextFrame();
          // Record arrival time immediately (before frame grab / JPEG encode) so per-frame CPU
          // jitter never leaks into lens-lag relabelling.
          tGrab = performance.now() - t0;
        }
        // Kick off the next focus step immediately so applyConstraints (~9-12 ms) overlaps
        // createImageBitmap and worker GPU push.
        if (cmdIdx + 1 < n) pendingFocus = startFocus(cmdIdx + 1);
        // Skip duplicate frames arriving while the lens is still parked at lo (inside the
        // Camera2+VCM lag window), keeping two clean anchor frames right before the ramp moves
        // so far (~1 m) targets never clip against frame 0.
        if (skipLead && !isTail && tGrab - leadLagMs < tRamp0 - 100) {
          skippedLead++;
          onProgress?.(Math.min(cmdIdx + 1, n), n);
          status(`sweeping ${Math.min(100, Math.round(((cmdIdx + 1) / n) * 100))}%`);
          continue;
        }
        if (frames.length >= maxAlloc) break;
        let blob = null, frameObj = null;
        if (raw) {
          blob = await grab(canvas, quality);
          highlight?.frame(canvas);
          frameObj = await createImageBitmap(canvas);
        } else {
          // createImageBitmap detaches from the camera SurfaceTexture immediately (unlike
          // new VideoFrame(video), which pins Camera2's 4-slot BufferQueue while Mali wakes up
          // and stalls frame i=4 by 100-132 ms). The worker still uses importExternalTexture.
          frameObj = await createImageBitmap(video);
        }
        const fi = frames.length;
        if (!raw && highlight && (fi % 6) === 0) highlight.frame(frameObj);
        const st = state.track.getSettings();
        const f = {
          file: `${String(fi).padStart(3, "0")}.jpg`,
          focus_requested: req,
          focus_reported: st.focusDistance,
          exp_ms: st.exposureTime != null ? +(st.exposureTime / 10).toFixed(2) : undefined,
          iso: st.iso,
          t_req_ms: ta - t0,
          t_grab_ms: tGrab,
          orientation: fi === 0 ? orientation.snapshot() : undefined,
          t_apply_ms: tb - ta,
          t_ms: performance.now() - t0,
          media_time: meta?.mediaTime,
          frame_ts: meta?.captureTime ?? meta?.presentationTime,
          expected_display_ts: meta?.expectedDisplayTime,
        };
        frames.push(f);
        if (raw && sink) uploads.push(sink.frame(fi, blob, f));
        local.frame(fi, frameObj, f);
        onProgress?.(Math.min(cmdIdx + 1, n), n);
        status(isTail ? "finishing…" : `sweeping ${Math.min(100, Math.round(((cmdIdx + 1) / n) * 100))}%`);
        if (!fast) log(`frame ${fi + 1}/${n}${isTail ? " (tail)" : ""} req=${req.toFixed(3)} rep=${st.focusDistance}`);
        if (isTail && tLastReq > 0 && tGrab - (tLastReq - t0) >= tailLagMs + 20) break;
      }
    }
    const sweepWallMs = performance.now() - tSweep0;
    const lumaAfter = sampleVideoLuma();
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
    const dropThreshMs = +(frameMs * 1.35).toFixed(1);
    const drops = dtMedia.filter((v) => v > dropThreshMs).length;
    const applySt = statsMs((focusCmds ?? frames).map((x) => x.t_apply_ms).filter((v) => v > 0));
    const exps = frames.map((f) => f.exp_ms).filter((v) => v != null && v > 0);
    const isos = frames.map((f) => f.iso).filter((v) => v != null && v > 0);
    const evs = frames.map((f) => (f.exp_ms && f.iso ? f.exp_ms * f.iso : 0)).filter((v) => v > 0);
    const expDriftPct = evs.length >= 2 ? +(((Math.max(...evs) - Math.min(...evs)) / evs[0]) * 100).toFixed(1) : 0;
    const lumaDriftPct = lumaBefore && lumaAfter ? +(((lumaAfter - lumaBefore) / lumaBefore) * 100).toFixed(1) : 0;
    const finalLagMs = explicitLagMs ?? autoGrabLagMs(frames);
    const perf = {
      fpsConstraint: state.fpsConstraint,
      startFps: state.startFps?.fps ?? 0,
      lockedFps: lockedFps?.fps ?? 0,
      expMode, spacing, lagMs: finalLagMs,
      sweepFps: dm.med > 0 ? +(1000 / dm.med).toFixed(1) : 0,
      dtMedia: dm, dtGrab: dg, drops, dropThreshMs,
      frames: frames.length, cmds: focusCmds ? focusCmds.length : frames.length,
      skippedLead, parkMs: parkWallMs,
      applyMs: applySt,
      sweepMs: Math.round(sweepWallMs),
      expMs: exps.length ? `${exps[0]}->${exps[exps.length - 1]}` : `${((locked?._origExp ?? 0) / 10).toFixed(1)}->${((locked?.exposureTime ?? 0) / 10).toFixed(1)}`,
      iso: isos.length ? `${isos[0]}->${isos[isos.length - 1]}` : `${locked?._origIso ?? 0}->${locked?.iso ?? 0}`,
      expDriftPct, lumaBefore, lumaAfter, lumaDriftPct,
    };
    metaObj = {
      id, width: vW, height: vH, params: { n, settle, skip, quality, lo, hi, spacing, lock, lagMs: finalLagMs, raw, fast },
      t0_ms: t0, total_ms: performance.now() - t0, locked, caps: caps(), frames,
      ...(focusCmds ? { focus_cmds: focusCmds } : {}),
      perf,
      orientation: frames[0]?.orientation ?? orientation.snapshot(),
      ...(imu ? { imu } : {}),
    };
    if (raw && sink) await sink.meta(metaObj);
    // Start WebGPU finish immediately before releasing/unlocking the camera so Mali doesn't wait
    // on sequential Camera2 applyConstraints calls.
    finishP = local.finish(metaObj);
    log(`sweep ${perf.sweepFps}fps [${expMode}/${spacing}] (dt=${dm.med}/${dm.min}/${dm.max}ms, drops=${drops}) n=${perf.frames} skip=${skippedLead} park=${parkWallMs}ms apply=${applySt.med}ms exp=${perf.expMs}ms iso=${perf.iso} drift=${expDriftPct}%/L=${lumaDriftPct}% sweep=${perf.sweepMs}ms`);
  } finally {
    aborted = true;
    if (driverP) { try { await driverP; } catch {} }
    imuRec?.stop();
    highlight?.done();
    sweeping = false;
    // Standalone mode stops the camera immediately so ISP/DMA & battery are freed while Mali
    // runs finish(); paired mode (or aborted sweeps) restores continuous AF/AE asynchronously.
    if (finishP && !pairing && !pairedWire) stopCamera();
    else unlockAuto();
    syncSweepBtn();
  }
  status("computing depth…");
  computing = true;
  syncSweepBtn();
  finishP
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
      // Kick off paired WebRTC packing (off-thread JPEG + deflate) before building the local
      // 3D WebGL scene so both overlap instead of stalling desktop delivery behind view3d.show().
      const sendP = onResult ? onResult(r, metaObj) : null;
      showResult(r, metaObj);
      if (sendP) await sendP;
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
    warm() {
      if (worker) return;
      const w = get();
      seq++;
      w.postMessage({ type: "begin", opts: {} });
    },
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
          w.postMessage({ type: "finish", diopters: lag ? laggedDiopters(meta.frames, meta.params.lagMs, meta.focus_cmds) : meta.frames.map((f) => 1 / f.focus_requested) });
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
      const st = state.track.getSettings();
      series.push({
        t: performance.now() - t0, media_time: m.mediaTime, sharp: sharp(),
        rep: st.focusDistance, exp_ms: st.exposureTime != null ? +(st.exposureTime / 10).toFixed(2) : undefined, iso: st.iso,
      });
    }
    result[`${from}->${to}`] = series;
  }
  remoteLog({ kind: "settle", fps: state.startFps, fpsConstraint: state.fpsConstraint, result });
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
    // Stream the AIF JPEG over WebRTC as soon as libjpeg finishes instead of waiting for deflate.
    const aifP = packAifJpeg(colours, result.w, result.h).then((aifBlob) => {
      if (wire.open) wire.send({ type: "aif", w: result.w, h: result.h }, aifBlob);
      return aifBlob;
    });
    const [aifBlob, packed] = await Promise.all([aifP, packResult(result)]);
    const packMs = Math.round(performance.now() - t0);
    log(`wire send: aif ${(aifBlob.size / 1024).toFixed(0)} KB + depth ${(packed.blob.size / 1024).toFixed(0)} KB (${packMs} ms pack)`);
    if (!wire.open) return;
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

window.dff = { start, caps, measureFps, focusAt, lockAuto, unlockAuto, setFocus, sweep, settleProbe, log, orientation, view3d, showCamera, replay };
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
} else if (!document.hidden) {
  start().catch((e) => { syncSweepBtn(); status("tap to start camera"); log("auto-start:", String(e)); });
}
// Release the camera when backgrounded so other tabs/apps aren't blocked from opening Camera 0,
// and reopen cleanly when returning to the live camera view.
document.addEventListener("visibilitychange", () => {
  if (pairing || pairedWire || replayId) return;
  if (document.hidden) {
    if (!sweeping && !computing && cameraLive()) stopCamera();
  } else if (!view3d.visible && !cameraLive()) {
    start().catch((e) => { syncSweepBtn(); status("tap to start camera"); log("resume:", String(e)); });
  }
});
// Optional remote-upload mode (?upload=1): lets a phone over a tunnel upload fast depth+AIF
// results (~1.5 MB), optional raw full stacks (~15 MB), and 1-tap settle+timing probes to server.py.
let uploadRaw = urlParams.has("raw");
let uploadDoneP = Promise.resolve();
async function uploadFastResult({ result, colours }, metaObj) {
  status("uploading result…");
  const id = metaObj.id;
  const hasL2 = !!(result.diopter2 && result.conf2 && result.bgColours);
  const [aifBlob, packed, bgBlob, packed2] = await Promise.all([
    packAifJpeg(colours, result.w, result.h),
    packResult(result),
    hasL2 ? packAifJpeg(result.bgColours, result.w, result.h) : null,
    hasL2 ? packResult({ w: result.w, h: result.h, diopter: result.diopter2, diopterSmooth: result.diopter2, conf: result.conf2 }) : null,
  ]);
  const metaOut = { ...metaObj, depth_compressed: packed.compressed, ...(hasL2 ? { has_layer2: true } : {}) };
  const posts = [
    post(`/api/blob?stack=${id}&name=aif.jpg`, aifBlob, "image/jpeg"),
    post(`/api/blob?stack=${id}&name=depth.bin`, packed.blob, "application/octet-stream"),
    post(`/api/meta?stack=${id}`, JSON.stringify(metaOut)),
  ];
  if (bgBlob && packed2) {
    posts.push(
      post(`/api/blob?stack=${id}&name=bg.jpg`, bgBlob, "image/jpeg"),
      post(`/api/blob?stack=${id}&name=depth2.bin`, packed2.blob, "application/octet-stream"),
    );
  }
  await Promise.all(posts);
  remoteLog({ kind: "sweep", id, params: metaObj.params, perf: metaObj.perf });
  const kb = Math.round((aifBlob.size + packed.blob.size + (bgBlob?.size ?? 0) + (packed2?.blob.size ?? 0)) / 1024);
  status(`uploaded ${id.slice(11, 19)} (${kb} KB)`);
}
if (remoteUpload && !pairing) {
  const bar = document.getElementById("bar");
  const rawBtn = document.createElement("button");
  rawBtn.className = "outline secondary";
  const syncRawBtn = () => {
    rawBtn.textContent = uploadRaw ? "Raw: ON" : "Raw: off";
    rawBtn.setAttribute("aria-pressed", String(uploadRaw));
  };
  syncRawBtn();
  rawBtn.onclick = () => { uploadRaw = !uploadRaw; syncRawBtn(); };
  const probeBtn = document.createElement("button");
  probeBtn.className = "outline";
  probeBtn.textContent = "Probe";
  probeBtn.onclick = async () => {
    if (sweeping || computing) return;
    probeBtn.disabled = true;
    try {
      if (!cameraLive()) await start();
      status("probing lens settle…");
      await settleProbe({ a: 0.12, b: 1.6, frames: 40 });
      const tag = new Date().toISOString().replace(/[:.]/g, "-");
      const runs = [
        { name: "n60_down_60fps", n: 60, lo: 1.6, hi: 0.12, spacing: "diopter", lock: "auto" },
        { name: "n60_up_60fps", n: 60, lo: 0.12, hi: 1.6, spacing: "diopter", lock: "auto" },
        { name: "n40_down_sqrt_60fps", n: 40, lo: 1.6, hi: 0.12, spacing: "sqrt", lock: "auto" },
        { name: "n30_down_sqrt_60fps", n: 30, lo: 1.6, hi: 0.12, spacing: "sqrt", lock: "auto" },
        { name: "n60_down_30locked", n: 60, lo: 1.6, hi: 0.12, spacing: "diopter", lock: true },
      ];
      for (const cfg of runs) {
        status(`probe ${cfg.name}…`);
        let doneRes, doneRej;
        const waitRes = new Promise((res, rej) => { doneRes = res; doneRej = rej; });
        await sweep({
          n: cfg.n, lo: cfg.lo, hi: cfg.hi, spacing: cfg.spacing, lock: cfg.lock, settle: 0, skip: 0, raw: false,
          id: `probe_${tag}_${cfg.name}`,
          onResult: async (r, m) => {
            try { await uploadFastResult(r, m); doneRes(); } catch (e) { doneRej(e); }
          },
        });
        await waitRes;
        while (computing || sweeping) await sleep(20);
      }
      status("probe complete & uploaded!");
    } catch (e) {
      log("probe err:", String(e));
      status(`probe failed: ${e.message}`);
    } finally {
      probeBtn.disabled = false;
      syncSweepBtn();
    }
  };
  bar.append(rawBtn, probeBtn);
}

// The same fast continuous sweep the viewer asks for (lens lag is corrected afterwards).
// When paired over WebRTC, tapping Sweep on the phone also streams live points + result to desktop.
sweepBtn.onclick = () => {
  if (sweeping || computing) return;
  if (!cameraLive()) return start().catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
  const spacing = urlParams.get("spacing") || "sqrt";
  const nSweep = urlParams.has("n") ? Math.max(8, Math.min(120, +urlParams.get("n") || 60)) : 60;
  const lockMode = urlParams.get("fps") === "30" ? true : (urlParams.get("fps") === "60" ? false : "auto");
  // Far-to-near (1.6 -> 0.12 m, sqrt-diopter spacing, n=60): extra-dense in 0.6-2 D (~0.06-0.09
  // D/step) and crisp in 4-8 D (~0.16-0.21 D/step). Runs unlocked at 60 fps (~1.0 s sweep) when
  // Camera2 holds >=45 fps, else locked 30 fps (~2.0 s).
  const params = { n: nSweep, lo: 1.6, hi: 0.12, settle: 0, skip: 0, spacing, lock: lockMode, raw: false };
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
  if (remoteUpload) {
    const id = new Date().toISOString().replace(/[:.]/g, "-");
    return sweep({
      ...params, id, raw: uploadRaw,
      ...(uploadRaw ? { sink: serverSink(id) } : {}),
      onResult: (r, m) => { uploadDoneP = uploadFastResult(r, m).catch((e) => { log("upload err:", String(e)); status(`upload err: ${e.message}`); }); return uploadDoneP; },
    }).catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
  }
  return sweep(params).catch((e) => { syncSweepBtn(); log("ERR", String(e)); });
};
window.addEventListener("error", (e) => remoteLog({ kind: "error", msg: String(e.message) }));
remoteLog({ kind: "loaded", ua: navigator.userAgent });
