// Lens-lag relabelling: during a continuous sweep the Pixel 9's lens trails focus requests by a
// cadence-dependent Camera2+VCM delay (calibrated from live up/down dead-leaves & ChArUco probes):
//   - 60 fps (~16.7 ms media_time): 140 ms
//   - 50 fps (~20.1 ms media_time, 50 Hz anti-banding): 188 ms
//   - 30 fps (~33.3 ms media_time): 215 ms
//   - legacy stacks without t_grab_ms (post-JPEG t_ms): 271 ms
export const PIXEL9_LAG_MS = 271;
export const PIXEL9_GRAB_LAG_MS = 215;
export const PIXEL9_GRAB_LAG_50_MS = 188;
export const PIXEL9_GRAB_LAG_60_MS = 140;

function medianFrameDtMs(frames) {
  if (frames.length < 3) return 33.3;
  const mediaDts = [];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1].media_time, b = frames[i].media_time;
    if (a != null && b != null && b > a) mediaDts.push((b - a) * 1000);
  }
  const dts = mediaDts.length >= 2 ? mediaDts : [];
  if (!dts.length) {
    for (let i = 1; i < frames.length; i++) {
      const dt = frames[i].t_grab_ms - frames[i - 1].t_grab_ms;
      if (dt > 0) dts.push(dt);
    }
  }
  if (!dts.length) return 33.3;
  dts.sort((a, b) => a - b);
  return dts[dts.length >> 1];
}

/** Pick calibrated Pixel 9 grab-time lens lag from actual recorded camera frame cadence. */
export function autoGrabLagMs(frames) {
  const dt = medianFrameDtMs(frames);
  if (dt <= 18.4) return PIXEL9_GRAB_LAG_60_MS;
  if (dt <= 25.0) return PIXEL9_GRAB_LAG_50_MS;
  return PIXEL9_GRAB_LAG_MS;
}

/** Focus (1/m) of each frame at grab time, given request times (either on `cmds` from a decoupled
 *  focus driver, or directly on `frames`); the lens trails requests by lagMs. */
export function laggedDiopters(frames, lagMs, cmds = null) {
  const useGrab = frames.every((f) => f.t_grab_ms != null);
  const lag = lagMs ?? (useGrab ? autoGrabLagMs(frames) : PIXEL9_LAG_MS);
  const src = cmds?.length ? cmds : frames;
  const req = src.map((f) => [f.t_req_ms, 1 / f.focus_requested]);
  return frames.map((f) => {
    const t = (useGrab ? f.t_grab_ms : f.t_ms) - lag;
    if (t <= req[0][0]) return req[0][1];
    for (let i = 1; i < req.length; i++) {
      if (t <= req[i][0]) {
        const a = (t - req[i - 1][0]) / Math.max(1e-6, req[i][0] - req[i - 1][0]);
        return req[i - 1][1] * (1 - a) + req[i][1] * a;
      }
    }
    return req[req.length - 1][1];
  });
}
