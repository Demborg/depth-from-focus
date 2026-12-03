// Lens-lag relabelling: during a continuous sweep the Pixel 9's lens trails focus requests by
// ~215 ms from request to frame arrival (t_grab_ms, calibrated from live up/down ChArUco probes
// and settleProbe midpoint), or ~271 ms to post-JPEG t_ms on legacy stacks without t_grab_ms.
export const PIXEL9_LAG_MS = 271;
export const PIXEL9_GRAB_LAG_MS = 215;

/** Focus (1/m) of each frame at grab time, given request times (either on `cmds` from a decoupled
 *  focus driver, or directly on `frames`); the lens trails requests by lagMs. */
export function laggedDiopters(frames, lagMs, cmds = null) {
  const useGrab = frames.every((f) => f.t_grab_ms != null);
  const lag = lagMs ?? (useGrab ? PIXEL9_GRAB_LAG_MS : PIXEL9_LAG_MS);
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
