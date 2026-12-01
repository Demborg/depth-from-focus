// Geometry shared by the desktop viewer and the phone's 3D view.

// Pixel 9 main camera, 1080x1920 preview stream. Calibrated from a 20-view A3 ChArUco target
// (data/stacks/cal_charuco, RMS = 0.58 px): fx = 1601.3, fy = 1602.2 (~61.9 deg across long side).
export const F_LONG_PX = 1602;
/** Focal length in pixels for a w x h image of that stream, in either orientation. */
export const focalPx = (w, h) => F_LONG_PX * (Math.max(w, h) / 1920);

function quatRotate([qx, qy, qz, qw], [x, y, z]) {
  const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
  return [x + qw * tx + (qy * tz - qz * ty), y + qw * ty + (qz * tx - qx * tz), z + qw * tz + (qx * ty - qy * tx)];
}

/** Camera coords (x right, y down, z forward) -> gravity-levelled three.js world (y up, camera
 *  forward yawed to -z). Falls back to unlevelled camera frame when orientation is absent. */
export function makeLevelTransform(orientation) {
  const q = orientation?.quaternion;
  if (!q) return (X, Y, Z) => [X, -Y, -Z];
  const toThree = ([e, n, u]) => [e, u, -n];
  // With the screen turned (landscape: angle 90 or 270) the image's axes are the device's turned by
  // that angle about z, so image vectors are turned back by it before applying the device rotation.
  const a = (-(orientation.angle ?? 0) * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
  const toDevice = ([x, y, z]) => [x * ca - y * sa, x * sa + y * ca, z];
  const fwd = toThree(quatRotate(q, [0, 0, -1]));
  const yaw = Math.atan2(fwd[0], -fwd[2]); // rotate so forward points to -z
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  return (X, Y, Z) => {
    const [x, y, z] = toThree(quatRotate(q, toDevice([X, -Y, -Z])));
    return [x * cy - z * sy, y, x * sy + z * cy];
  };
}

// Flying pixels: drop points whose 3x3 neighbourhood spans more than `rel` of their depth.
// Separable 3x3 min/max on depth (computed once), so it is a few linear passes.
export function discontinuities(Z, w, h, rel) {
  const out = new Uint8Array(w * h);
  if (!(rel > 0)) return out;
  const lo = new Float32Array(w * h), hi = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 1; x < w - 1; x++) {
    const p = y * w + x, a = Z[p - 1], b = Z[p], c = Z[p + 1];
    lo[p] = Math.min(a, b, c); hi[p] = Math.max(a, b, c);
  }
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const p = y * w + x;
    const l = Math.min(lo[p - w], lo[p], lo[p + w]), u = Math.max(hi[p - w], hi[p], hi[p + w]);
    out[p] = u - l > rel * l ? 1 : 0;
  }
  for (let x = 0; x < w; x++) { out[x] = 1; out[(h - 1) * w + x] = 1; }
  for (let y = 0; y < h; y++) { out[y * w] = 1; out[y * w + (w - 1)] = 1; }
  return out;
}

// Floaters: drop connected blobs of points smaller than `minPx` pixels. Neighbours (4-connected)
// belong to the same blob when their depths differ by less than `rel`, so a patch that is cut off
// from every surface by depth jumps (typically noise in a textureless region) goes away as a whole.
// `keep` is updated in place.
export function dropBlobs(Z, keep, w, h, rel, minPx) {
  if (!(minPx > 1)) return keep;
  const n = w * h, parent = new Int32Array(n);
  for (let p = 0; p < n; p++) parent[p] = p;
  const find = (p) => { while (parent[p] !== p) { parent[p] = parent[parent[p]]; p = parent[p]; } return p; };
  const join = (a, b) => {
    if (Math.abs(Z[a] - Z[b]) > rel * Math.min(Z[a], Z[b])) return;
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra < rb ? rb : ra] = ra < rb ? ra : rb;
  };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (!keep[p]) continue;
    if (x > 0 && keep[p - 1]) join(p, p - 1);
    if (y > 0 && keep[p - w]) join(p, p - w);
  }
  const size = new Int32Array(n);
  for (let p = 0; p < n; p++) if (keep[p]) size[find(p)]++;
  for (let p = 0; p < n; p++) if (keep[p] && size[find(p)] < minPx) keep[p] = 0;
  return keep;
}

/** Which depth pixels become points: confident, in range, not on a depth jump, not in a small
 *  blob. `blob` is the smallest kept blob as a fraction of the image. Returns { Z, keep }. */
export function cloudMask(r, d, { conf = 1.6, edge = 0.02, blob = 0.002 } = {}) {
  const n = r.w * r.h, Z = new Float32Array(n), keep = new Uint8Array(n);
  for (let p = 0; p < n; p++) Z[p] = 1 / Math.max(1e-3, d[p]);
  const flying = discontinuities(Z, r.w, r.h, edge);
  for (let p = 0; p < n; p++) keep[p] = r.conf[p] >= conf && d[p] > 0.2 && !flying[p] && Z[p] <= 6 ? 1 : 0;
  dropBlobs(Z, keep, r.w, r.h, edge > 0 ? edge : 0.06, blob * n);
  return { Z, keep };
}

/** Pipeline overrides from the URL query string, e.g. ?halvings=1 or ?agg=0&norm=0. */
export function urlOpts(search = location.search) {
  const q = new URLSearchParams(search), opts = {};
  for (const k of ["win", "halvings", "peak", "agg", "eps", "norm"])
    if (q.has(k)) opts[{ peak: "peakR", agg: "aggR", eps: "aggEps" }[k] ?? k] = +q.get(k);
  return opts;
}

/** Capture orientation at frame 0 (the reference frame all other frames are aligned to). */
export const captureOrientation = (meta) => meta?.frames?.[0]?.orientation ?? meta?.orientation ?? null;

/** Format a distance in metres as cm / m. */
export const formatDist = (m) => (m < 1 ? `${(m * 100).toFixed(1)} cm` : `${m.toFixed(3)} m`);

/** Separable masked box smooth of depth Z over kept pixels (radius r), row-major for cache locality. */
function smoothDepth(Z, keep, w, h, r = 3) {
  const n = w * h;
  const hSum = new Float32Array(n), hCnt = new Uint8Array(n);
  const out = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0, c = 0;
    for (let x = 0; x <= Math.min(r, w - 1); x++) if (keep[row + x]) { s += Z[row + x]; c++; }
    for (let x = 0; x < w; x++) {
      hSum[row + x] = s; hCnt[row + x] = c;
      const xa = x + r + 1, xs = x - r;
      if (xa < w && keep[row + xa]) { s += Z[row + xa]; c++; }
      if (xs >= 0 && keep[row + xs]) { s -= Z[row + xs]; c--; }
    }
  }
  const colS = new Float32Array(w), colC = new Uint16Array(w);
  for (let y = 0; y <= Math.min(r, h - 1); y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) { colS[x] += hSum[row + x]; colC[x] += hCnt[row + x]; }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w, ya = y + r + 1, ys = y - r;
    const rowA = ya < h ? ya * w : -1, rowS = ys >= 0 ? ys * w : -1;
    for (let x = 0; x < w; x++) {
      const c = colC[x];
      out[row + x] = c > 0 ? colS[x] / c : Z[row + x];
      if (rowA >= 0) { colS[x] += hSum[rowA + x]; colC[x] += hCnt[rowA + x]; }
      if (rowS >= 0) { colS[x] -= hSum[rowS + x]; colC[x] -= hCnt[rowS + x]; }
    }
  }
  return out;
}

/** Project kept depth pixels into levelled world positions, RGB [0..1] colours, depths, optional
 *  perspective point sizes and packed Int8 surface normals. Returns tightly-sized views ready for
 *  Three.js BufferAttributes. */
export function buildCloudBuffers(r, d, colours, T, maskOpts, { pointScale = 0, normals = false } = {}) {
  const f = focalPx(r.w, r.h), cx = r.w / 2, cy = r.h / 2, w = r.w, h = r.h, n = w * h;
  const [c0, c1, c2] = [T(1, 0, 0), T(0, 1, 0), T(0, 0, 1)];
  const { Z, keep } = cloudMask(r, d, maskOpts);
  const Zs = normals ? smoothDepth(Z, keep, w, h, 3) : null;
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), zs = new Float32Array(n);
  const psize = (pointScale > 0 || normals) ? new Float32Array(n) : null;
  const norm = normals ? new Int8Array(n * 3) : null;
  const pMul = pointScale > 0 ? pointScale : 1;
  let k = 0;
  for (let y = 0; y < h; y++) {
    const v = (y + 0.5 - cy) / f;
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (!keep[p]) continue;
      const z = Z[p], u = (x + 0.5 - cx) / f, X = u * z, Y = v * z, o = k * 3;
      pos[o] = c0[0] * X + c1[0] * Y + c2[0] * z;
      pos[o + 1] = c0[1] * X + c1[1] * Y + c2[1] * z;
      pos[o + 2] = c0[2] * X + c1[2] * Y + c2[2] * z;
      col[o] = colours[p * 3] / 255; col[o + 1] = colours[p * 3 + 1] / 255; col[o + 2] = colours[p * 3 + 2] / 255;
      if (normals) {
        const zp = Zs[p], lim = 0.04 * zp;
        // Central (or one-sided) gradient of smoothed depth, skipping across holes or jumps.
        const step = 2;
        const okL = x >= step && keep[p - step] && Math.abs(Zs[p - step] - zp) <= lim;
        const okR = x + step < w && keep[p + step] && Math.abs(Zs[p + step] - zp) <= lim;
        const zx = okL && okR ? (Zs[p + step] - Zs[p - step]) / (2 * step)
          : okR ? (Zs[p + step] - zp) / step
          : okL ? (zp - Zs[p - step]) / step : 0;
        const okU = y >= step && keep[p - step * w] && Math.abs(Zs[p - step * w] - zp) <= lim;
        const okD = y + step < h && keep[p + step * w] && Math.abs(Zs[p + step * w] - zp) <= lim;
        const zy = okU && okD ? (Zs[p + step * w] - Zs[p - step * w]) / (2 * step)
          : okD ? (Zs[p + step * w] - zp) / step
          : okU ? (zp - Zs[p - step * w]) / step : 0;
        const s = zp / f;
        let nx = zx, ny = zy, nz = -(s + u * zx + v * zy);
        const tLen = Math.sqrt(nx * nx + ny * ny), maxT = 2.2 * Math.abs(nz);
        if (tLen > maxT) { const sc = maxT / tLen; nx *= sc; ny *= sc; }
        const invL = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
        nx *= invL; ny *= invL; nz *= invL;
        const wnx = c0[0] * nx + c1[0] * ny + c2[0] * nz;
        const wny = c0[1] * nx + c1[1] * ny + c2[1] * nz;
        const wnz = c0[2] * nx + c1[2] * ny + c2[2] * nz;
        norm[o] = Math.round(wnx * 127);
        norm[o + 1] = Math.round(wny * 127);
        norm[o + 2] = Math.round(wnz * 127);
        // Mild foreshortening boost (capped at ~1.5x) so tilted planes close gaps without blurring texture.
        const cosCap = Math.max(0.65, -(u * nx + v * ny + nz) / Math.sqrt(u * u + v * v + 1));
        psize[k] = (pMul * z) / (f * cosCap);
      } else if (psize) {
        psize[k] = (pMul * z) / f;
      }
      zs[k++] = z;
    }
  }
  return {
    count: k, f, basis: [c0, c1, c2],
    pos: pos.subarray(0, k * 3), col: col.subarray(0, k * 3), zs: zs.subarray(0, k),
    psize: psize ? psize.subarray(0, k) : null,
    norm: norm ? norm.subarray(0, k * 3) : null,
  };
}

/** 8 line-segment vertex positions (48 floats) for a camera frustum gizmo of depth `s` metres. */
export function frustumPositions(T, f, w, h, s = 0.06) {
  const o = T(0, 0, 0);
  const corners = [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => T(((x - w / 2) / f) * s, ((y - h / 2) / f) * s, s));
  const pts = [];
  for (const c of corners) pts.push(...o, ...c);
  for (let i = 0; i < 4; i++) pts.push(...corners[i], ...corners[(i + 1) % 4]);
  return new Float32Array(pts);
}
