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
    return [x * cy + z * sy, y, -x * sy + z * cy];
  };
}

// Flying pixels: drop points whose 3x3 neighbourhood spans more than `rel` of their depth.
// Streaming 3-row ring buffer keeps the working set in L1 cache (46 KB vs 16 MB).
export function discontinuities(Z, w, h, rel) {
  const out = new Uint8Array(w * h);
  if (!(rel > 0) || w < 3 || h < 3) return out;
  const lo = [new Float32Array(w), new Float32Array(w), new Float32Array(w)];
  const hi = [new Float32Array(w), new Float32Array(w), new Float32Array(w)];
  const rowH = (y, slot) => {
    const off = y * w, l = lo[slot], u = hi[slot];
    for (let x = 1; x < w - 1; x++) {
      const a = Z[off + x - 1], b = Z[off + x], c = Z[off + x + 1];
      let mn = a < b ? a : b; if (c < mn) mn = c;
      let mx = a > b ? a : b; if (c > mx) mx = c;
      l[x] = mn; u[x] = mx;
    }
  };
  rowH(0, 0);
  rowH(1, 1);
  for (let y = 1; y < h - 1; y++) {
    rowH(y + 1, (y + 1) % 3);
    const l0 = lo[(y - 1) % 3], l1 = lo[y % 3], l2 = lo[(y + 1) % 3];
    const h0 = hi[(y - 1) % 3], h1 = hi[y % 3], h2 = hi[(y + 1) % 3];
    const off = y * w;
    out[off] = 1; out[off + w - 1] = 1;
    for (let x = 1; x < w - 1; x++) {
      let l = l0[x]; if (l1[x] < l) l = l1[x]; if (l2[x] < l) l = l2[x];
      let u = h0[x]; if (h1[x] > u) u = h1[x]; if (h2[x] > u) u = h2[x];
      if (u - l > rel * l) out[off + x] = 1;
    }
  }
  out.fill(1, 0, w);
  out.fill(1, (h - 1) * w, h * w);
  return out;
}

// Floaters: drop connected blobs of points smaller than `minPx` pixels. Neighbours (4-connected)
// belong to the same blob when their depths differ by less than `rel`, so a patch that is cut off
// from every surface by depth jumps (typically noise in a textureless region) goes away as a whole.
// Single-array union-by-size (negative root stores -size) halves memory and skips unkept pixels.
export function dropBlobs(Z, keep, w, h, rel, minPx) {
  if (!(minPx > 1)) return keep;
  const n = w * h, parent = new Int32Array(n);
  for (let p = 0; p < n; p++) if (keep[p]) parent[p] = -1;
  const join = (a, b, za) => {
    const zb = Z[b], d = za - zb;
    if ((d < 0 ? -d : d) > rel * (za < zb ? za : zb)) return;
    let ra = a; while (parent[ra] >= 0) { const pa = parent[ra]; if (parent[pa] >= 0) parent[ra] = parent[pa]; ra = pa; }
    let rb = b; while (parent[rb] >= 0) { const pb = parent[rb]; if (parent[pb] >= 0) parent[rb] = parent[pb]; rb = pb; }
    if (ra === rb) return;
    if (parent[ra] > parent[rb]) { const t = ra; ra = rb; rb = t; }
    parent[ra] += parent[rb]; parent[rb] = ra;
  };
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const p = row + x;
      if (!keep[p]) continue;
      const zp = Z[p];
      if (x > 0 && keep[p - 1]) join(p, p - 1, zp);
      if (y > 0 && keep[p - w]) join(p, p - w, zp);
    }
  }
  for (let p = 0; p < n; p++) {
    if (!keep[p]) continue;
    let r = p;
    while (parent[r] >= 0) r = parent[r];
    if (-parent[r] < minPx) keep[p] = 0;
  }
  return keep;
}

/** Which depth pixels become points: confident, in range, not on a depth jump, not in a small
 *  blob. `blob` is the smallest kept blob as a fraction of the image. Returns { Z, keep }. */
export function cloudMask(r, d, { conf = 1.6, edge = 0.02, blob = 0.002 } = {}) {
  const n = r.w * r.h, Z = new Float32Array(n), keep = new Uint8Array(n);
  const rc = r.conf;
  for (let p = 0; p < n; p++) Z[p] = 1 / (d[p] > 1e-3 ? d[p] : 1e-3);
  const flying = discontinuities(Z, r.w, r.h, edge);
  for (let p = 0; p < n; p++) keep[p] = rc[p] >= conf && d[p] > 0.2 && !flying[p] && Z[p] <= 6 ? 1 : 0;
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

/** Compose the 2D behind-foliage see-through background image and continuous far-layer depth map
 *  by substituting valid farther layer-2 peaks (`d2 < d1 - 0.3`) and using clean `bgColours`. */
export function composeBackgroundImage(r, colours, minConf = 1.6) {
  const n = r.w * r.h;
  const d1 = r.diopterSmooth ?? r.diopter;
  const d2 = r.diopter2, c2 = r.conf2, col2 = r.colours2;
  const dFar = new Float32Array(d1);
  const cFar = new Float32Array(r.conf);
  const rgb = r.bgColours ? new Uint8Array(r.bgColours) : new Uint8Array(colours);
  if (d2 && c2) {
    for (let p = 0; p < n; p++) {
      if (c2[p] >= minConf && d2[p] > 0.2 && d2[p] < d1[p] - 0.3) {
        dFar[p] = d2[p];
        cFar[p] = c2[p];
        if (!r.bgColours && col2) {
          const p3 = p * 3;
          rgb[p3] = col2[p3]; rgb[p3 + 1] = col2[p3 + 1]; rgb[p3 + 2] = col2[p3 + 2];
        }
      }
    }
  }
  return { w: r.w, h: r.h, rgb, dFar, cFar };
}

/** Project kept depth pixels into levelled world positions, RGB [0..1] colours, depths, and
 *  (x, y) pixel coordinates (`px`) for GPU normal lookup. Masks `Z` to 0 on dropped pixels so
 *  it can be uploaded directly as an R32F depth texture for the GPU normal pass.
 *  When dual-layer data (`r.diopter2`, `r.conf2`, `r.colours2`) is present, `maskOpts.layers`
 *  selects `"both"` (default: dual-layer surfels), `"front"` (primary only), or `"back"`
 *  (continuous behind-occluder background surface). */
export function buildCloudBuffers(r, d, colours, T, maskOpts = {}) {
  const f = focalPx(r.w, r.h), invF = 1 / f, cx = r.w * 0.5 - 0.5, cy = r.h * 0.5 - 0.5;
  const w = r.w, h = r.h, n = w * h;
  const [c0, c1, c2] = [T(1, 0, 0), T(0, 1, 0), T(0, 0, 1)];
  const [c00, c01, c02] = c0, [c10, c11, c12] = c1, [c20, c21, c22] = c2;
  const minConf = maskOpts?.conf ?? 1.6;
  const hasL2 = !!(r.diopter2 && r.conf2 && r.colours2);
  const layerMode = hasL2 ? (maskOpts?.layers ?? "both") : "front";
  const inv255 = 1 / 255;

  if (layerMode === "back") {
    const { rgb, dFar, cFar } = composeBackgroundImage(r, colours, minConf);
    const { Z, keep } = cloudMask({ w, h, conf: cFar }, dFar, maskOpts);
    let count = 0;
    for (let p = 0; p < n; p++) count += keep[p];
    const pos = new Float32Array(count * 3), col = new Float32Array(count * 3), zs = new Float32Array(count);
    const px = new Uint16Array(count * 2);
    let k = 0;
    for (let y = 0; y < h; y++) {
      const v = (y - cy) * invF, row = y * w;
      for (let x = 0; x < w; x++) {
        const p = row + x;
        if (!keep[p]) { Z[p] = 0; continue; }
        const z = Z[p], X = (x - cx) * invF * z, Y = v * z, o = k * 3, p3 = p * 3;
        pos[o] = c00 * X + c10 * Y + c20 * z;
        pos[o + 1] = c01 * X + c11 * Y + c21 * z;
        pos[o + 2] = c02 * X + c12 * Y + c22 * z;
        col[o] = rgb[p3] * inv255; col[o + 1] = rgb[p3 + 1] * inv255; col[o + 2] = rgb[p3 + 2] * inv255;
        px[k * 2] = x; px[k * 2 + 1] = y;
        zs[k++] = z;
      }
    }
    return { count, count1: count, count2: 0, f, w, h, basis: [c0, c1, c2], Z, Z2: null, pos, col, zs, px };
  }

  const { Z, keep } = cloudMask(r, d, maskOpts);
  let count1 = 0;
  for (let p = 0; p < n; p++) count1 += keep[p];

  let keep2 = null, Z2 = null, count2 = 0;
  const d2 = r.diopter2, cf2 = r.conf2, col2 = r.colours2, bgCol = r.bgColours;
  if (layerMode === "both") {
    // Build continuous background surface ZFar so behind-occluder layer-2 surfels seamlessly
    // connect with surrounding unobstructed background pixels for flying/blob masking & normals.
    const dFar = new Float32Array(d), cFar = new Float32Array(r.conf);
    for (let p = 0; p < n; p++) {
      if (cf2[p] >= minConf && d2[p] > 0.2 && d2[p] < d[p] - 0.3) {
        dFar[p] = d2[p]; cFar[p] = cf2[p];
      }
    }
    const edge2 = Math.max(maskOpts?.edge ?? 0.02, 0.05);
    const blob2 = (maskOpts?.blob ?? 0.002) * 0.08;
    const farMask = cloudMask({ w, h, conf: cFar }, dFar, { ...maskOpts, edge: edge2, blob: blob2 });
    Z2 = farMask.Z;
    const keepFar = farMask.keep;
    keep2 = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      if (!keepFar[p]) Z2[p] = 0;
      if (cf2[p] < minConf || d2[p] <= 0.2) continue;
      const z2 = 1 / d2[p];
      if (z2 > 6) continue;
      if (d2[p] < d[p] - 0.3) {
        if (keepFar[p]) { keep2[p] = 1; count2++; }
      } else if (d2[p] > d[p] + 0.3) {
        keep2[p] = 1; Z2[p] = z2; count2++;
      }
    }
  }

  const count = count1 + count2;
  const pos = new Float32Array(count * 3), col = new Float32Array(count * 3), zs = new Float32Array(count);
  const px = new Uint16Array(count * 2);
  let k = 0;
  // Group 1 [0 .. count1): primary layer surfels (indexed into rtNorm).
  for (let y = 0; y < h; y++) {
    const v = (y - cy) * invF, row = y * w;
    for (let x = 0; x < w; x++) {
      const p = row + x;
      if (!keep[p]) { Z[p] = 0; continue; }
      const z = Z[p], X = (x - cx) * invF * z, Y = v * z, o = k * 3, p3 = p * 3;
      // On primary background pixels (not occluded by a farther layer2), prefer clean bgColours
      // so thin foreground needle tips don't tint the background plane.
      const useBg = bgCol && !(hasL2 && cf2[p] >= minConf && d2[p] > 0.2 && d2[p] < d[p] - 0.3);
      const srcCol = useBg ? bgCol : colours;
      pos[o] = c00 * X + c10 * Y + c20 * z;
      pos[o + 1] = c01 * X + c11 * Y + c21 * z;
      pos[o + 2] = c02 * X + c12 * Y + c22 * z;
      col[o] = srcCol[p3] * inv255; col[o + 1] = srcCol[p3 + 1] * inv255; col[o + 2] = srcCol[p3 + 2] * inv255;
      px[k * 2] = x; px[k * 2 + 1] = y;
      zs[k++] = z;
    }
  }
  // Group 2 [count1 .. count1 + count2): secondary see-through surfels (indexed into rtNorm2).
  if (count2 > 0) {
    for (let y = 0; y < h; y++) {
      const v = (y - cy) * invF, row = y * w;
      for (let x = 0; x < w; x++) {
        const p = row + x;
        if (!keep2[p]) continue;
        const z = 1 / d2[p], X = (x - cx) * invF * z, Y = v * z, o = k * 3, p3 = p * 3;
        pos[o] = c00 * X + c10 * Y + c20 * z;
        pos[o + 1] = c01 * X + c11 * Y + c21 * z;
        pos[o + 2] = c02 * X + c12 * Y + c22 * z;
        col[o] = col2[p3] * inv255; col[o + 1] = col2[p3 + 1] * inv255; col[o + 2] = col2[p3 + 2] * inv255;
        px[k * 2] = x; px[k * 2 + 1] = y;
        zs[k++] = z;
      }
    }
  }
  return { count, count1, count2, f, w, h, basis: [c0, c1, c2], Z, Z2: count2 > 0 ? Z2 : null, pos, col, zs, px };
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
