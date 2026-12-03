// Depth from focus on the GPU (WebGPU compute). tools/accuracy.mjs scores it on stored captures.
//
//   per frame, as it arrives
//     full-res Weber-normalised Modified Laplacian (tiled), 2x2-averaged to half-res Nyquist
//       measure + fused 4x4 quarter-res luma downsample
//     breathing + pose alignment: blurred gradient image at quarter res (fused blurY+grad),
//       single-dispatch 4-iter 4-DOF Huber-IRLS Gauss-Newton (scale, dx, dy, roll) on GPU
//     half-res focus measure warped and box-summed (SML), packed 4 slices/layer into a compact
//       half-res rgba16float volume (~62 MB @ 60f, ~41 MB @ 40f — 8x smaller than full-res r32f)
//     full-res all-in-focus image from peak SML sharpness (early-exit per pixel)
//     early points: pixels whose peak is clearly behind the sweep (streamed to the viewer)
//   at the end
//     per-pixel volume stats, in-place 1-pass convex separable isotropic Gaussian aggregation on
//     L1-normalised probability curves, full-res hardware-bilinear peak with contiguous FWHM
//     centroid & field-curvature calibration, GPU-packed RGB readback
//
// Core WebGPU 1.0 only (<= 16 KB workgroup memory, <= 8 storage buffers/stage,
// <= 4 storage textures/stage, <= 128 MB per buffer) so it runs identically on Pixel 9 / Mali-G715.

// Full resolution output by default (halvings = 0: depth & AIF per pixel of the 1080x1920 stream).
// Radii are given at half-res (540x960) and match the Nyquist focus-volume grid directly.
export const DEFAULTS = { win: 6, halvings: 0, aggR: 10, norm: 1 };

const SEG = 64; // outputs per thread in sliding-window vertical box filters

// Pixel 9 aspheric field-curvature correction: calibrated across 5 ArUco-anchored dead-leaves
// captures (0.36–1.03 m, 10–45 deg tilt, r^2 up to 1.31) plus tilted cutting-mat and desk scenes.
const FIELD_CURVATURE = /* wgsl */ `
fn fieldCurve(d: f32, x: u32, y: u32, w: u32, h: u32) -> f32 {
  let half = f32(max(w, h)) * 0.5;
  let rx = (f32(x) + 0.5 - f32(w) * 0.5) / half;
  let ry = (f32(y) + 0.5 - f32(h) * 0.5) / half;
  let r2 = rx * rx + ry * ry;
  return d * (1.0 + 0.50 * r2 * exp(-2.5 * r2));
}`;

// Contiguous half-maximum main-lobe centroid in diopter space: walking left/right from k while
// V > thresh makes weights vanish smoothly at lobe edges, eliminating k -> k+1 focal-step contour
// cracks while staying immune to secondary occlusion peaks and adapting automatically to wide DOF.
// On coarse sweeps where the lobe is undersampled (<= 2 slices above half-max), falls back to an
// exact 3-point non-uniform log-Gaussian PSF vertex so depths don't staircase to discrete slices.
const FWHM_CENTROID = (vCall) => /* wgsl */ `
fn fwhmCentroid(p0: vec2f, k: u32, n: u32, best: f32, vmin: f32) -> f32 {
  let thresh = vmin + 0.50 * (best - vmin);
  let dd0 = 0.5 * abs(labels[min(k + 1u, n - 1u)] - labels[select(0u, k - 1u, k > 0u)]);
  var sw = max(best - thresh, 0.0) * dd0;
  var sd = sw * labels[k];
  var cnt = 1u;
  for (var o = 1u; o <= k; o++) {
    let j = k - o;
    let v = max(${vCall("j")}, 0.0);
    if (v <= thresh) { break; }
    let jL = select(0u, j - 1u, j > 0u); let jR = min(j + 1u, n - 1u);
    let w = (v - thresh) * (0.5 * abs(labels[jR] - labels[jL]));
    sw += w; sd += w * labels[j]; cnt += 1u;
  }
  for (var j = k + 1u; j < n; j++) {
    let v = max(${vCall("j")}, 0.0);
    if (v <= thresh) { break; }
    let jL = select(0u, j - 1u, j > 0u); let jR = min(j + 1u, n - 1u);
    let w = (v - thresh) * (0.5 * abs(labels[jR] - labels[jL]));
    sw += w; sd += w * labels[j]; cnt += 1u;
  }
  if (cnt <= 2u && k > 0u && k + 1u < n) {
    let a = labels[k - 1u] - labels[k];
    let b = labels[k + 1u] - labels[k];
    if (abs(a) > 1e-4 && abs(b) > 1e-4 && a * b < 0.0) {
      let y0 = log(max(${vCall("k - 1u")} - vmin, 1e-6));
      let y1 = log(max(best - vmin, 1e-6));
      let y2 = log(max(${vCall("k + 1u")} - vmin, 1e-6));
      let da = y0 - y1; let db = y2 - y1;
      let den = 2.0 * (b * da - a * db);
      if (abs(den) > 1e-12) {
        let dx = clamp(-(a * a * db - b * b * da) / den, min(a, b) * 0.5, max(a, b) * 0.5);
        return labels[k] + dx;
      }
    }
  }
  return select(labels[k], sd / sw, sw > 0.0);
}`;

// ------------------------------------------------------------------------------------ shaders
const bil = (name, buf, w = "u.w", h = "u.h") => /* wgsl */ `
fn ${name}(x: f32, y: f32) -> f32 {
  let fx = clamp(x, 0.0, f32(${w} - 1u)); let fy = clamp(y, 0.0, f32(${h} - 1u));
  let x0 = u32(fx); let y0 = u32(fy);
  let x1 = min(x0 + 1u, ${w} - 1u); let y1 = min(y0 + 1u, ${h} - 1u);
  let ax = fx - f32(x0); let ay = fy - f32(y0);
  let a = ${buf}[y0 * ${w} + x0] * (1.0 - ax) + ${buf}[y0 * ${w} + x1] * ax;
  let b = ${buf}[y1 * ${w} + x0] * (1.0 - ax) + ${buf}[y1 * ${w} + x1] * ax;
  return a * (1.0 - ay) + b * ay;
}`;

const LUMA = /* wgsl */ `
fn luma(c: vec4f) -> f32 { return dot(c.rgb, vec3f(0.299, 0.587, 0.114)); }`;

const SRC_DECL = (ext) => (ext ? "var src: texture_external;" : "var src: texture_2d<f32>;");
const SRC_LOAD = (ext, p) => (ext ? `textureLoad(src, ${p})` : `textureLoad(src, ${p}, 0)`);
const SRC_SAMPLE = (ext, uv) => (ext ? `textureSampleBaseClampToEdge(src, samp, ${uv})` : `textureSampleLevel(src, samp, ${uv}, 0.0)`);

function srcShaders(ext) {
  const srcT = ext ? "tex-ext" : "tex";
  const sfx = ext ? "" : "2d";
  return {
    // Full-res (B = 1): shared-memory tiled full-res Weber-normalised Modified Laplacian averaged
    // 2x2 directly into the half-res Nyquist measure grid (vw x vh) + fused 4x4 quarter-res luma.
    ["measureQ1" + sfx]: {
      layout: [srcT, "rw", "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var<storage, read_write> m0: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
struct U { w: u32, h: u32, vw: u32, vh: u32, qw: u32, qh: u32 }
@group(0) @binding(3) var<uniform> u: U;
${LUMA}
var<workgroup> tile: array<f32, 400>;
var<workgroup> mlTile: array<f32, 256>;
var<workgroup> hTile: array<f32, 100>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let bx = i32(wg.x * 16u) - 2; let by = i32(wg.y * 16u) - 2;
  let W = i32(u.w); let H = i32(u.h);
  for (var t = li; t < 400u; t += 256u) {
    let x = clamp(bx + i32(t % 20u), 0, W - 1); let y = clamp(by + i32(t / 20u), 0, H - 1);
    tile[t] = luma(${SRC_LOAD(ext, "vec2i(x, y)")});
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  var m = 0.0;
  if (gx < u.w && gy < u.h) {
    let idx = (lid.y + 2u) * 20u + (lid.x + 2u);
    let c = tile[idx];
    if (gx > 0u && gy > 0u && gx < u.w - 1u && gy < u.h - 1u) {
      let ml = abs(2.0 * c - tile[idx - 1u] - tile[idx + 1u]) + abs(2.0 * c - tile[idx - 20u] - tile[idx + 20u]);
      m = ml / (c + 0.35);
    }
  }
  mlTile[li] = m;
  if (li < 100u) {
    let hx = li % 10u; let hy = li / 10u;
    let b = (hy * 2u) * 20u + (hx * 2u);
    hTile[li] = 0.25 * (tile[b] + tile[b + 1u] + tile[b + 20u] + tile[b + 21u]);
  }
  workgroupBarrier();
  if ((lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
    let vx = wg.x * 8u + (lid.x >> 1u); let vy = wg.y * 8u + (lid.y >> 1u);
    if (vx < u.vw && vy < u.vh) {
      let m1 = 0.25 * (mlTile[li] + mlTile[li + 1u] + mlTile[li + 16u] + mlTile[li + 17u]);
      var ml2 = 0.0;
      if (vx > 0u && vy > 0u && vx < u.vw - 1u && vy < u.vh - 1u) {
        let hi2 = ((lid.y >> 1u) + 1u) * 10u + ((lid.x >> 1u) + 1u);
        let hc = hTile[hi2];
        ml2 = (abs(2.0 * hc - hTile[hi2 - 1u] - hTile[hi2 + 1u]) + abs(2.0 * hc - hTile[hi2 - 10u] - hTile[hi2 + 10u])) / (hc + 0.35);
      }
      m0[vy * u.vw + vx] = 0.70 * m1 + 0.30 * ml2;
    }
  }
  if ((lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
    let qx = wg.x * 4u + (lid.x >> 2u); let qy = wg.y * 4u + (lid.y >> 2u);
    if (qx < u.qw && qy < u.qh) {
      var s = 0.0;
      let base = (lid.y + 2u) * 20u + (lid.x + 2u);
      for (var j = 0u; j < 4u; j++) { for (var i = 0u; i < 4u; i++) { s += tile[base + j * 20u + i]; } }
      q[qy * u.qw + qx] = s * 0.0625;
    }
  }
}`,
    },
    // Downsampled measure (halvings >= 1, B >= 2): Modified Laplacian averaged over BxB blocks.
    ["measure" + sfx]: {
      layout: [srcT, "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var<storage, read_write> m0: array<f32>;
struct U { w: u32, h: u32, W: u32, H: u32, B: u32 }
@group(0) @binding(2) var<uniform> u: U;
${LUMA}
fn L(x: i32, y: i32) -> f32 { return luma(${SRC_LOAD(ext, "vec2i(x, y)")}); }
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  var ms = 0.0; var asum = 0.0;
  for (var j = 0u; j < u.B; j++) {
    for (var i = 0u; i < u.B; i++) {
      let x = i32(id.x * u.B + i); let y = i32(id.y * u.B + j);
      let c = L(x, y);
      asum += c;
      if (x > 0 && y > 0 && x < i32(u.W) - 1 && y < i32(u.H) - 1) {
        ms += abs(2.0 * c - L(x - 1, y) - L(x + 1, y)) + abs(2.0 * c - L(x, y - 1) - L(x, y + 1));
      }
    }
  }
  let inv = 1.0 / f32(u.B * u.B);
  m0[id.y * u.w + id.x] = (ms * inv) / (asum * inv + 0.35);
}`,
    },
    // Quarter-res luma (4x4 blocks) for breathing alignment when halvings >= 1.
    ["quarter" + sfx]: {
      layout: [srcT, "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
struct U { w: u32, h: u32 }
@group(0) @binding(2) var<uniform> u: U;
${LUMA}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  var s = 0.0;
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) { s += luma(${SRC_LOAD(ext, "vec2i(i32(id.x) * 4 + i, i32(id.y) * 4 + j)")}); } }
  q[id.y * u.w + id.x] = s * 0.0625;
}`,
    },
    // Full-res all-in-focus image, per frame: pure SML selection with 4-DOF similarity warp and
    // immediate early-exit on ~90% of pixels (zero redundant m0 warp, zero shared tile).
    ["sharpest" + sfx]: {
      layout: [srcT, "samp", "ro", "ro", "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read> xform: array<vec4f>;
@group(0) @binding(3) var<storage, read> smlBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> aif: array<vec2f>;
struct U { w: u32, h: u32, W: u32, H: u32, vw: u32, vh: u32, k: u32, B: u32, vShift: u32 }
@group(0) @binding(5) var<uniform> u: U;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  let vx = min(id.x >> u.vShift, u.vw - 1u);
  let vy = min(id.y >> u.vShift, u.vh - 1u);
  let f = smlBuf[vy * u.vw + vx];
  let p = id.y * u.w + id.x;
  if (u.k > 0u && f <= aif[p].x) { return; }
  let tr = xform[u.k];
  let B = f32(u.B); let CX = (f32(u.W) - 1.0) * 0.5; let CY = (f32(u.H) - 1.0) * 0.5;
  let dx = (f32(id.x) + 0.5) * B - 0.5 - CX;
  let dy = (f32(id.y) + 0.5) * B - 0.5 - CY;
  let fx = CX + tr.x * dx - tr.y * dy + tr.z * 4.0;
  let fy = CY + tr.y * dx + tr.x * dy + tr.w * 4.0;
  let uv = vec2f((fx + 0.5) / f32(u.W), (fy + 0.5) / f32(u.H));
  let c = ${SRC_SAMPLE(ext, "uv")};
  aif[p] = vec2f(f, bitcast<f32>(pack4x8unorm(vec4f(c.rgb, f32(min(u.k, 255u)) / 255.0))));
}`,
    },
    // Half-res warped RGB keyframe (1 per 4-frame vol4 layer, lane 0): enables exact layer-2 RGB
    // lookup in peak() after spatial aggregation (+31 MB @ 60f, 15 dispatches).
    ["storeRgb" + sfx]: {
      layout: [srcT, "samp", "ro", "st-rgba8", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read> xform: array<vec4f>;
@group(0) @binding(3) var rgbOut: texture_storage_2d<rgba8unorm, write>;
struct U { vw: u32, vh: u32, W: u32, H: u32, k: u32, Bv: u32 }
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.vw || id.y >= u.vh) { return; }
  let tr = xform[u.k];
  let Bv = f32(u.Bv); let CX = (f32(u.W) - 1.0) * 0.5; let CY = (f32(u.H) - 1.0) * 0.5;
  let dx = (f32(id.x) + 0.5) * Bv - 0.5 - CX;
  let dy = (f32(id.y) + 0.5) * Bv - 0.5 - CY;
  let fx = CX + tr.x * dx - tr.y * dy + tr.z * 4.0;
  let fy = CY + tr.y * dx + tr.x * dy + tr.w * 4.0;
  let uv = vec2f((fx + 0.5) / f32(u.W), (fy + 0.5) / f32(u.H));
  textureStore(rgbOut, vec2i(i32(id.x), i32(id.y)), ${SRC_SAMPLE(ext, "uv")});
}`,
    },
  };
}

const SHADERS = {
  ...srcShaders(true),
  ...srcShaders(false),
  // Horizontal 13-tap approximate Gaussian blur at quarter res.
  blurX13: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct U { w: u32, h: u32 }
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  var k = array<f32, 13>(1., 3., 6., 10., 15., 18., 19., 18., 15., 10., 6., 3., 1.);
  var s = 0.0; let row = id.y * u.w; let W = i32(u.w) - 1;
  for (var i = 0; i < 13; i++) { s += k[i] * src[row + u32(clamp(i32(id.x) + i - 6, 0, W))]; }
  dst[row + id.x] = s * (1.0 / 125.0);
}`,
  },
  // Fused vertical 13-tap Gaussian blur + central-difference gradient magnitude at quarter res.
  blurYGrad: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct U { w: u32, h: u32 }
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> tile: array<f32, 324>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  var k = array<f32, 13>(1., 3., 6., 10., 15., 18., 19., 18., 15., 10., 6., 3., 1.);
  let bx = i32(wg.x * 16u) - 1; let by = i32(wg.y * 16u) - 1;
  let W = i32(u.w) - 1; let H = i32(u.h) - 1;
  for (var t = li; t < 324u; t += 256u) {
    let x = u32(clamp(bx + i32(t % 18u), 0, W));
    let cy = by + i32(t / 18u);
    var s = 0.0;
    for (var i = 0; i < 13; i++) { s += k[i] * src[u32(clamp(cy + i - 6, 0, H)) * u.w + x]; }
    tile[t] = s * (1.0 / 125.0);
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  if (gx >= u.w || gy >= u.h) { return; }
  let p = gy * u.w + gx;
  if (gx == 0u || gy == 0u || gx == u.w - 1u || gy == u.h - 1u) { dst[p] = 0.0; return; }
  let idx = (lid.y + 1u) * 18u + (lid.x + 1u);
  let dx = tile[idx + 1u] - tile[idx - 1u];
  let dy = tile[idx + 18u] - tile[idx - 18u];
  dst[p] = sqrt(dx * dx + dy * dy);
}`,
  },
  // Single-dispatch fused 4-iteration 4-DOF Huber-IRLS Gauss-Newton alignment (scale, dx, dy, roll)
  // via exact 4x4 Cholesky solve + cumulative similarity composition into xform[k] (14 KB shmem).
  gnAlign: {
    layout: ["ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> xform: array<vec4f>;
struct U { w: u32, h: u32, x0: u32, x1: u32, y0: u32, y1: u32, k: u32 }
@group(0) @binding(3) var<uniform> u: U;
${bil("bs", "b")}
var<workgroup> sh: array<f32, 3584>;
var<workgroup> trSh: vec4f;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) li: u32) {
  if (u.k == 0u) {
    if (li == 0u) { xform[0] = vec4f(1.0, 0.0, 0.0, 0.0); }
    return;
  }
  if (li == 0u) { trSh = vec4f(1.0, 0.0, 0.0, 0.0); }
  workgroupBarrier();
  let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
  let nx = (u.x1 - u.x0 + 1u) / 2u; let ny = (u.y1 - u.y0 + 1u) / 2u;
  let total = nx * ny;
  for (var it = 0u; it < 4u; it++) {
    let tr = trSh; let s = tr.x; let tx = tr.y; let ty = tr.z; let th = tr.w;
    let cs = cos(th); let sn = sin(th);
    var h00 = 0.0; var h01 = 0.0; var h02 = 0.0; var h03 = 0.0;
    var h11 = 0.0; var h12 = 0.0; var h13 = 0.0;
    var h22 = 0.0; var h23 = 0.0; var h33 = 0.0;
    var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0;
    for (var i = li; i < total; i += 256u) {
      let x = u.x0 + 2u * (i % nx); let y = u.y0 + 2u * (i / nx);
      let dx = f32(x) - cx; let dy = f32(y) - cy;
      let rx = cs * dx - sn * dy; let ry = sn * dx + cs * dy;
      let wx = cx + s * rx + tx; let wy = cy + s * ry + ty;
      let va = a[y * u.w + x]; let vb = bs(wx, wy);
      let gx = 0.5 * (bs(wx + 1.0, wy) - bs(wx - 1.0, wy));
      let gy = 0.5 * (bs(wx, wy + 1.0) - bs(wx, wy - 1.0));
      let r = vb - va; let ar = abs(r);
      let wt = select(1.0, 0.02 / ar, ar > 0.02);
      let j0 = gx * rx + gy * ry; let j1 = gx; let j2 = gy; let j3 = s * (-gx * ry + gy * rx);
      let w0 = wt * j0; let w1 = wt * j1; let w2 = wt * j2; let w3 = wt * j3;
      h00 += w0 * j0; h01 += w0 * j1; h02 += w0 * j2; h03 += w0 * j3;
      h11 += w1 * j1; h12 += w1 * j2; h13 += w1 * j3;
      h22 += w2 * j2; h23 += w2 * j3; h33 += w3 * j3;
      g0 += w0 * r; g1 += w1 * r; g2 += w2 * r; g3 += w3 * r;
    }
    sh[li] = h00; sh[256u + li] = h01; sh[512u + li] = h02; sh[768u + li] = h03;
    sh[1024u + li] = h11; sh[1280u + li] = h12; sh[1536u + li] = h13;
    sh[1792u + li] = h22; sh[2048u + li] = h23; sh[2304u + li] = h33;
    sh[2560u + li] = g0; sh[2816u + li] = g1; sh[3072u + li] = g2; sh[3328u + li] = g3;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
      if (li < st) { for (var c = 0u; c < 14u; c++) { sh[c * 256u + li] += sh[c * 256u + li + st]; } }
      workgroupBarrier();
    }
    if (li == 0u) {
      let a00 = sh[0] + 1e-6; let a01 = sh[256u]; let a02 = sh[512u]; let a03 = sh[768u];
      let a11 = sh[1024u] + 1e-4; let a12 = sh[1280u]; let a13 = sh[1536u];
      let a22 = sh[1792u] + 1e-4; let a23 = sh[2048u]; let a33 = sh[2304u] + 1e-6;
      let b0 = sh[2560u]; let b1 = sh[2816u]; let b2 = sh[3072u]; let b3 = sh[3328u];
      // 4x4 SPD Cholesky decomposition A = L * L^T, solve A * step = -b.
      let l00 = sqrt(max(a00, 1e-12));
      let l10 = a01 / l00; let l20 = a02 / l00; let l30 = a03 / l00;
      let l11 = sqrt(max(a11 - l10 * l10, 1e-12));
      let l21 = (a12 - l20 * l10) / l11; let l31 = (a13 - l30 * l10) / l11;
      let l22 = sqrt(max(a22 - l20 * l20 - l21 * l21, 1e-12));
      let l32 = (a23 - l30 * l20 - l31 * l21) / l22;
      let l33 = sqrt(max(a33 - l30 * l30 - l31 * l31 - l32 * l32, 1e-12));
      let y0 = -b0 / l00;
      let y1 = (-b1 - l10 * y0) / l11;
      let y2 = (-b2 - l20 * y0 - l21 * y1) / l22;
      let y3 = (-b3 - l30 * y0 - l31 * y1 - l32 * y2) / l33;
      let d3 = y3 / l33;
      let d2 = (y2 - l32 * d3) / l22;
      let d1 = (y1 - l21 * d2 - l31 * d3) / l11;
      let d0 = (y0 - l10 * d1 - l20 * d2 - l30 * d3) / l00;
      var nt = trSh;
      nt.x = clamp(nt.x + clamp(d0, -0.02, 0.02), 0.96, 1.04);
      nt.y = clamp(nt.y + clamp(d1, -2.5, 2.5), -4.0, 4.0);
      nt.z = clamp(nt.z + clamp(d2, -2.5, 2.5), -4.0, 4.0);
      nt.w = clamp(nt.w + clamp(d3, -0.02, 0.02), -0.06, 0.06);
      trSh = nt;
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let prev = xform[u.k - 1u]; let tr = trSh;
    let ca = tr.x * cos(tr.w); let cb = tr.x * sin(tr.w);
    xform[u.k] = vec4f(
      ca * prev.x - cb * prev.y,
      cb * prev.x + ca * prev.y,
      ca * prev.z - cb * prev.w + tr.y,
      cb * prev.z + ca * prev.w + tr.z
    );
  }
}`,
  },
  // Half-res focus measure warped by 4-DOF xform[k], horizontal box sum (128 + 2r shared tile).
  rescaleH: {
    layout: ["ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> m0: array<f32>;
@group(0) @binding(1) var<storage, read> xform: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> tmp: array<f32>;
struct U { w: u32, h: u32, r: i32, k: u32, qscale: f32 }
@group(0) @binding(3) var<uniform> u: U;
${bil("ms", "m0")}
var<workgroup> row: array<f32, 256>;
@compute @workgroup_size(128, 1) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let y = wg.y; if (y >= u.h) { return; }
  let tr = xform[u.k]; let a = tr.x; let b = tr.y; let tx = tr.z * u.qscale; let ty = tr.w * u.qscale;
  let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
  let dy = f32(y) - cy;
  let r = min(u.r, 64); let x0 = i32(wg.x * 128u); let W = i32(u.w);
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    let dx = f32(clamp(x0 - r + t, 0, W - 1)) - cx;
    row[u32(t)] = ms(cx + a * dx - b * dy + tx, cy + b * dx + a * dy + ty);
  }
  workgroupBarrier();
  let gx = wg.x * 128u + lid.x;
  if (gx < u.w) {
    var acc = 0.0; let c = i32(lid.x) + r;
    for (var d = -r; d <= r; d++) { acc += row[u32(c + d)]; }
    tmp[y * u.w + gx] = acc / f32(2 * r + 1);
  }
}`,
  },
  // Vertical sliding-window box sum at half-res -> linear staging buffer.
  storeV: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> tmp: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct U { w: u32, h: u32, r: i32, k: u32, qscale: f32 }
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let segs = (u.h + ${SEG - 1}u) / ${SEG}u;
  if (id.x >= segs * u.w) { return; }
  let x = id.x % u.w; let y0 = (id.x / u.w) * ${SEG}u; let y1 = min(y0 + ${SEG}u, u.h);
  let H = i32(u.h); let r = u.r; let inv = 1.0 / f32(2 * r + 1);
  var acc = 0.0;
  for (var d = -r; d <= r; d++) { acc += tmp[u32(clamp(i32(y0) + d, 0, H - 1)) * u.w + x]; }
  for (var y = y0; y < y1; y++) {
    dst[y * u.w + x] = acc * inv;
    acc += tmp[u32(min(i32(y) + r + 1, H - 1)) * u.w + x] - tmp[u32(max(i32(y) - r, 0)) * u.w + x];
  }
}`,
  },
  // Pack 1..4 half-res staging slices into one rgba16float volume layer (2D 16x16 workgroups).
  packVol4: {
    layout: ["ro", "ro", "ro", "ro", "st-rgba16f", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> s0: array<f32>;
@group(0) @binding(1) var<storage, read> s1: array<f32>;
@group(0) @binding(2) var<storage, read> s2: array<f32>;
@group(0) @binding(3) var<storage, read> s3: array<f32>;
@group(0) @binding(4) var vol4: texture_storage_2d<rgba16float, write>;
struct U { w: u32, h: u32, cnt: u32 }
@group(0) @binding(5) var<uniform> u: U;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  let p = id.y * u.w + id.x;
  let v0 = s0[p];
  let v1 = select(0.0, s1[p], u.cnt > 1u);
  let v2 = select(0.0, s2[p], u.cnt > 2u);
  let v3 = select(0.0, s3[p], u.cnt > 3u);
  textureStore(vol4, vec2i(i32(id.x), i32(id.y)), vec4f(v0, v1, v2, v3));
}`,
  },
  // Early points: scans packed half-res rgba16float volume directly.
  decide: {
    layout: ["tex-a", "rw", "ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> decided: array<u32>;
@group(0) @binding(2) var<storage, read> labels: array<f32>;
@group(0) @binding(3) var<storage, read> aif: array<vec2f>;
struct Out { count: atomic<u32>, pad0: u32, pad1: u32, pad2: u32, data: array<vec4u> }
@group(0) @binding(4) var<storage, read_write> out: Out;
struct U { w: u32, h: u32, vw: u32, vh: u32, vShift: u32, n: u32, r: u32, drop: f32, minConf: f32 }
@group(0) @binding(5) var<uniform> u: U;
fn V(pt: vec2u, k: u32) -> f32 { return textureLoad(vol, pt, k >> 2u, 0)[k & 3u]; }
${FIELD_CURVATURE}
${FWHM_CENTROID((j) => `V(vec2u(p0), ${j})`)}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  let p = id.y * u.w + id.x;
  if (decided[p] != 0u) { return; }
  let pt = vec2u(min(id.x >> u.vShift, u.vw - 1u), min(id.y >> u.vShift, u.vh - 1u));
  var sum = 0.0; var vmin = 3.4e38; var vmax = -3.4e38; var k = 0u;
  let n4 = (u.n + 3u) >> 2u;
  for (var j4 = 0u; j4 < n4; j4++) {
    let v = textureLoad(vol, pt, j4, 0);
    let base = j4 * 4u;
    for (var l = 0u; l < 4u; l++) {
      let j = base + l;
      if (j >= u.n) { break; }
      let val = v[l];
      sum += val; vmin = min(vmin, val);
      if (val > vmax) { vmax = val; k = j; }
    }
  }
  if (k == 0u || abs(labels[k] - labels[0u]) < 1e-4 || k + u.r > u.n - 1u || V(pt, u.n - 1u) > u.drop * vmax) { return; }
  let conf = vmax / max(sum / f32(u.n), 1e-9);
  if (conf < u.minConf) { return; }
  let d = fieldCurve(fwhmCentroid(vec2f(f32(pt.x), f32(pt.y)), k, u.n, vmax, vmin), id.x, id.y, u.w, u.h);
  decided[p] = 1u;
  let z = 1.0 / max(d, 1e-6);
  let i = atomicAdd(&out.count, 1u);
  out.data[i] = vec4u(p, bitcast<u32>(z), bitcast<u32>(aif[p].y), bitcast<u32>(conf));
}`,
  },
  // Half-res per-pixel volume stats: (vmin, L1 invDen, conf, rawSpan) at 540x960 (~0.25 ms).
  // Integrates over diopter labels with trapezoidal weights dd(k) so L1 probability density and
  // confidence stay invariant to non-uniform diopter spacing and frame-timing jitter.
  normVol: {
    layout: ["tex-a", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<f32>;
@group(0) @binding(2) var<storage, read_write> nrmV: array<vec4f>;
struct U { vw: u32, vh: u32, n: u32, norm: u32 }
@group(0) @binding(3) var<uniform> u: U;
fn dd(k: u32) -> f32 {
  let l = select(0u, k - 1u, k > 0u);
  let r = min(k + 1u, u.n - 1u);
  return max(0.5 * abs(labels[r] - labels[l]), 1e-4);
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.vw || id.y >= u.vh) { return; }
  let pt = vec2u(id.x, id.y);
  let full4 = u.n >> 2u; let rem = u.n & 3u;
  var sum = 0.0; var wsum = 0.0; var lo = 3.4e38; var hi = -3.4e38;
  for (var j4 = 0u; j4 < full4; j4++) {
    let v = textureLoad(vol, pt, j4, 0);
    let b = j4 * 4u;
    let w0 = dd(b); let w1 = dd(b + 1u); let w2 = dd(b + 2u); let w3 = dd(b + 3u);
    sum += v.x * w0 + v.y * w1 + v.z * w2 + v.w * w3;
    wsum += w0 + w1 + w2 + w3;
    lo = min(lo, min(min(v.x, v.y), min(v.z, v.w)));
    hi = max(hi, max(max(v.x, v.y), max(v.z, v.w)));
  }
  if (rem > 0u) {
    let v = textureLoad(vol, pt, full4, 0);
    let b = full4 * 4u;
    let w0 = dd(b); sum += v.x * w0; wsum += w0; lo = min(lo, v.x); hi = max(hi, v.x);
    if (rem > 1u) { let w1 = dd(b + 1u); sum += v.y * w1; wsum += w1; lo = min(lo, v.y); hi = max(hi, v.y); }
    if (rem > 2u) { let w2 = dd(b + 2u); sum += v.z * w2; wsum += w2; lo = min(lo, v.z); hi = max(hi, v.z); }
  }
  let meanD = sum / max(wsum, 1e-9);
  let conf = hi / max(meanD, 1e-9);
  let vmin = select(0.0, lo, u.norm != 0u);
  let invDen = select(1.0, 1.0 / max(sum - wsum * lo, 1e-12), u.norm != 0u);
  nrmV[id.y * u.vw + id.x] = vec4f(vmin, invDen, conf, hi - lo);
}`,
  },
  // Horizontal isotropic Gaussian filter over one 4-slice layer of vol4 (L1-normalised on the fly;
  // 1D weights precomputed once per workgroup in shared memory so inner loop is pure FMAs).
  gaussH4: {
    layout: ["tex-a", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> nrmV: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
struct U { w: u32, h: u32, r: i32, l: u32, inv2s2: f32 }
@group(0) @binding(3) var<uniform> u: U;
var<workgroup> sh: array<vec4f, 160>;
var<workgroup> wts: array<f32, 25>;
@compute @workgroup_size(128, 1) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let y = wg.y; if (y >= u.h) { return; }
  let r = min(u.r, 12); let W = i32(u.w); let x0 = i32(wg.x * 128u);
  if (i32(lid.x) <= 2 * r) {
    let fd = f32(i32(lid.x) - r);
    wts[lid.x] = exp(-fd * fd * u.inv2s2);
  }
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    let sx = u32(clamp(x0 - r + t, 0, W - 1));
    let nv = nrmV[y * u.w + sx];
    let v = textureLoad(vol, vec2u(sx, y), u.l, 0);
    sh[u32(t)] = (v - vec4f(nv.x)) * nv.y;
  }
  workgroupBarrier();
  let gx = wg.x * 128u + lid.x;
  if (gx < u.w) {
    var acc = vec4f(0.0); var wsum = 0.0; let c = i32(lid.x);
    for (var i = 0; i <= 2 * r; i++) {
      let w = wts[u32(i)];
      acc += sh[u32(c + i)] * w; wsum += w;
    }
    dst[y * u.w + gx] = acc / wsum;
  }
}`,
  },
  // Vertical isotropic Gaussian filter (coalesced 16x16 tiles, workgroup-cached weights, 2D-tiled
  // textureStore) writing smoothed 4-slice probability in-place into vol4.
  gaussV4: {
    layout: ["ro", "st-rgba16f-a", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<vec4f>;
@group(0) @binding(1) var vol4: texture_storage_2d_array<rgba16float, write>;
struct U { w: u32, h: u32, r: i32, l: u32, inv2s2: f32 }
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> sh: array<vec4f, 640>;
var<workgroup> wts: array<f32, 25>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = min(u.r, 12);
  if (i32(li) <= 2 * r) {
    let fd = f32(i32(li) - r);
    wts[li] = exp(-fd * fd * u.inv2s2);
  }
  let th = 16 + 2 * r;
  let by = i32(wg.y * 16u) - r;
  let gx = wg.x * 16u + lid.x;
  let sx = min(gx, u.w - 1u);
  let H = i32(u.h) - 1;
  for (var ty = i32(lid.y); ty < th; ty += 16) {
    let sy = u32(clamp(by + ty, 0, H));
    sh[u32(ty) * 16u + lid.x] = src[sy * u.w + sx];
  }
  workgroupBarrier();
  let gy = wg.y * 16u + lid.y;
  if (gx >= u.w || gy >= u.h) { return; }
  var acc = vec4f(0.0); var wsum = 0.0; let base = i32(lid.y);
  for (var i = 0; i <= 2 * r; i++) {
    let w = wts[u32(i)];
    acc += sh[u32(base + i) * 16u + lid.x] * w; wsum += w;
  }
  textureStore(vol4, vec2i(i32(gx), i32(gy)), u.l, acc / wsum);
}`,
  },
  // Half-res secondary peak extraction over rgba16float vol4 (reuses aggTmp for 0 extra VRAM):
  // masks peak-1 FWHM + valley basin, ranks separated (>= 0.5 D) local maxima by prominence,
  // prefers behind-primary (farther) surface, and refines k2 via parabolic interpolation.
  peak2: {
    layout: ["tex-a", "ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> nrmV: array<vec4f>;
@group(0) @binding(2) var<storage, read> labels: array<f32>;
@group(0) @binding(3) var<storage, read_write> l2Half: array<vec4f>;
struct U { vw: u32, vh: u32, n: u32, pad: u32 }
@group(0) @binding(4) var<uniform> u: U;
fn L4(pt: vec2u, l: u32) -> vec4f { return max(textureLoad(vol, pt, l, 0), vec4f(0.0)); }
fn L1(pt: vec2u, k: u32) -> f32 { return max(textureLoad(vol, pt, k >> 2u, 0)[k & 3u], 0.0); }
fn dd(k: u32) -> f32 {
  let l = select(0u, k - 1u, k > 0u);
  let r = min(k + 1u, u.n - 1u);
  return max(0.5 * abs(labels[r] - labels[l]), 1e-4);
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.vw || id.y >= u.vh) { return; }
  let p = id.y * u.vw + id.x;
  let pt = vec2u(id.x, id.y);
  let rawRange = nrmV[p].w;
  if (u.n < 5u || rawRange < 0.022) { l2Half[p] = vec4f(0.0); return; }
  var best = -3.4e38; var vmin = 3.4e38; var vsum = 0.0; var wsum = 0.0; var k = 0u;
  let n4 = (u.n + 3u) >> 2u;
  for (var j4 = 0u; j4 < n4; j4++) {
    let v = L4(pt, j4);
    let base = j4 * 4u;
    let w0 = dd(base); vsum += v.x * w0; wsum += w0;
    if (v.x > best) { best = v.x; k = base; } vmin = min(vmin, v.x);
    if (base + 1u < u.n) { let w1 = dd(base + 1u); vsum += v.y * w1; wsum += w1; if (v.y > best) { best = v.y; k = base + 1u; } vmin = min(vmin, v.y); }
    if (base + 2u < u.n) { let w2 = dd(base + 2u); vsum += v.z * w2; wsum += w2; if (v.z > best) { best = v.z; k = base + 2u; } vmin = min(vmin, v.z); }
    if (base + 3u < u.n) { let w3 = dd(base + 3u); vsum += v.w * w3; wsum += w3; if (v.w > best) { best = v.w; k = base + 3u; } vmin = min(vmin, v.w); }
  }
  let d0 = labels[0u]; let dN = labels[u.n - 1u];
  let v0 = L1(pt, 0u); let vN = L1(pt, u.n - 1u);
  let nearFirst = d0 > dN;
  let th0 = select(0.98, 0.90, nearFirst);
  let thN = select(0.90, 0.98, nearFirst);
  let atStop = k == 0u || k == u.n - 1u
            || abs(labels[k] - d0) < 1e-4 || abs(labels[k] - dN) < 1e-4
            || best <= 0.0 || v0 >= th0 * best || vN >= thN * best;
  let aggConf1 = best / max(vsum / max(wsum, 1e-9), 1e-9);
  if (atStop || aggConf1 < 1.65) { l2Half[p] = vec4f(0.0); return; }

  let d = labels[k];
  let th = vmin + 0.50 * (best - vmin);
  let vkC = L1(pt, k); let vkL = L1(pt, k - 1u); let vkR = L1(pt, k + 1u);
  let sK1 = 0.25 * vkL + 0.5 * vkC + 0.25 * vkR;

  var kF = 0u; var vF = 0.0; var valF = 0.0; var scF = 0.0; var sLF = 0.0; var sRF = 0.0;
  var kN = 0u; var vN2 = 0.0; var valN = 0.0; var scN = 0.0; var sLN = 0.0; var sRN = 0.0;

  if (k + 2u < u.n) {
    var curL = (k + 1u) >> 2u; var curVec = L4(pt, curL);
    var vPrev = vkC; var vCur = vkR;
    var sPrev2 = sK1; var sPrev = sK1;
    var inBasin = true; var vMin = sK1;
    for (var j = k + 1u; j < u.n; j++) {
      let ni = min(j + 1u, u.n - 1u);
      let nl = ni >> 2u;
      if (nl != curL) { curL = nl; curVec = L4(pt, curL); }
      let vNext = curVec[ni & 3u];
      let sCur = 0.25 * vPrev + 0.5 * vCur + 0.25 * vNext;
      if (j == k + 1u) {
        if (sCur <= th && sCur > sK1) { inBasin = false; }
        vMin = min(vMin, sCur); sPrev = sCur;
      } else {
        if (!inBasin && sPrev >= sPrev2 && sPrev >= sCur) {
          let cand = j - 1u; let dc = labels[cand];
          if (abs(dc - d) >= 0.5) {
            let sc = sPrev - vMin;
            if (dc < d) { if (sc > scF) { scF = sc; kF = cand; vF = sPrev; valF = vMin; sLF = sPrev2; sRF = sCur; } }
            else { if (sc > scN) { scN = sc; kN = cand; vN2 = sPrev; valN = vMin; sLN = sPrev2; sRN = sCur; } }
          }
        }
        if (inBasin && sCur <= th && sCur > sPrev) { inBasin = false; }
        vMin = min(vMin, sCur); sPrev2 = sPrev; sPrev = sCur;
      }
      vPrev = vCur; vCur = vNext;
    }
  }
  if (k >= 2u) {
    var curL = (k - 1u) >> 2u; var curVec = L4(pt, curL);
    var vPrev = vkC; var vCur = vkL;
    var sPrev2 = sK1; var sPrev = sK1;
    var inBasin = true; var vMin = sK1;
    for (var j = k - 1u; ; j--) {
      let ni = select(0u, j - 1u, j > 0u);
      let nl = ni >> 2u;
      if (nl != curL) { curL = nl; curVec = L4(pt, curL); }
      let vNext = curVec[ni & 3u];
      let sCur = 0.25 * vPrev + 0.5 * vCur + 0.25 * vNext;
      if (j == k - 1u) {
        if (sCur <= th && sCur > sK1) { inBasin = false; }
        vMin = min(vMin, sCur); sPrev = sCur;
      } else {
        if (!inBasin && sPrev >= sPrev2 && sPrev >= sCur) {
          let cand = j + 1u; let dc = labels[cand];
          if (abs(dc - d) >= 0.5) {
            let sc = sPrev - vMin;
            if (dc < d) { if (sc > scF) { scF = sc; kF = cand; vF = sPrev; valF = vMin; sLF = sCur; sRF = sPrev2; } }
            else { if (sc > scN) { scN = sc; kN = cand; vN2 = sPrev; valN = vMin; sLN = sCur; sRN = sPrev2; } }
          }
        }
        if (inBasin && sCur <= th && sCur > sPrev) { inBasin = false; }
        vMin = min(vMin, sCur); sPrev2 = sPrev; sPrev = sCur;
      }
      vPrev = vCur; vCur = vNext;
      if (j == 0u) { break; }
    }
  }

  let invS = 1.0 / max(sK1 - vmin, 1e-9);
  var useF = false;
  if (kF > 0u) {
    let rF = (vF - vmin) * invS;
    let pF = (vF - valF) / max(vF - vmin, 1e-9);
    let stF = abs(labels[kF] - d0) < 1e-4 || abs(labels[kF] - dN) < 1e-4
            || select(vN >= 0.90 * vF, v0 >= 0.90 * vF, kF < k);
    useF = !stF && rF >= 0.12 && pF >= 0.18 && (rawRange * rF) >= 0.005;
  }
  var useN = false;
  if (!useF && kN > 0u) {
    let rN = (vN2 - vmin) * invS;
    let pN = (vN2 - valN) / max(vN2 - vmin, 1e-9);
    let stN = abs(labels[kN] - d0) < 1e-4 || abs(labels[kN] - dN) < 1e-4
            || select(vN >= 0.90 * vN2, v0 >= 0.90 * vN2, kN < k);
    useN = !stN && rN >= 0.15 && pN >= 0.25 && (rawRange * rN) >= 0.007;
  }
  if (!useF && !useN) { l2Half[p] = vec4f(0.0); return; }
  let k2 = select(kN, kF, useF);
  let v2 = select(vN2, vF, useF);
  let val2 = select(valN, valF, useF);
  let sL2 = select(sLN, sLF, useF);
  let sR2 = select(sRN, sRF, useF);
  let pDen = sL2 - 2.0 * v2 + sR2;
  let delta = select(0.0, clamp(0.5 * (sL2 - sR2) / pDen, -0.5, 0.5), pDen < -1e-7);
  let k2f = f32(k2) + delta;
  let d2Raw = select(
    mix(labels[k2], labels[k2 - 1u], -delta),
    mix(labels[k2], labels[k2 + 1u], delta),
    delta >= 0.0
  );
  let conf2 = min(10.0, 1.25 * (v2 / max(val2, 1e-6)));
  l2Half[p] = vec4f(d2Raw, conf2, k2f, 0.0);
}`,
  },
  // Full-res primary peak + hardware-bilinear layer-2 RGB sampling & needle-pollution cleanup.
  peak: {
    layout: ["tex-a", "tex-a", "samp", "ro", "ro", "ro", "ro", "ro", "rw", "rw", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var rgbVol: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> nrmV: array<vec4f>;
@group(0) @binding(4) var<storage, read> labels: array<f32>;
@group(0) @binding(5) var<storage, read> xform: array<vec4f>;
@group(0) @binding(6) var<storage, read> aif: array<vec2f>;
@group(0) @binding(7) var<storage, read> l2Half: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> dio: array<f32>;
@group(0) @binding(9) var<storage, read_write> conf: array<f32>;
@group(0) @binding(10) var<storage, read_write> layer2: array<vec2u>;
struct U { w: u32, h: u32, vw: u32, vh: u32, n: u32, qscale: f32, rim: f32, invW: f32, invH: f32 }
@group(0) @binding(11) var<uniform> u: U;
fn V(uv: vec2f, k: u32) -> f32 { return textureSampleLevel(vol, samp, uv, k >> 2u, 0.0)[k & 3u]; }
fn sampleRgb(uv: vec2f, kf: f32, n4: u32) -> vec3f {
  let lf = clamp(kf * 0.25, 0.0, f32(n4 - 1u));
  let l0 = u32(floor(lf));
  let l1 = min(l0 + 1u, n4 - 1u);
  return mix(textureSampleLevel(rgbVol, samp, uv, l0, 0.0).rgb, textureSampleLevel(rgbVol, samp, uv, l1, 0.0).rgb, lf - f32(l0));
}
${FIELD_CURVATURE}
${FWHM_CENTROID((j) => `V(p0, ${j})`)}
var<workgroup> safeBox: vec4f;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
  let maxX = f32(u.w - 1u) - u.rim; let maxY = f32(u.h - 1u) - u.rim;
  if (li == 0u) {
    var xLo = 0.0; var xHi = f32(u.w - 1u); var yLo = 0.0; var yHi = f32(u.h - 1u);
    for (var j = 0u; j < u.n; j++) {
      let tr = xform[j]; let a = max(tr.x, 0.5); let ab = abs(tr.y);
      let tx = tr.z * u.qscale; let ty = tr.w * u.qscale;
      let invA = 1.0 / a;
      let rxPad = ab * cy; let ryPad = ab * cx;
      xLo = max(xLo, cx + (u.rim - cx - tx + rxPad) * invA);
      xHi = min(xHi, cx + (maxX - cx - tx - rxPad) * invA);
      yLo = max(yLo, cy + (u.rim - cy - ty + ryPad) * invA);
      yHi = min(yHi, cy + (maxY - cy - ty - ryPad) * invA);
    }
    safeBox = vec4f(xLo, xHi, yLo, yHi);
  }
  workgroupBarrier();
  if (id.x >= u.w || id.y >= u.h) { return; }
  let p = id.y * u.w + id.x;
  let fx = f32(id.x); let fy = f32(id.y);
  var oob = false;
  if (fx < safeBox.x || fx > safeBox.y || fy < safeBox.z || fy > safeBox.w) {
    let dx = fx - cx; let dy = fy - cy;
    for (var j = 0u; j < u.n; j++) {
      let tr = xform[j];
      let wx = cx + tr.x * dx - tr.y * dy + tr.z * u.qscale;
      let wy = cy + tr.y * dx + tr.x * dy + tr.w * u.qscale;
      if (wx < u.rim || wx > maxX || wy < u.rim || wy > maxY) { oob = true; break; }
    }
  }
  let uv = vec2f((fx + 0.5) * u.invW, (fy + 0.5) * u.invH);
  var best = -3.4e38; var vmin = 3.4e38; var k = 0u;
  let n4 = (u.n + 3u) >> 2u;
  for (var j4 = 0u; j4 < n4; j4++) {
    let v = max(textureSampleLevel(vol, samp, uv, j4, 0.0), vec4f(0.0));
    let base = j4 * 4u;
    if (v.x > best) { best = v.x; k = base; } vmin = min(vmin, v.x);
    if (base + 1u < u.n) { if (v.y > best) { best = v.y; k = base + 1u; } vmin = min(vmin, v.y); }
    if (base + 2u < u.n) { if (v.z > best) { best = v.z; k = base + 2u; } vmin = min(vmin, v.z); }
    if (base + 3u < u.n) { if (v.w > best) { best = v.w; k = base + 3u; } vmin = min(vmin, v.w); }
  }
  let d = fwhmCentroid(uv, k, u.n, best, vmin);
  let d0 = labels[0u]; let dN = labels[u.n - 1u];
  let v0 = max(V(uv, 0u), 0.0); let vN = max(V(uv, u.n - 1u), 0.0);
  let nearFirst = d0 > dN;
  let th0 = select(0.98, 0.90, nearFirst);
  let thN = select(0.90, 0.98, nearFirst);
  let atStop = k == 0u || k == u.n - 1u
            || abs(labels[k] - d0) < 1e-4 || abs(labels[k] - dN) < 1e-4
            || best <= 0.0 || v0 >= th0 * best || vN >= thN * best;
  let cfx = clamp((fx + 0.5) * f32(u.vw) * u.invW - 0.5, 0.0, f32(u.vw - 1u));
  let cfy = clamp((fy + 0.5) * f32(u.vh) * u.invH - 0.5, 0.0, f32(u.vh - 1u));
  let x0 = u32(cfx); let y0 = u32(cfy);
  let x1 = min(x0 + 1u, u.vw - 1u); let y1 = min(y0 + 1u, u.vh - 1u);
  let ax = cfx - f32(x0); let ay = cfy - f32(y0);
  let n00 = nrmV[y0 * u.vw + x0]; let n10 = nrmV[y0 * u.vw + x1];
  let n01 = nrmV[y1 * u.vw + x0]; let n11 = nrmV[y1 * u.vw + x1];
  let c = mix(mix(n00.z, n10.z, ax), mix(n01.z, n11.z, ax), ay);
  let rawSpan = mix(mix(n00.w, n10.w, ax), mix(n01.w, n11.w, ax), ay);
  let cGated = c * clamp((rawSpan - 0.004) / 0.008, 0.0, 1.0);
  dio[p] = fieldCurve(d, id.x, id.y, u.w, u.h);
  conf[p] = select(cGated, 0.0, oob || atStop);

  // Combine half-res secondary peak with full-res rgbVol lookup & raw-AIF foreground-pollution check.
  var outL2 = vec2u(0u, 0u);
  if (!oob && !atStop) {
    let vx = u32(clamp(floor((fx + 0.5) * f32(u.vw) * u.invW), 0.0, f32(u.vw - 1u)));
    let vy = u32(clamp(floor((fy + 0.5) * f32(u.vh) * u.invH), 0.0, f32(u.vh - 1u)));
    let l2 = l2Half[vy * u.vw + vx];
    let kAif = min((bitcast<u32>(aif[p].y) >> 24u), u.n - 1u);
    let aifPolluted = labels[kAif] > d + 0.5;
    if (l2.x > 0.0 && abs(l2.x - d) >= 0.5) {
      let d2 = fieldCurve(l2.x, id.x, id.y, u.w, u.h);
      let u0 = pack2x16float(vec2f(d2, l2.y));
      if (l2.x < d) {
        // Layer 2 is behind primary (see-through): sample background RGB at k2f (alpha=0).
        outL2 = vec2u(u0, pack4x8unorm(vec4f(sampleRgb(uv, l2.z, n4), 0.0)));
      } else if (aifPolluted) {
        // Primary is background, layer 2 is in-front needle, and raw AIF already holds the needle:
        // store clean background RGB at k1 in layer2.y with alpha=1 flag.
        outL2 = vec2u(u0, pack4x8unorm(vec4f(sampleRgb(uv, f32(k), n4), 1.0)));
      } else {
        // Primary is background and AIF is clean background: store layer-2 foreground RGB at k2f.
        outL2 = vec2u(u0, pack4x8unorm(vec4f(sampleRgb(uv, l2.z, n4), 0.0)));
      }
    } else if (aifPolluted) {
      // Unimodal background pixel whose raw-SML AIF was polluted by a thin foreground needle tip:
      // keep layer2 depth/conf = 0 (zero flat-stack FP) while supplying clean k1 RGB for bg view.
      outL2 = vec2u(0u, pack4x8unorm(vec4f(sampleRgb(uv, f32(k), n4), 1.0)));
    }
  }
  layer2[p] = outL2;
}`,
  },
  // Pack 4-byte RGBA words from aif into a tightly packed 3-byte RGB stream on GPU.
  packRGB3: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> aif: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> rgb3: array<u32>;
struct U { nWords: u32, N: u32 }
@group(0) @binding(2) var<uniform> u: U;
fn getByte(bi: u32) -> u32 {
  let p = bi / 3u; if (p >= u.N) { return 0u; }
  let pk = bitcast<u32>(aif[p].y);
  return (pk >> ((bi - p * 3u) * 8u)) & 255u;
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let wi = id.x; if (wi >= u.nWords) { return; }
  let b0 = wi * 4u;
  rgb3[wi] = getByte(b0) | (getByte(b0 + 1u) << 8u) | (getByte(b0 + 2u) << 16u) | (getByte(b0 + 3u) << 24u);
}`,
  },
};

// ------------------------------------------------------------------------------------ engine
const LAYOUT = {
  tex: { texture: { sampleType: "float" } },
  "tex-a": { texture: { sampleType: "float", viewDimension: "2d-array" } },
  "tex-ext": { externalTexture: {} },
  samp: { sampler: { type: "filtering" } },
  "st-rgba8": { storageTexture: { access: "write-only", format: "rgba8unorm" } },
  "st-rgba16f": { storageTexture: { access: "write-only", format: "rgba16float" } },
  "st-rgba16f-a": { storageTexture: { access: "write-only", format: "rgba16float", viewDimension: "2d-array" } },
  ro: { buffer: { type: "read-only-storage" } },
  rw: { buffer: { type: "storage" } },
  uni: { buffer: { type: "uniform" } },
};

const F16 = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 32768 ? -1 : 1;
  F16[h] = e === 0 ? s * (m / 1024) * 6.103515625e-5 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * (2 ** (e - 15));
}

function destroyPool(pool) {
  if (!pool) return;
  for (const b of pool.res) b.destroy();
  pool.src?.destroy();
  pool.vol?.destroy();
  pool.rgbVol?.destroy();
}

export async function createDff() {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const device = await adapter.requestDevice();
  device.lost.then((i) => console.error("WebGPU device lost:", i.message));
  device.onuncapturederror = (e) => console.error("WebGPU:", e.error.message);
  const pipes = {};
  for (const [name, s] of Object.entries(SHADERS)) {
    const layout = device.createBindGroupLayout({
      entries: s.layout.map((t, i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, ...LAYOUT[t] })),
    });
    const module = device.createShaderModule({ code: s.code, label: name });
    pipes[name] = {
      layout,
      pipeline: device.createComputePipeline({
        label: name,
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: "main" },
      }),
    };
  }
  const linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const shared = { linearSampler, stage: null, stageSize: 0, stageBusy: false, pool: null, poolBusy: false };
  return { device, info: adapter.info, begin: (opts) => new Session(device, pipes, shared, { ...DEFAULTS, ...opts }) };
}

const U = GPUBufferUsage;

class Session {
  constructor(device, pipes, shared, o) {
    Object.assign(this, {
      device, pipes, shared, o, n: 0, pushMs: 0, cap: 0, cap4: 0, xfCap: 0,
      res: [], noExt: false, ownsPool: false, oomFailed: false, decidedCleared: false,
    });
  }

  buf(size, usage = U.STORAGE | U.COPY_SRC | U.COPY_DST, list = this.res) {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
    list.push(b);
    return b;
  }

  /** Uniform buffer from a format string ("u" u32, "i" i32, "f" f32) and values. */
  uni(fmt, vals, b = null, list = this.res) {
    const ab = new ArrayBuffer(Math.ceil((fmt.length * 4) / 16) * 16), dv = new DataView(ab);
    [...fmt].forEach((c, i) => (c === "f" ? dv.setFloat32 : c === "i" ? dv.setInt32 : dv.setUint32).call(dv, i * 4, vals[i], true));
    b ??= this.buf(ab.byteLength, U.UNIFORM | U.COPY_DST, list);
    this.device.queue.writeBuffer(b, 0, ab);
    return b;
  }

  bg(name, resources) {
    const { layout } = this.pipes[name];
    return this.device.createBindGroup({
      layout,
      entries: resources.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
  }

  dispatch(pass, name, group, x, y = 1, z = 1) {
    pass.setPipeline(this.pipes[name].pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y, z);
  }

  async read(src, size, offset = 0) {
    const b = this.device.createBuffer({ size, usage: U.MAP_READ | U.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, offset, b, 0, size);
    this.device.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const out = b.getMappedRange().slice(0);
    b.destroy();
    return out;
  }

  async alloc(W, H) {
    const o = this.o, B = 1 << o.halvings;
    const w = Math.floor(W / B), h = Math.floor(H / B), qw = Math.floor(W / 4), qh = Math.floor(H / 4);
    const vShift = o.halvings === 0 ? 1 : 0; // Nyquist half-res focus volume at full-res output
    const vSub = 1 << vShift;
    const vw = Math.ceil(w / vSub), vh = Math.ceil(h / vSub), vN = vw * vh;
    const N = w * h;
    const key = `${W}x${H}x${B}`;
    const winR = Math.max(1, o.win >> (o.halvings + vShift));
    const agg = o.aggR > 0 ? Math.max(1, Math.round(o.aggR * (2 ** (1 - o.halvings)) / vSub)) : 0;
    Object.assign(this, {
      W, H, B, w, h, vw, vh, vN, vShift, vSub, qw, qh, N,
      qscale: 4 / B, vqscale: 4 / (B * vSub), poolKey: key, winR, agg, decidedCleared: false,
    });

    const shd = this.shared;
    if (!shd.poolBusy && shd.pool && shd.pool.key === key) {
      shd.poolBusy = true;
      this.ownsPool = true;
      const p = shd.pool;
      Object.assign(this, {
        res: p.res,
        m0: p.m0, tmp1: p.tmp1, sBuf: p.sBuf, q: p.q, qt: p.qt, st: p.st,
        aif: p.aif, dio: p.dio, conf: p.conf, layer2: p.layer2, rgbOut: p.rgbOut, decided: p.decided,
        nrmV: p.nrmV, aggTmp: p.aggTmp,
        xform: p.xform, labels: p.labels, xfCap: p.xfCap,
        src: p.src, srcView: p.srcView,
        vol: p.vol, volArr: p.volArr, volLayers: p.volLayers,
        rgbVol: p.rgbVol, rgbVolArr: p.rgbVolArr, rgbVolLayers: p.rgbVolLayers,
        cap: p.cap, cap4: p.cap4,
        lastAgg: p.lastAgg, u: p.u, g: p.g, out: null,
      });
      await this.grow(Math.max(4, o.frames || 40));
      return;
    }

    if (!shd.poolBusy) {
      if (shd.pool) { destroyPool(shd.pool); shd.pool = null; }
      shd.poolBusy = true;
      this.ownsPool = true;
    }

    this.device.pushErrorScope("out-of-memory");
    this.m0 = this.buf(vN * 4);
    this.tmp1 = this.buf(vN * 4);
    this.sBuf = [this.buf(vN * 4), this.buf(vN * 4), this.buf(vN * 4), this.buf(vN * 4)];
    this.q = this.buf(qw * qh * 4); this.qt = this.buf(qw * qh * 4);
    this.st = [this.buf(qw * qh * 4), this.buf(qw * qh * 4)];
    this.aif = this.buf(N * 8);
    this.dio = this.buf(N * 4);
    this.conf = this.buf(N * 4);
    this.layer2 = this.buf(N * 8);
    this.rgbOut = this.buf(Math.ceil((N * 3) / 4) * 4);
    this.nrmV = this.buf(vN * 16);
    this.aggTmp = this.buf(vN * 16);
    this.decided = null;
    this.out = null;
    this.xfCap = 1024;
    this.xform = this.buf(this.xfCap * 16);
    this.labels = this.buf(this.xfCap * 4);
    const m = 0.12;
    this.u = {
      measureQ1: this.uni("uuuuuu", [w, h, vw, vh, qw, qh]),
      measure: this.uni("uuuuu", [vw, vh, W, H, B]),
      quarter: this.uni("uu", [qw, qh]),
      qdim: this.uni("uu", [qw, qh]),
      gnAlign: this.uni("uuuuuuu", [qw, qh, Math.floor(qw * m), Math.floor(qw * (1 - m)), Math.floor(qh * m), Math.floor(qh * (1 - m)), 0]),
      frame: this.uni("uuiuf", [vw, vh, winR, 0, this.vqscale]),
      sharpest: this.uni("uuuuuuuuu", [w, h, W, H, vw, vh, 0, B, vShift]),
      storeRgb: this.uni("uuuuuu", [vw, vh, W, H, 0, B * vSub]),
      packFull: this.uni("uuu", [vw, vh, 4]),
      packTail: this.uni("uuu", [vw, vh, 1]),
      normVol: this.uni("uuuu", [vw, vh, 0, o.norm ? 1 : 0]),
      peak2: this.uni("uuuu", [vw, vh, 0, 0]),
      peak: this.uni("uuuuuffff", [w, h, vw, vh, 0, this.qscale, Math.max(2, winR * vSub), 1 / (vw * vSub), 1 / (vh * vSub)]),
      packRgb: this.uni("uu", [Math.ceil((N * 3) / 4), N]),
      aggLayer: [],
    };
    this.g = {
      blurX: this.bg("blurX13", [this.q, this.qt, this.u.qdim]),
      blurYGrad: [
        this.bg("blurYGrad", [this.qt, this.st[0], this.u.qdim]),
        this.bg("blurYGrad", [this.qt, this.st[1], this.u.qdim]),
      ],
      gnAlign: [
        this.bg("gnAlign", [this.st[1], this.st[0], this.xform, this.u.gnAlign]),
        this.bg("gnAlign", [this.st[0], this.st[1], this.xform, this.u.gnAlign]),
      ],
      rescaleH: this.bg("rescaleH", [this.m0, this.xform, this.tmp1, this.u.frame]),
      storeV: [0, 1, 2, 3].map((i) => this.bg("storeV", [this.tmp1, this.sBuf[i], this.u.frame])),
      packRgb: this.bg("packRGB3", [this.aif, this.rgbOut, this.u.packRgb]),
    };
    const oom = await this.device.popErrorScope();
    if (oom) { this.oomFailed = true; this.free(); throw new Error(`WebGPU out of memory: ${oom.message}`); }
    await this.grow(Math.max(4, o.frames || 40));
  }

  ensureSrc2d() {
    if (!this.src) {
      this.src = this.device.createTexture({
        size: [this.W, this.H], format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.srcView = this.src.createView();
    }
    return this.srcView;
  }

  /** Room for at least n frames in the half-res 4-slice-packed focus & RGB keyframe volumes. */
  async grow(n) {
    if (n <= this.cap) return;
    const cap = Math.ceil(Math.max(n, Math.ceil(this.cap * 1.5)) / 4) * 4;
    const cap4 = cap >> 2;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    this.device.pushErrorScope("out-of-memory");
    const vol = this.device.createTexture({ size: [this.vw, this.vh, cap4], format: "rgba16float", usage });
    const rgbVol = this.device.createTexture({ size: [this.vw, this.vh, cap4], format: "rgba8unorm", usage });
    const oom = await this.device.popErrorScope();
    if (oom) { vol.destroy(); rgbVol.destroy(); this.oomFailed = true; this.free(); throw new Error(`WebGPU out of memory (${this.vw}x${this.vh}x${cap4}): ${oom.message}`); }
    if (this.cap4) {
      const done4 = Math.ceil(this.n / 4);
      if (done4 > 0) {
        const layers = Math.min(done4, this.cap4);
        const enc = this.device.createCommandEncoder();
        enc.copyTextureToTexture({ texture: this.vol }, { texture: vol }, [this.vw, this.vh, layers]);
        enc.copyTextureToTexture({ texture: this.rgbVol }, { texture: rgbVol }, [this.vw, this.vh, layers]);
        this.device.queue.submit([enc.finish()]);
      }
      this.vol.destroy();
      this.rgbVol.destroy();
    }
    const volLayers = Array.from({ length: cap4 }, (_, l) => vol.createView({ dimension: "2d", baseArrayLayer: l, arrayLayerCount: 1 }));
    const volArr = vol.createView({ dimension: "2d-array" });
    const rgbVolLayers = Array.from({ length: cap4 }, (_, l) => rgbVol.createView({ dimension: "2d", baseArrayLayer: l, arrayLayerCount: 1 }));
    const rgbVolArr = rgbVol.createView({ dimension: "2d-array" });
    Object.assign(this, { vol, volArr, volLayers, rgbVol, rgbVolArr, rgbVolLayers, cap, cap4 });

    const inv2s2 = this.agg > 0 ? 1 / (2 * (0.55 * this.agg) ** 2) : 0;
    while (this.u.aggLayer.length < cap4) {
      const l = this.u.aggLayer.length;
      this.u.aggLayer.push(this.uni("uuiuf", [this.vw, this.vh, this.agg, l, inv2s2]));
    }
    this.lastAgg = this.agg;
    this.g.packFull = volLayers.map((lv) => this.bg("packVol4", [this.sBuf[0], this.sBuf[1], this.sBuf[2], this.sBuf[3], lv, this.u.packFull]));
    this.g.packTail = volLayers.map((lv) => this.bg("packVol4", [this.sBuf[0], this.sBuf[1], this.sBuf[2], this.sBuf[3], lv, this.u.packTail]));
    this.g.normVol = this.bg("normVol", [volArr, this.labels, this.nrmV, this.u.normVol]);
    this.g.gaussH4 = Array.from({ length: cap4 }, (_, l) => this.bg("gaussH4", [volArr, this.nrmV, this.aggTmp, this.u.aggLayer[l]]));
    this.g.gaussV4 = Array.from({ length: cap4 }, (_, l) => this.bg("gaussV4", [this.aggTmp, volArr, this.u.aggLayer[l]]));
    this.g.peak2 = this.bg("peak2", [volArr, this.nrmV, this.labels, this.aggTmp, this.u.peak2]);
    this.g.peak = this.bg("peak", [volArr, rgbVolArr, this.shared.linearSampler, this.nrmV, this.labels, this.xform, this.aif, this.aggTmp, this.dio, this.conf, this.layer2, this.u.peak]);

    if (cap > this.xfCap) {
      const newCap = cap;
      const xform = this.buf(newCap * 16), labels = this.buf(newCap * 4);
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.xform, 0, xform, 0, this.n * 16);
      this.device.queue.submit([enc.finish()]);
      Object.assign(this, { xform, labels, xfCap: newCap });
      this.g.gnAlign = [
        this.bg("gnAlign", [this.st[1], this.st[0], this.xform, this.u.gnAlign]),
        this.bg("gnAlign", [this.st[0], this.st[1], this.xform, this.u.gnAlign]),
      ];
      this.g.rescaleH = this.bg("rescaleH", [this.m0, this.xform, this.tmp1, this.u.frame]);
      this.g.normVol = this.bg("normVol", [volArr, this.labels, this.nrmV, this.u.normVol]);
      this.g.peak2 = this.bg("peak2", [volArr, this.nrmV, this.labels, this.aggTmp, this.u.peak2]);
      this.g.peak = this.bg("peak", [volArr, rgbVolArr, this.shared.linearSampler, this.nrmV, this.labels, this.xform, this.aif, this.aggTmp, this.dio, this.conf, this.layer2, this.u.peak]);
    }
  }

  /** Align and focus-measure one frame (ImageBitmap, VideoFrame, canvas...). Returns the count. */
  async push(image) {
    const t0 = performance.now();
    const W = image.width ?? image.displayWidth, H = image.height ?? image.displayHeight;
    if (!this.m0) await this.alloc(W, H);
    else if (this.n === 0 && (this.W !== W || this.H !== H)) { this.free(); await this.alloc(W, H); }
    const k = this.n, d = this.device;
    await this.grow(k + 1);

    let srcRes = null, vf = null, sfx = "";
    if (!this.noExt && typeof VideoFrame === "function") {
      try {
        if (image instanceof VideoFrame) {
          srcRes = d.importExternalTexture({ source: image });
        } else {
          vf = new VideoFrame(image, { timestamp: k * 33333 });
          srcRes = d.importExternalTexture({ source: vf });
        }
      } catch {
        vf?.close(); vf = null;
        this.noExt = true;
      }
    }
    if (!srcRes) {
      sfx = "2d";
      srcRes = this.ensureSrc2d();
      d.queue.copyExternalImageToTexture({ source: image }, { texture: this.src }, [this.W, this.H]);
    }

    const m = 0.12;
    this.uni("uuuuuuu", [this.qw, this.qh, Math.floor(this.qw * m), Math.floor(this.qw * (1 - m)), Math.floor(this.qh * m), Math.floor(this.qh * (1 - m)), k], this.u.gnAlign);
    this.uni("uuiuf", [this.vw, this.vh, this.winR, k, this.vqscale], this.u.frame);
    this.uni("uuuuuuuuu", [this.w, this.h, this.W, this.H, this.vw, this.vh, k, this.B, this.vShift], this.u.sharpest);

    const g16 = (v) => Math.ceil(v / 16);
    const gV = Math.ceil((Math.ceil(this.vh / SEG) * this.vw) / 64);
    const lane = k & 3, layer = k >> 2;
    if (lane === 0) this.uni("uuuuuu", [this.vw, this.vh, this.W, this.H, k, this.B * this.vSub], this.u.storeRgb);
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();

    if (this.B === 1) {
      const mName = "measureQ1" + sfx;
      this.dispatch(pass, mName, this.bg(mName, [srcRes, this.m0, this.q, this.u.measureQ1]), g16(this.w), g16(this.h));
    } else {
      const mName = "measure" + sfx, qName = "quarter" + sfx;
      this.dispatch(pass, mName, this.bg(mName, [srcRes, this.m0, this.u.measure]), g16(this.vw), g16(this.vh));
      this.dispatch(pass, qName, this.bg(qName, [srcRes, this.q, this.u.quarter]), g16(this.qw), g16(this.qh));
    }
    this.dispatch(pass, "blurX13", this.g.blurX, g16(this.qw), g16(this.qh));
    this.dispatch(pass, "blurYGrad", this.g.blurYGrad[k & 1], g16(this.qw), g16(this.qh));
    this.dispatch(pass, "gnAlign", this.g.gnAlign[k & 1], 1);
    this.dispatch(pass, "rescaleH", this.g.rescaleH, Math.ceil(this.vw / 128), this.vh);
    this.dispatch(pass, "storeV", this.g.storeV[lane], gV);
    if (lane === 0) {
      const rName = "storeRgb" + sfx;
      this.dispatch(pass, rName, this.bg(rName, [srcRes, this.shared.linearSampler, this.xform, this.rgbVolLayers[layer], this.u.storeRgb]), g16(this.vw), g16(this.vh));
    }
    if (lane === 3) {
      this.dispatch(pass, "packVol4", this.g.packFull[layer], g16(this.vw), g16(this.vh));
    }
    const sName = "sharpest" + sfx;
    this.dispatch(pass, sName, this.bg(sName, [srcRes, this.shared.linearSampler, this.xform, this.sBuf[lane], this.aif, this.u.sharpest]), g16(this.w), g16(this.h));
    pass.end();
    d.queue.submit([enc.finish()]);
    vf?.close();
    this.n++;
    this.pushMs += performance.now() - t0;
    return this.n;
  }

  /** Pixels decided so far (each returned once), with depth from `labels` (1/m per frame so far)
   *  and all-in-focus colour: { w, h, px, z, rgb }. */
  async takeDecided(labels, r = 3, drop = 0.6, minConf = 2.0) {
    const empty = { w: this.w, h: this.h, px: new Uint32Array(0), z: new Float32Array(0), rgb: new Uint8Array(0) };
    if (this.n <= r) return empty;
    const d = this.device;
    this.decided ??= this.buf(this.N * 4);
    this.out ??= this.buf(16 + this.N * 16, U.STORAGE | U.COPY_SRC | U.COPY_DST, []);
    d.queue.writeBuffer(this.labels, 0, new Float32Array(labels));
    const u = this.uni("uuuuuuuff", [this.w, this.h, this.vw, this.vh, this.vShift, this.n, r, drop, minConf], null, []);
    const enc = d.createCommandEncoder();
    if (!this.decidedCleared) { enc.clearBuffer(this.decided); this.decidedCleared = true; }
    enc.clearBuffer(this.out, 0, 16);
    const pass = enc.beginComputePass();
    const rem = this.n & 3;
    if (rem > 0) {
      this.uni("uuu", [this.vw, this.vh, rem], this.u.packTail);
      this.dispatch(pass, "packVol4", this.g.packTail[this.n >> 2], Math.ceil(this.vw / 16), Math.ceil(this.vh / 16));
    }
    this.dispatch(
      pass, "decide",
      this.bg("decide", [this.volArr, this.decided, this.labels, this.aif, this.out, u]),
      Math.ceil(this.w / 16), Math.ceil(this.h / 16)
    );
    pass.end();
    d.queue.submit([enc.finish()]);
    const count = new Uint32Array(await this.read(this.out, 4))[0];
    u.destroy();
    if (!count) return empty;
    const raw = new Uint32Array(await this.read(this.out, count * 16, 16));
    const px = new Uint32Array(count), z = new Float32Array(count), rgb = new Uint8Array(count * 3);
    const f = new Float32Array(raw.buffer);
    for (let i = 0; i < count; i++) {
      px[i] = raw[i * 4]; z[i] = f[i * 4 + 1];
      const c = raw[i * 4 + 2];
      rgb[i * 3] = c & 255; rgb[i * 3 + 1] = (c >> 8) & 255; rgb[i * 3 + 2] = (c >> 16) & 255;
    }
    return { w: this.w, h: this.h, px, z, rgb };
  }

  /** Aggregation and peak with the final (lag-corrected) per-frame focus in 1/m. Returns buffers
   *  to the shared pool. diopter and conf are per measure pixel; colours are RGB bytes. */
  async finish(diopters) {
    const t0 = performance.now(), d = this.device, n = this.n, { w, h, vw, vh, vSub, N } = this;
    let tempStage = null, scopeOpen = false;
    const shd = this.shared;
    try {
      d.pushErrorScope("out-of-memory");
      scopeOpen = true;
      d.queue.writeBuffer(this.labels, 0, new Float32Array(diopters));
      this.out?.destroy(); this.out = null;
      const g16 = (v) => Math.ceil(v / 16);
      const n4 = Math.ceil(n / 4);
      const rim = Math.max(2, this.winR * vSub);

      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();

      const rem = n & 3;
      if (rem > 0) {
        this.uni("uuu", [vw, vh, rem], this.u.packTail);
        this.dispatch(pass, "packVol4", this.g.packTail[n >> 2], g16(vw), g16(vh));
      }

      this.uni("uuuu", [vw, vh, n, this.o.norm ? 1 : 0], this.u.normVol);
      this.dispatch(pass, "normVol", this.g.normVol, g16(vw), g16(vh));

      if (this.agg > 0) {
        if (this.lastAgg !== this.agg) {
          const inv2s2 = 1 / (2 * (0.55 * this.agg) ** 2);
          for (let l = 0; l < this.cap4; l++) this.uni("uuiuf", [vw, vh, this.agg, l, inv2s2], this.u.aggLayer[l]);
          this.lastAgg = this.agg;
        }
        const vgx = Math.ceil(vw / 128);
        for (let l = 0; l < n4; l++) {
          this.dispatch(pass, "gaussH4", this.g.gaussH4[l], vgx, vh);
          this.dispatch(pass, "gaussV4", this.g.gaussV4[l], g16(vw), g16(vh));
        }
      }

      this.uni("uuuu", [vw, vh, n, 0], this.u.peak2);
      this.dispatch(pass, "peak2", this.g.peak2, g16(vw), g16(vh));

      this.uni("uuuuuffff", [w, h, vw, vh, n, this.qscale, rim, 1 / (vw * vSub), 1 / (vh * vSub)], this.u.peak);
      this.dispatch(pass, "peak", this.g.peak, g16(w), g16(h));

      const rgbWords = Math.ceil((N * 3) / 4);
      this.dispatch(pass, "packRGB3", this.g.packRgb, Math.ceil(rgbWords / 256));
      pass.end();

      // Single staging readback for diopter, conf, packed RGB, packed layer2, and alignment scales.
      const oConf = N * 4, oRgb = N * 8, oL2 = oRgb + rgbWords * 4, oXf = oL2 + N * 8, totalBytes = oXf + n * 16;
      let stage;
      if (!shd.stageBusy) {
        shd.stageBusy = true;
        if (!shd.stage || shd.stageSize < totalBytes) {
          shd.stage?.destroy();
          shd.stage = d.createBuffer({ size: totalBytes, usage: U.MAP_READ | U.COPY_DST });
          shd.stageSize = totalBytes;
        }
        stage = shd.stage;
      } else {
        tempStage = d.createBuffer({ size: totalBytes, usage: U.MAP_READ | U.COPY_DST });
        stage = tempStage;
      }
      enc.copyBufferToBuffer(this.dio, 0, stage, 0, N * 4);
      enc.copyBufferToBuffer(this.conf, 0, stage, oConf, N * 4);
      enc.copyBufferToBuffer(this.rgbOut, 0, stage, oRgb, rgbWords * 4);
      enc.copyBufferToBuffer(this.layer2, 0, stage, oL2, N * 8);
      enc.copyBufferToBuffer(this.xform, 0, stage, oXf, n * 16);
      d.queue.submit([enc.finish()]);
      const oom = await d.popErrorScope();
      scopeOpen = false;
      if (oom) { this.oomFailed = true; throw new Error(`WebGPU out of memory in finish: ${oom.message}`); }

      await stage.mapAsync(GPUMapMode.READ);
      const map = stage.getMappedRange();
      const diopter = new Float32Array(N); diopter.set(new Float32Array(map, 0, N));
      const confOut = new Float32Array(N); confOut.set(new Float32Array(map, oConf, N));
      const colours = new Uint8Array(N * 3); colours.set(new Uint8Array(map, oRgb, N * 3));
      const l2Raw = new Uint32Array(map, oL2, N * 2);
      const diopter2 = new Float32Array(N), conf2 = new Float32Array(N), colours2 = new Uint8Array(N * 3);
      let bgColours = null;
      for (let p = 0; p < N; p++) {
        const u0 = l2Raw[p * 2], u1 = l2Raw[p * 2 + 1];
        if ((u0 | u1) === 0) continue;
        const p3 = p * 3;
        const isBgOverride = (u1 >>> 24) > 127;
        const r2 = u1 & 255, g2 = (u1 >> 8) & 255, b2 = (u1 >> 16) & 255;
        if (u0) {
          const d2 = F16[u0 & 0xffff];
          diopter2[p] = d2;
          conf2[p] = F16[u0 >>> 16];
          if (isBgOverride) {
            // Primary is background whose raw AIF was polluted by near layer2: swap into clean BG + FG.
            colours2[p3] = colours[p3]; colours2[p3 + 1] = colours[p3 + 1]; colours2[p3 + 2] = colours[p3 + 2];
            bgColours ??= new Uint8Array(colours);
            bgColours[p3] = r2; bgColours[p3 + 1] = g2; bgColours[p3 + 2] = b2;
          } else {
            colours2[p3] = r2; colours2[p3 + 1] = g2; colours2[p3 + 2] = b2;
            if (d2 < diopter[p] - 0.3) {
              bgColours ??= new Uint8Array(colours);
              bgColours[p3] = r2; bgColours[p3 + 1] = g2; bgColours[p3 + 2] = b2;
            }
          }
        } else if (isBgOverride) {
          bgColours ??= new Uint8Array(colours);
          bgColours[p3] = r2; bgColours[p3 + 1] = g2; bgColours[p3 + 2] = b2;
        }
      }
      const xf = new Float32Array(map, oXf, n * 4);
      const scales = new Float32Array(n);
      for (let k = 0; k < n; k++) scales[k] = Math.hypot(xf[k * 4], xf[k * 4 + 1]);
      stage.unmap();
      if (!tempStage) shd.stageBusy = false;

      return {
        w, h, diopter, diopterSmooth: diopter, conf: confOut, colours,
        diopter2, conf2, colours2, bgColours, scales,
        pushMs: this.pushMs, finishMs: performance.now() - t0,
      };
    } finally {
      if (scopeOpen) d.popErrorScope().catch(() => {});
      if (tempStage) tempStage.destroy();
      else if (shd.stageBusy) { try { shd.stage?.unmap(); } catch {} shd.stageBusy = false; }
      this.free();
    }
  }

  free() {
    this.out?.destroy(); this.out = null;
    if (this.ownsPool && !this.oomFailed && this.m0) {
      this.shared.pool = {
        key: this.poolKey, res: this.res,
        m0: this.m0, tmp1: this.tmp1, sBuf: this.sBuf, q: this.q, qt: this.qt, st: this.st,
        aif: this.aif, dio: this.dio, conf: this.conf, layer2: this.layer2, rgbOut: this.rgbOut, decided: this.decided,
        nrmV: this.nrmV, aggTmp: this.aggTmp,
        xform: this.xform, labels: this.labels, xfCap: this.xfCap,
        src: this.src, srcView: this.srcView,
        vol: this.vol, volArr: this.volArr, volLayers: this.volLayers,
        rgbVol: this.rgbVol, rgbVolArr: this.rgbVolArr, rgbVolLayers: this.rgbVolLayers,
        cap: this.cap, cap4: this.cap4,
        lastAgg: this.lastAgg, u: this.u, g: this.g,
      };
      this.shared.poolBusy = false;
      this.ownsPool = false;
    } else {
      for (const b of this.res) b.destroy();
      this.src?.destroy();
      this.vol?.destroy();
      this.rgbVol?.destroy();
      if (this.ownsPool) { this.shared.pool = null; this.shared.poolBusy = false; this.ownsPool = false; }
    }
    this.res = [];
    this.src = null; this.srcView = null;
    this.vol = null; this.volArr = null; this.volLayers = [];
    this.rgbVol = null; this.rgbVolArr = null; this.rgbVolLayers = [];
    this.g = null; this.u = null; this.m0 = null; this.cap = 0; this.cap4 = 0;
  }
}
