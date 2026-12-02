// Depth from focus on the GPU (WebGPU compute). tools/accuracy.mjs scores it on stored captures.
//
//   per frame, as it arrives
//     luma, modified Laplacian on the full-res frame (tiled, fused with quarter-res downsample)
//     breathing + optical-center shift: blurred gradient image at quarter res (fused blurY+grad),
//       single-dispatch 3-DOF Huber-IRLS Gauss-Newton alignment (scale, dx, dy) entirely on GPU
//     focus measure warped and box-summed (SML), packed 4 slices/layer into an rgba16float volume
//     all-in-focus image (colours and aggregation guide) from a 3x3 + SML focus measure
//     early points: pixels whose peak is clearly behind the sweep (streamed to the viewer)
//   at the end
//     per-pixel curve stats + normalisation with denoised guide unpacked from AIF RGB,
//     4-slice vectorised guided-filter aggregation (He et al.), diopter-space FWHM centroid peak,
//     isotropic colour-guided weighted median depth refinement, GPU-packed RGB readback
//
// The focus volume lives in a 4-slice-packed rgba16float texture array (halving VRAM and memory
// bandwidth vs r32float), pooled across sweeps. Core WebGPU 1.0 only (<= 16 KB workgroup memory,
// <= 8 storage buffers/stage, <= 4 storage textures/stage, <= 128 MB per buffer) so it runs
// identically on Pixel 9 / Mali-G715 and desktop WebGPU.

// Full resolution by default (halvings = 0: depth per pixel of the 1080x1920 stream). Radii are
// given at 540x960 (halvings = 1) and scaled with the measure resolution, so the aggregation
// covers the same part of the scene at any resolution.
// aggR 8 (16 px at full res): with a larger radius the guided filter spreads each depth jump at an
// object's outline into a ramp, which shows as sheets of points along the view rays.
export const DEFAULTS = { win: 6, halvings: 0, peakR: 6, aggR: 8, aggEps: 2e-3, norm: 1 };

const SEG = 64; // outputs per thread in the sliding-window vertical box filters

// Pixel 9 aspheric field-curvature correction: calibrated across 5 ArUco-anchored dead-leaves
// captures (0.36–1.03 m, 10–45 deg tilt, r^2 up to 1.31) plus tilted cutting-mat and desk scenes.
// Scales proportionally with diopter D and follows the multi-asphere gull-wing profile (peaking
// at r^2 = 0.40 and returning smoothly toward 1.0 in the extreme corners so edges don't bowl).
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
const FWHM_CENTROID = /* wgsl */ `
fn fwhmCentroid(x: u32, y: u32, k: u32, n: u32, best: f32, vmin: f32) -> f32 {
  let thresh = vmin + 0.50 * (best - vmin);
  let dd0 = 0.5 * abs(labels[min(k + 1u, n - 1u)] - labels[select(0u, k - 1u, k > 0u)]);
  var sw = max(best - thresh, 0.0) * dd0;
  var sd = sw * labels[k];
  for (var o = 1u; o <= k; o++) {
    let j = k - o;
    let v = max(V(x, y, j), 0.0);
    if (v <= thresh) { break; }
    let jL = select(0u, j - 1u, j > 0u); let jR = min(j + 1u, n - 1u);
    let w = (v - thresh) * (0.5 * abs(labels[jR] - labels[jL]));
    sw += w; sd += w * labels[j];
  }
  for (var j = k + 1u; j < n; j++) {
    let v = max(V(x, y, j), 0.0);
    if (v <= thresh) { break; }
    let jL = select(0u, j - 1u, j > 0u); let jR = min(j + 1u, n - 1u);
    let w = (v - thresh) * (0.5 * abs(labels[jR] - labels[jL]));
    sw += w; sd += w * labels[j];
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

// Source-texture helpers shared between the fast texture_external (VideoFrame) path and the
// texture_2d<f32> (copyExternalImageToTexture) fallback.
const SRC_DECL = (ext) => (ext ? "var src: texture_external;" : "var src: texture_2d<f32>;");
const SRC_LOAD = (ext, p) => (ext ? `textureLoad(src, ${p})` : `textureLoad(src, ${p}, 0)`);
const SRC_SAMPLE = (ext, uv) => (ext ? `textureSampleBaseClampToEdge(src, samp, ${uv})` : `textureSampleLevel(src, samp, ${uv}, 0.0)`);

// Build the per-source-type shaders (ext = true for texture_external, false for texture_2d<f32>).
function srcShaders(ext) {
  const srcT = ext ? "tex-ext" : "tex";
  const sfx = ext ? "" : "2d";
  return {
    // Full-res (B = 1): shared-memory tiled Modified Laplacian + fused 4x4 quarter-res downsample.
    ["measureQ1" + sfx]: {
      layout: [srcT, "rw", "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var<storage, read_write> m0: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
struct U { w: u32, h: u32, qw: u32, qh: u32 }
@group(0) @binding(3) var<uniform> u: U;
${LUMA}
var<workgroup> tile: array<f32, 324>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let bx = i32(wg.x * 16u) - 1; let by = i32(wg.y * 16u) - 1;
  let W = i32(u.w); let H = i32(u.h);
  for (var t = li; t < 324u; t += 256u) {
    let x = clamp(bx + i32(t % 18u), 0, W - 1); let y = clamp(by + i32(t / 18u), 0, H - 1);
    tile[t] = luma(${SRC_LOAD(ext, "vec2i(x, y)")});
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  if (gx < u.w && gy < u.h) {
    let idx = (lid.y + 1u) * 18u + (lid.x + 1u);
    let c = tile[idx];
    var ml = 0.0;
    if (gx > 0u && gy > 0u && gx < u.w - 1u && gy < u.h - 1u) {
      ml = abs(2.0 * c - tile[idx - 1u] - tile[idx + 1u]) + abs(2.0 * c - tile[idx - 18u] - tile[idx + 18u]);
    }
    // Weber-contrast normalisation stops bright highlights from overpowering dark silhouettes
    // across SML windows and reduces sensitivity to exposure/bellows brightness drift.
    m0[gy * u.w + gx] = ml / (c + 0.35);
  }
  if ((lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
    let qx = wg.x * 4u + (lid.x >> 2u); let qy = wg.y * 4u + (lid.y >> 2u);
    if (qx < u.qw && qy < u.qh) {
      var s = 0.0;
      let base = (lid.y + 1u) * 18u + (lid.x + 1u);
      for (var j = 0u; j < 4u; j++) { for (var i = 0u; i < 4u; i++) { s += tile[base + j * 18u + i]; } }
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
    // All-in-focus image, per frame: each pixel keeps the colour (full-res, hardware-filtered
    // from the source frame) of the frame where 0.35*sh3 + 0.65*sml is highest so far.
    // Guide luma is unpacked directly from aif.y during finish (no separate stats.w writes).
    ["sharpest" + sfx]: {
      layout: [srcT, "samp", "ro", "ro", "ro", "rw", "uni"],
      code: /* wgsl */ `
@group(0) @binding(0) ${SRC_DECL(ext)}
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read> m0: array<f32>;
@group(0) @binding(3) var<storage, read> xform: array<vec4f>;
@group(0) @binding(4) var<storage, read> smlBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> aif: array<vec2f>;
struct U { w: u32, h: u32, W: u32, H: u32, k: u32, B: u32, qscale: f32 }
@group(0) @binding(6) var<uniform> u: U;
${bil("ms", "m0")}
var<workgroup> tile: array<f32, 324>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let tr = xform[u.k];
  let s = tr.x; let tx = tr.y * u.qscale; let ty = tr.z * u.qscale;
  let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
  let bx = i32(wg.x * 16u) - 1; let by = i32(wg.y * 16u) - 1;
  for (var t = li; t < 324u; t += 256u) {
    let sx = f32(bx + i32(t % 18u)); let sy = f32(by + i32(t / 18u));
    tile[t] = ms(cx + (sx - cx) * s + tx, cy + (sy - cy) * s + ty);
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  if (gx >= u.w || gy >= u.h) { return; }
  let idx = (lid.y + 1u) * 18u + (lid.x + 1u);
  let sh3 = (tile[idx - 19u] + tile[idx - 18u] + tile[idx - 17u]
           + tile[idx - 1u]  + tile[idx]       + tile[idx + 1u]
           + tile[idx + 17u] + tile[idx + 18u] + tile[idx + 19u]) * (1.0 / 9.0);
  let p = gy * u.w + gx;
  let f = 0.35 * sh3 + 0.65 * smlBuf[p];
  if (u.k > 0u && f <= aif[p].x) { return; }
  let B = f32(u.B); let CX = (f32(u.W) - 1.0) * 0.5; let CY = (f32(u.H) - 1.0) * 0.5;
  let fx = CX + ((f32(gx) + 0.5) * B - 0.5 - CX) * s + tr.y * 4.0;
  let fy = CY + ((f32(gy) + 0.5) * B - 0.5 - CY) * s + tr.z * 4.0;
  let uv = vec2f((fx + 0.5) / f32(u.W), (fy + 0.5) / f32(u.H));
  let c = ${SRC_SAMPLE(ext, "uv")};
  aif[p] = vec2f(f, bitcast<f32>(pack4x8unorm(c)));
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
  for (var i = 0; i < 13; i++) {
    s += k[i] * src[row + u32(clamp(i32(id.x) + i - 6, 0, W))];
  }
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
  // Single-dispatch fused 6-iteration 3-DOF Huber-IRLS Gauss-Newton alignment (scale, dx, dy)
  // between adjacent quarter-res structure frames + cumulative transform composition into xform[k].
  gnAlign: {
    layout: ["ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> xform: array<vec4f>;
struct U { w: u32, h: u32, x0: u32, x1: u32, y0: u32, y1: u32, k: u32 }
@group(0) @binding(3) var<uniform> u: U;
${bil("bs", "b")}
var<workgroup> sh: array<f32, 2304>;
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
  for (var it = 0u; it < 6u; it++) {
    let tr = trSh; let s = tr.x; let tx = tr.y; let ty = tr.z;
    var h00 = 0.0; var h01 = 0.0; var h02 = 0.0; var h11 = 0.0; var h12 = 0.0; var h22 = 0.0;
    var g0 = 0.0; var g1 = 0.0; var g2 = 0.0;
    for (var i = li; i < total; i += 256u) {
      let x = u.x0 + 2u * (i % nx); let y = u.y0 + 2u * (i / nx);
      let dx = f32(x) - cx; let dy = f32(y) - cy;
      let wx = cx + dx * s + tx; let wy = cy + dy * s + ty;
      let va = a[y * u.w + x]; let vb = bs(wx, wy);
      let gx = 0.5 * (bs(wx + 1.0, wy) - bs(wx - 1.0, wy));
      let gy = 0.5 * (bs(wx, wy + 1.0) - bs(wx, wy - 1.0));
      let r = vb - va; let ar = abs(r);
      let wt = select(1.0, 0.02 / ar, ar > 0.02);
      let j0 = gx * dx + gy * dy; let j1 = gx; let j2 = gy;
      h00 += wt * j0 * j0; h01 += wt * j0 * j1; h02 += wt * j0 * j2;
      h11 += wt * j1 * j1; h12 += wt * j1 * j2; h22 += wt * j2 * j2;
      g0 += wt * j0 * r; g1 += wt * j1 * r; g2 += wt * j2 * r;
    }
    sh[li] = h00; sh[256u + li] = h01; sh[512u + li] = h02;
    sh[768u + li] = h11; sh[1024u + li] = h12; sh[1280u + li] = h22;
    sh[1536u + li] = g0; sh[1792u + li] = g1; sh[2048u + li] = g2;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
      if (li < st) { for (var c = 0u; c < 9u; c++) { sh[c * 256u + li] += sh[c * 256u + li + st]; } }
      workgroupBarrier();
    }
    if (li == 0u) {
      let a00 = sh[0] + 1e-6; let a01 = sh[256u]; let a02 = sh[512u];
      let a11 = sh[768u] + 1e-4; let a12 = sh[1024u]; let a22 = sh[1280u] + 1e-4;
      let b0 = sh[1536u]; let b1 = sh[1792u]; let b2 = sh[2048u];
      let c00 = a11 * a22 - a12 * a12; let c01 = a02 * a12 - a01 * a22; let c02 = a01 * a12 - a02 * a11;
      let c11 = a00 * a22 - a02 * a02; let c12 = a01 * a02 - a00 * a12; let c22 = a00 * a11 - a01 * a01;
      let det = a00 * c00 + a01 * c01 + a02 * c02;
      var nt = trSh;
      if (abs(det) > 1e-12) {
        let inv = -1.0 / det;
        nt.x = clamp(nt.x + clamp((c00 * b0 + c01 * b1 + c02 * b2) * inv, -0.02, 0.02), 0.96, 1.04);
        nt.y = clamp(nt.y + clamp((c01 * b0 + c11 * b1 + c12 * b2) * inv, -2.5, 2.5), -4.0, 4.0);
        nt.z = clamp(nt.z + clamp((c02 * b0 + c12 * b1 + c22 * b2) * inv, -2.5, 2.5), -4.0, 4.0);
      }
      trSh = nt;
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let prev = xform[u.k - 1u]; let tr = trSh;
    xform[u.k] = vec4f(prev.x * tr.x, prev.y * tr.x + tr.y, prev.z * tr.x + tr.z, 0.0);
  }
}`,
  },
  // Focus measure warped by xform[k], horizontal box sum using a 128 + 2r shared-memory tile.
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
  let tr = xform[u.k]; let s = tr.x; let tx = tr.y * u.qscale; let ty = tr.z * u.qscale;
  let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
  let sy = cy + (f32(y) - cy) * s + ty;
  let r = min(u.r, 64); let x0 = i32(wg.x * 128u); let W = i32(u.w);
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    let sx = clamp(x0 - r + t, 0, W - 1);
    row[u32(t)] = ms(cx + (f32(sx) - cx) * s + tx, sy);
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
  // Vertical sliding-window box sum -> linear staging buffer (zero stats RMW, zero textureStore
  // until 4 slices are packed in 2D-tiled packVol4).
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
  // Pack 1..4 staging slices into one rgba16float volume layer using 2D 16x16 swizzle-friendly
  // workgroups (avoids 1D column-walk textureStore cache thrashing).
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
  // Early points: scans packed rgba16float volume directly (no stats/bestk buffers during push).
  decide: {
    layout: ["tex-a", "rw", "ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> decided: array<u32>;
@group(0) @binding(2) var<storage, read> labels: array<f32>;
@group(0) @binding(3) var<storage, read> aif: array<vec2f>;
struct Out { count: atomic<u32>, pad0: u32, pad1: u32, pad2: u32, data: array<vec4u> }
@group(0) @binding(4) var<storage, read_write> out: Out;
struct U { w: u32, h: u32, n: u32, r: u32, drop: f32, minConf: f32 }
@group(0) @binding(5) var<uniform> u: U;
fn V(x: u32, y: u32, k: u32) -> f32 { return textureLoad(vol, vec2u(x, y), k >> 2u, 0)[k & 3u]; }
${FIELD_CURVATURE}
${FWHM_CENTROID}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.w || id.y >= u.h) { return; }
  let p = id.y * u.w + id.x;
  if (decided[p] != 0u) { return; }
  var sum = 0.0; var vmin = 3.4e38; var vmax = -3.4e38; var k = 0u;
  let n4 = (u.n + 3u) >> 2u;
  for (var j4 = 0u; j4 < n4; j4++) {
    let v = textureLoad(vol, vec2u(id.x, id.y), j4, 0);
    let base = j4 * 4u;
    for (var l = 0u; l < 4u; l++) {
      let j = base + l;
      if (j >= u.n) { break; }
      let val = v[l];
      sum += val;
      vmin = min(vmin, val);
      if (val > vmax) { vmax = val; k = j; }
    }
  }
  if (k == 0u || abs(labels[k] - labels[0u]) < 1e-4 || k + u.r > u.n - 1u || V(id.x, id.y, u.n - 1u) > u.drop * vmax) { return; }
  let conf = vmax / max(sum / f32(u.n), 1e-9);
  if (conf < u.minConf) { return; }
  let d = fieldCurve(fwhmCentroid(id.x, id.y, k, u.n, vmax, vmin), id.x, id.y, u.w, u.h);
  decided[p] = 1u;
  let z = 1.0 / max(d, 1e-6);
  let i = atomicAdd(&out.count, 1u);
  out.data[i] = vec4u(p, bitcast<u32>(z), bitcast<u32>(aif[p].y), bitcast<u32>(conf));
}`,
  },
  // Per-pixel volume stats + curve normalisation + light guide denoising unpacked directly from
  // aif RGB (eliminating 4 GB of per-frame stats RMW during push). nrm = (min, w, smoothGuide, conf).
  normSmooth: {
    layout: ["tex-a", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> aif: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> nrm: array<vec4f>;
struct U { w: u32, h: u32, n: u32, norm: u32, smR: u32 }
@group(0) @binding(3) var<uniform> u: U;
${LUMA}
var<workgroup> tile: array<f32, 400>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let bx = i32(wg.x * 16u) - 2; let by = i32(wg.y * 16u) - 2;
  let W = i32(u.w); let H = i32(u.h);
  for (var t = li; t < 400u; t += 256u) {
    let x = clamp(bx + i32(t % 20u), 0, W - 1); let y = clamp(by + i32(t / 20u), 0, H - 1);
    tile[t] = luma(unpack4x8unorm(bitcast<u32>(aif[u32(y) * u.w + u32(x)].y)));
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  if (gx >= u.w || gy >= u.h) { return; }
  let pt = vec2u(gx, gy);
  var sum = 0.0; var vmin = 3.4e38; var vmax = -3.4e38;
  let full4 = u.n >> 2u;
  for (var j4 = 0u; j4 < full4; j4++) {
    let v = textureLoad(vol, pt, j4, 0);
    sum += v.x + v.y + v.z + v.w;
    vmin = min(vmin, min(min(v.x, v.y), min(v.z, v.w)));
    vmax = max(vmax, max(max(v.x, v.y), max(v.z, v.w)));
  }
  let rem = u.n & 3u;
  if (rem > 0u) {
    let v = textureLoad(vol, pt, full4, 0);
    sum += v.x; vmin = min(vmin, v.x); vmax = max(vmax, v.x);
    if (rem > 1u) { sum += v.y; vmin = min(vmin, v.y); vmax = max(vmax, v.y); }
    if (rem > 2u) { sum += v.z; vmin = min(vmin, v.z); vmax = max(vmax, v.z); }
  }
  let n = f32(u.n);
  let conf = vmax / max(sum / n, 1e-9);
  let r = i32(min(u.smR, 2u));
  var g = tile[(lid.y + 2u) * 20u + (lid.x + 2u)];
  if (r > 0) {
    var acc = 0.0;
    for (var dy = -r; dy <= r; dy++) {
      let row = u32(i32(lid.y) + 2 + dy) * 20u;
      for (var dx = -r; dx <= r; dx++) { acc += tile[row + u32(i32(lid.x) + 2 + dx)]; }
    }
    let side = f32(2 * r + 1);
    g = acc / (side * side);
  }
  let p = gy * u.w + gx;
  if (u.norm == 0u) { nrm[p] = vec4f(0.0, 1.0, g, conf); return; }
  nrm[p] = vec4f(vmin, clamp(conf - 1.0, 0.0, 4.0) / max(sum - n * vmin, 1e-12), g, conf);
}`,
  },
  // Coalesced shared-memory guide statistics (mean I, var I) for the guided filter.
  boxHG: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> nrm: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> tmp: array<vec2f>;
struct U { w: u32, h: u32, r: i32, eps: f32 }
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> row: array<f32, 256>;
@compute @workgroup_size(128, 1) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let y = wg.y; if (y >= u.h) { return; }
  let r = min(u.r, 64); let W = i32(u.w); let x0 = i32(wg.x * 128u);
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    row[u32(t)] = nrm[y * u.w + u32(clamp(x0 - r + t, 0, W - 1))].z;
  }
  workgroupBarrier();
  let gx = wg.x * 128u + lid.x;
  if (gx < u.w) {
    var acc = vec2f(0.0); let c = i32(lid.x) + r;
    for (var d = -r; d <= r; d++) { let I = row[u32(c + d)]; acc += vec2f(I, I * I); }
    tmp[y * u.w + gx] = acc / f32(2 * r + 1);
  }
}`,
  },
  boxVG: {
    layout: ["ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> tmp: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> gst: array<vec2f>;
struct U { w: u32, h: u32, r: i32, eps: f32 }
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let segs = (u.h + ${SEG - 1}u) / ${SEG}u;
  if (id.x >= segs * u.w) { return; }
  let x = id.x % u.w; let y0 = (id.x / u.w) * ${SEG}u; let y1 = min(y0 + ${SEG}u, u.h);
  let H = i32(u.h);
  var acc = vec2f(0.0);
  for (var d = -u.r; d <= u.r; d++) { acc += tmp[u32(clamp(i32(y0) + d, 0, H - 1)) * u.w + x]; }
  let inv = 1.0 / f32(2 * u.r + 1);
  for (var y = y0; y < y1; y++) {
    let m = acc * inv;
    gst[y * u.w + x] = vec2f(m.x, max(m.y - m.x * m.x, 0.0));
    acc += tmp[u32(min(i32(y) + u.r + 1, H - 1)) * u.w + x] - tmp[u32(max(i32(y) - u.r, 0)) * u.w + x];
  }
}`,
  },
  // 4-slice vectorised guided filter on packed rgba16float volume (1 texture load/store per 4 slices).
  boxHA4: {
    layout: ["tex-a", "ro", "rw", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> nrm: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> tmpP: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> tmpIP: array<vec4f>;
struct U { w: u32, h: u32, r: i32, k4: u32 }
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> shP: array<vec4f, 256>;
var<workgroup> shIP: array<vec4f, 256>;
@compute @workgroup_size(128, 1) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let y = wg.y; if (y >= u.h) { return; }
  let r = min(u.r, 64); let W = i32(u.w); let x0 = i32(wg.x * 128u);
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    let sx = clamp(x0 - r + t, 0, W - 1);
    let nv = nrm[y * u.w + u32(sx)];
    let v = textureLoad(vol, vec2i(sx, i32(y)), u.k4, 0);
    let pv = (v - vec4f(nv.x)) * nv.y;
    shP[u32(t)] = pv; shIP[u32(t)] = pv * nv.z;
  }
  workgroupBarrier();
  let gx = wg.x * 128u + lid.x;
  if (gx < u.w) {
    var ap = vec4f(0.0); var aip = vec4f(0.0); let c = i32(lid.x) + r;
    for (var d = -r; d <= r; d++) { ap += shP[u32(c + d)]; aip += shIP[u32(c + d)]; }
    let inv = 1.0 / f32(2 * r + 1);
    let idx = y * u.w + gx; tmpP[idx] = ap * inv; tmpIP[idx] = aip * inv;
  }
}`,
  },
  boxVA4: {
    layout: ["ro", "ro", "ro", "rw", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> tmpP: array<vec4f>;
@group(0) @binding(1) var<storage, read> tmpIP: array<vec4f>;
@group(0) @binding(2) var<storage, read> gst: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> abA: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> abB: array<vec4f>;
struct U { w: u32, h: u32, r: i32, eps: f32 }
@group(0) @binding(5) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let segs = (u.h + ${SEG - 1}u) / ${SEG}u;
  if (id.x >= segs * u.w) { return; }
  let x = id.x % u.w; let y0 = (id.x / u.w) * ${SEG}u; let y1 = min(y0 + ${SEG}u, u.h);
  let H = i32(u.h);
  var ap = vec4f(0.0); var aip = vec4f(0.0);
  for (var d = -u.r; d <= u.r; d++) {
    let idx = u32(clamp(i32(y0) + d, 0, H - 1)) * u.w + x;
    ap += tmpP[idx]; aip += tmpIP[idx];
  }
  let inv = 1.0 / f32(2 * u.r + 1);
  for (var y = y0; y < y1; y++) {
    let p = y * u.w + x; let mp = ap * inv; let mip = aip * inv; let g = gst[p];
    let a = (mip - g.x * mp) / (g.y + u.eps);
    abA[p] = a; abB[p] = mp - a * g.x;
    let iA = u32(min(i32(y) + u.r + 1, H - 1)) * u.w + x;
    let iS = u32(max(i32(y) - u.r, 0)) * u.w + x;
    ap += tmpP[iA] - tmpP[iS]; aip += tmpIP[iA] - tmpIP[iS];
  }
}`,
  },
  boxHQ4: {
    layout: ["ro", "ro", "rw", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> abA: array<vec4f>;
@group(0) @binding(1) var<storage, read> abB: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> tmpP: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> tmpIP: array<vec4f>;
struct U { w: u32, h: u32, r: i32, eps: f32 }
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> shA: array<vec4f, 256>;
var<workgroup> shB: array<vec4f, 256>;
@compute @workgroup_size(128, 1) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let y = wg.y; if (y >= u.h) { return; }
  let r = min(u.r, 64); let W = i32(u.w); let x0 = i32(wg.x * 128u);
  for (var t = i32(lid.x); t < 128 + 2 * r; t += 128) {
    let idx = y * u.w + u32(clamp(x0 - r + t, 0, W - 1));
    shA[u32(t)] = abA[idx]; shB[u32(t)] = abB[idx];
  }
  workgroupBarrier();
  let gx = wg.x * 128u + lid.x;
  if (gx < u.w) {
    var aa = vec4f(0.0); var ab = vec4f(0.0); let c = i32(lid.x) + r;
    for (var d = -r; d <= r; d++) { aa += shA[u32(c + d)]; ab += shB[u32(c + d)]; }
    let inv = 1.0 / f32(2 * r + 1);
    let idx = y * u.w + gx; tmpP[idx] = aa * inv; tmpIP[idx] = ab * inv;
  }
}`,
  },
  boxVQ4: {
    layout: ["ro", "ro", "ro", "st-rgba16f", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> tmpP: array<vec4f>;
@group(0) @binding(1) var<storage, read> tmpIP: array<vec4f>;
@group(0) @binding(2) var<storage, read> nrm: array<vec4f>;
@group(0) @binding(3) var v4: texture_storage_2d<rgba16float, write>;
struct U { w: u32, h: u32, r: i32, eps: f32 }
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let segs = (u.h + ${SEG - 1}u) / ${SEG}u;
  if (id.x >= segs * u.w) { return; }
  let x = id.x % u.w; let y0 = (id.x / u.w) * ${SEG}u; let y1 = min(y0 + ${SEG}u, u.h);
  let H = i32(u.h);
  var aa = vec4f(0.0); var ab = vec4f(0.0);
  for (var d = -u.r; d <= u.r; d++) {
    let idx = u32(clamp(i32(y0) + d, 0, H - 1)) * u.w + x;
    aa += tmpP[idx]; ab += tmpIP[idx];
  }
  let inv = 1.0 / f32(2 * u.r + 1);
  for (var y = y0; y < y1; y++) {
    let p = y * u.w + x;
    let q = (aa * inv) * nrm[p].z + (ab * inv);
    textureStore(v4, vec2i(i32(x), i32(y)), q);
    let iA = u32(min(i32(y) + u.r + 1, H - 1)) * u.w + x;
    let iS = u32(max(i32(y) - u.r, 0)) * u.w + x;
    aa += tmpP[iA] - tmpP[iS]; ab += tmpIP[iA] - tmpIP[iS];
  }
}`,
  },
  // Peak per pixel over the packed rgba16float volume: workgroup-shared OOB AABB (256x less
  // warp work), 4-slice vectorised argmax/min scan, then contiguous FWHM main-lobe centroid.
  peak: {
    layout: ["tex-a", "ro", "ro", "ro", "rw", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var vol: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> nrm: array<vec4f>;
@group(0) @binding(2) var<storage, read> labels: array<f32>;
@group(0) @binding(3) var<storage, read> xform: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dio: array<f32>;
@group(0) @binding(5) var<storage, read_write> conf: array<f32>;
struct U { w: u32, h: u32, n: u32, r: u32, qscale: f32, rim: f32 }
@group(0) @binding(6) var<uniform> u: U;
fn V(x: u32, y: u32, k: u32) -> f32 { return textureLoad(vol, vec2u(x, y), k >> 2u, 0)[k & 3u]; }
${FIELD_CURVATURE}
${FWHM_CENTROID}
var<workgroup> aabb: vec4f;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    let cx = (f32(u.w) - 1.0) * 0.5; let cy = (f32(u.h) - 1.0) * 0.5;
    let maxX = f32(u.w - 1u) - u.rim; let maxY = f32(u.h - 1u) - u.rim;
    var xLo = 0.0; var xHi = f32(u.w - 1u); var yLo = 0.0; var yHi = f32(u.h - 1u);
    for (var j = 0u; j < u.n; j++) {
      let tr = xform[j]; let invS = 1.0 / tr.x;
      let tx = tr.y * u.qscale; let ty = tr.z * u.qscale;
      xLo = max(xLo, cx + (u.rim - cx - tx) * invS);
      xHi = min(xHi, cx + (maxX - cx - tx) * invS);
      yLo = max(yLo, cy + (u.rim - cy - ty) * invS);
      yHi = min(yHi, cy + (maxY - cy - ty) * invS);
    }
    aabb = vec4f(xLo, xHi, yLo, yHi);
  }
  workgroupBarrier();
  if (id.x >= u.w || id.y >= u.h) { return; }
  let p = id.y * u.w + id.x;
  let fx = f32(id.x); let fy = f32(id.y);
  let oob = fx < aabb.x || fx > aabb.y || fy < aabb.z || fy > aabb.w;
  var best = -3.4e38; var vmin = 3.4e38; var k = 0u;
  let pt = vec2u(id.x, id.y);
  let n4 = (u.n + 3u) >> 2u;
  for (var j4 = 0u; j4 < n4; j4++) {
    let v = max(textureLoad(vol, pt, j4, 0), vec4f(0.0));
    let base = j4 * 4u;
    if (v.x > best) { best = v.x; k = base; } vmin = min(vmin, v.x);
    if (base + 1u < u.n) { if (v.y > best) { best = v.y; k = base + 1u; } vmin = min(vmin, v.y); }
    if (base + 2u < u.n) { if (v.z > best) { best = v.z; k = base + 2u; } vmin = min(vmin, v.z); }
    if (base + 3u < u.n) { if (v.w > best) { best = v.w; k = base + 3u; } vmin = min(vmin, v.w); }
  }
  var d = labels[k];
  if (u.r == 0u) {
    var t = f32(k);
    if (k > 0u && k < u.n - 1u) {
      let l = log(max(V(id.x, id.y, k - 1u), 0.0) + 1e-6);
      let c = log(max(best, 0.0) + 1e-6);
      let r = log(max(V(id.x, id.y, k + 1u), 0.0) + 1e-6);
      let den = l - 2.0 * c + r;
      if (den < 0.0) { t += clamp(0.5 * (l - r) / den, -0.5, 0.5); }
    }
    let i0 = min(u32(max(t, 0.0)), u.n - 1u); let i1 = min(i0 + 1u, u.n - 1u); let f = t - f32(i0);
    d = labels[i0] * (1.0 - f) + labels[i1] * f;
  } else {
    d = fwhmCentroid(id.x, id.y, k, u.n, best, vmin);
  }
  let d0 = labels[0u]; let dN = labels[u.n - 1u];
  let v0 = max(V(id.x, id.y, 0u), 0.0); let vN = max(V(id.x, id.y, u.n - 1u), 0.0);
  let nearFirst = d0 > dN;
  let th0 = select(0.98, 0.90, nearFirst);
  let thN = select(0.90, 0.98, nearFirst);
  let atStop = k == 0u || k == u.n - 1u
            || abs(labels[k] - d0) < 1e-4 || abs(labels[k] - dN) < 1e-4
            || best <= 0.0 || v0 >= th0 * best || vN >= thN * best;
  dio[p] = fieldCurve(d, id.x, id.y, u.w, u.h);
  conf[p] = select(nrm[p].w, 0.0, oob || atStop);
}`,
  },
  // Single-pass isotropic 2D colour-guided weighted median filter (13-tap radius-2 diamond at full
  // res, 5-tap radius-1 cross at half res) guided by full-res RGB aif: sharpens occlusion ramps
  // into crisp jumps without directional streaking or mid-air depth interpolation, and heals cracks.
  wmf2d: {
    layout: ["ro", "ro", "rw", "uni"],
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> aif: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
struct U { w: u32, h: u32, inv2sig2: f32, r: u32 }
@group(0) @binding(3) var<uniform> u: U;
var<workgroup> shD: array<f32, 400>;
var<workgroup> shC: array<vec3f, 400>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let bx = i32(wg.x * 16u) - 2; let by = i32(wg.y * 16u) - 2;
  let W = i32(u.w); let H = i32(u.h);
  for (var t = li; t < 400u; t += 256u) {
    let sx = u32(clamp(bx + i32(t % 20u), 0, W - 1)); let sy = u32(clamp(by + i32(t / 20u), 0, H - 1));
    let idx = sy * u.w + sx;
    shD[t] = src[idx];
    shC[t] = unpack4x8unorm(bitcast<u32>(aif[idx].y)).rgb;
  }
  workgroupBarrier();
  let gx = wg.x * 16u + lid.x; let gy = wg.y * 16u + lid.y;
  if (gx >= u.w || gy >= u.h) { return; }
  let cx = i32(lid.x) + 2; let cy = i32(lid.y) + 2;
  let c0 = shC[u32(cy * 20 + cx)];
  var ds: array<f32, 13>; var ws: array<f32, 13>; var n = 0; var tot = 0.0;
  let r = i32(min(u.r, 2u));
  for (var dy = -r; dy <= r; dy++) {
    let mx = r - abs(dy);
    for (var dx = -mx; dx <= mx; dx++) {
      let t = u32((cy + dy) * 20 + (cx + dx));
      let dc = shC[t] - c0;
      let w = exp(-dot(dc, dc) * u.inv2sig2);
      ds[n] = shD[t]; ws[n] = w; tot += w; n++;
    }
  }
  for (var i = 1; i < n; i++) {
    let kd = ds[i]; let kw = ws[i]; var j = i - 1;
    while (j >= 0 && ds[j] > kd) { ds[j + 1] = ds[j]; ws[j + 1] = ws[j]; j--; }
    ds[j + 1] = kd; ws[j + 1] = kw;
  }
  let half = 0.5 * tot; var acc = 0.0; var out = ds[n >> 1];
  for (var i = 0; i < n; i++) { acc += ws[i]; if (acc >= half) { out = ds[i]; break; } }
  dst[gy * u.w + gx] = out;
}`,
  },
  // Pack 4-byte RGBA words from aif into a tightly packed 3-byte RGB stream on GPU (25% smaller
  // readback, zero JS RGBA->RGB loop).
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
  "st-rgba16f": { storageTexture: { access: "write-only", format: "rgba16float" } },
  ro: { buffer: { type: "read-only-storage" } },
  rw: { buffer: { type: "storage" } },
  uni: { buffer: { type: "uniform" } },
};

function destroyPool(pool) {
  if (!pool) return;
  for (const b of pool.res) b.destroy();
  for (const b of pool.finRes || []) b.destroy();
  pool.src?.destroy();
  pool.vol?.destroy();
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
      res: [], finRes: [], noExt: false, ownsPool: false, oomFailed: false, decidedCleared: false,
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

  dispatch(pass, name, group, x, y = 1) {
    pass.setPipeline(this.pipes[name].pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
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
    const N = w * h, scale = 2 ** (1 - o.halvings);
    const key = `${W}x${H}x${B}`;
    const r = Math.max(1, o.win >> o.halvings);
    const agg = Math.round(o.aggR * scale);
    Object.assign(this, { W, H, B, w, h, qw, qh, N, qscale: 4 / B, poolKey: key, winR: r, agg, decidedCleared: false });

    const sh = this.shared;
    if (!sh.poolBusy && sh.pool && sh.pool.key === key) {
      sh.poolBusy = true;
      this.ownsPool = true;
      const p = sh.pool;
      Object.assign(this, {
        res: p.res, finRes: p.finRes, finBufs: p.finBufs,
        m0: p.m0, tmp1: p.tmp1, sBuf: p.sBuf, q: p.q, qt: p.qt, st: p.st,
        aif: p.aif, nrm: p.nrm, dio: p.dio, conf: p.conf, decided: p.decided,
        xform: p.xform, labels: p.labels, xfCap: p.xfCap,
        src: p.src, srcView: p.srcView,
        vol: p.vol, volArr: p.volArr, volLayers: p.volLayers, cap: p.cap, cap4: p.cap4,
        u: p.u, g: p.g, out: null,
      });
      this.uni("uuif", [w, h, agg, o.aggEps], this.u.box);
      await this.grow(Math.max(4, o.frames || 40));
      return;
    }

    if (!sh.poolBusy) {
      if (sh.pool) { destroyPool(sh.pool); sh.pool = null; }
      sh.poolBusy = true;
      this.ownsPool = true;
    }

    this.device.pushErrorScope("out-of-memory");
    this.m0 = this.buf(N * 4);
    this.tmp1 = this.buf(N * 4);
    this.sBuf = [this.buf(N * 4), this.buf(N * 4), this.buf(N * 4), this.buf(N * 4)];
    this.q = this.buf(qw * qh * 4); this.qt = this.buf(qw * qh * 4);
    this.st = [this.buf(qw * qh * 4), this.buf(qw * qh * 4)];
    this.aif = this.buf(N * 8);
    this.nrm = this.buf(N * 16);
    this.dio = this.buf(N * 4);
    this.conf = this.buf(N * 4);
    this.decided = null; // lazily allocated only if takeDecided() is called
    this.out = null;
    this.finBufs = null;
    this.xfCap = 1024;
    this.xform = this.buf(this.xfCap * 16);
    this.labels = this.buf(this.xfCap * 4);
    const m = 0.12;
    this.u = {
      measureQ1: this.uni("uuuu", [w, h, qw, qh]),
      measure: this.uni("uuuuu", [w, h, W, H, B]),
      quarter: this.uni("uu", [qw, qh]),
      qdim: this.uni("uu", [qw, qh]),
      gnAlign: this.uni("uuuuuuu", [qw, qh, Math.floor(qw * m), Math.floor(qw * (1 - m)), Math.floor(qh * m), Math.floor(qh * (1 - m)), 0]),
      frame: this.uni("uuiuf", [w, h, r, 0, this.qscale]),
      sharpest: this.uni("uuuuuuf", [w, h, W, H, 0, B, this.qscale]),
      box: this.uni("uuif", [w, h, agg, o.aggEps]),
      normSmooth: this.uni("uuuuu", [w, h, 0, o.norm ? 1 : 0, 0]),
      packFull: this.uni("uuu", [w, h, 4]),
      packTail: this.uni("uuu", [w, h, 1]),
      peak: this.uni("uuuuff", [w, h, 0, o.peakR, this.qscale, Math.max(2, r)]),
      wmf: this.uni("uufu", [w, h, 1 / (2 * 0.08 * 0.08), Math.max(1, 2 >> o.halvings)]),
      packRgb: this.uni("uu", [Math.ceil((N * 3) / 4), N]),
      boxHA: [],
    };
    this.g = {
      blurX: this.bg("blurX13", [this.q, this.qt, this.u.qdim]),
      blurYGrad: [
        this.bg("blurYGrad", [this.qt, this.st[0], this.u.qdim]),
        this.bg("blurYGrad", [this.qt, this.st[1], this.u.qdim]),
      ],
      gnAlign: [
        this.bg("gnAlign", [this.st[1], this.st[0], this.xform, this.u.gnAlign]), // k even: prev=1, cur=0
        this.bg("gnAlign", [this.st[0], this.st[1], this.xform, this.u.gnAlign]), // k odd:  prev=0, cur=1
      ],
      rescaleH: this.bg("rescaleH", [this.m0, this.xform, this.tmp1, this.u.frame]),
      storeV: [0, 1, 2, 3].map((i) => this.bg("storeV", [this.tmp1, this.sBuf[i], this.u.frame])),
      wmf: this.bg("wmf2d", [this.dio, this.aif, this.tmp1, this.u.wmf]),
      packRgb: this.bg("packRGB3", [this.aif, this.m0, this.u.packRgb]),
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

  ensureFinBufs() {
    if (this.finBufs) return this.finBufs;
    const N = this.N;
    const gst = this.buf(N * 8, U.STORAGE | U.COPY_SRC | U.COPY_DST, this.finRes);
    const tmpP = this.buf(N * 16, U.STORAGE | U.COPY_SRC | U.COPY_DST, this.finRes);
    const tmpIP = this.buf(N * 16, U.STORAGE | U.COPY_SRC | U.COPY_DST, this.finRes);
    const abA = this.buf(N * 16, U.STORAGE | U.COPY_SRC | U.COPY_DST, this.finRes);
    const abB = this.buf(N * 16, U.STORAGE | U.COPY_SRC | U.COPY_DST, this.finRes);
    this.finBufs = {
      gst, tmpP, tmpIP, abA, abB,
      gHG: this.bg("boxHG", [this.nrm, tmpP, this.u.box]),
      gVG: this.bg("boxVG", [tmpP, gst, this.u.box]),
      gVA: this.bg("boxVA4", [tmpP, tmpIP, gst, abA, abB, this.u.box]),
      gHQ: this.bg("boxHQ4", [abA, abB, tmpP, tmpIP, this.u.box]),
      gVQ: null,
      gHA: null,
      volRef: null,
    };
    return this.finBufs;
  }

  /** Room for at least n frames in the 4-slice-packed rgba16float focus volume. */
  async grow(n) {
    if (n <= this.cap) return;
    const cap = Math.ceil(Math.max(n, Math.ceil(this.cap * 1.5)) / 4) * 4;
    const cap4 = cap >> 2;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    this.device.pushErrorScope("out-of-memory");
    const vol = this.device.createTexture({ size: [this.w, this.h, cap4], format: "rgba16float", usage });
    const oom = await this.device.popErrorScope();
    if (oom) { vol.destroy(); this.oomFailed = true; this.free(); throw new Error(`WebGPU out of memory (${this.w}x${this.h}x${cap4} rgba16f): ${oom.message}`); }
    if (this.cap4) {
      const done4 = Math.ceil(this.n / 4);
      if (done4 > 0) {
        const enc = this.device.createCommandEncoder();
        enc.copyTextureToTexture({ texture: this.vol }, { texture: vol }, [this.w, this.h, Math.min(done4, this.cap4)]);
        this.device.queue.submit([enc.finish()]);
      }
      this.vol.destroy();
    }
    const volLayers = Array.from({ length: cap4 }, (_, l) => vol.createView({ dimension: "2d", baseArrayLayer: l, arrayLayerCount: 1 }));
    const volArr = vol.createView({ dimension: "2d-array" });
    Object.assign(this, { vol, volArr, cap, cap4, volLayers });
    // Pre-build per-layer packVol4, normSmooth, peak bind groups for zero per-frame allocs.
    this.g.packFull = volLayers.map((lv) => this.bg("packVol4", [this.sBuf[0], this.sBuf[1], this.sBuf[2], this.sBuf[3], lv, this.u.packFull]));
    this.g.packTail = volLayers.map((lv) => this.bg("packVol4", [this.sBuf[0], this.sBuf[1], this.sBuf[2], this.sBuf[3], lv, this.u.packTail]));
    this.g.normSmooth = this.bg("normSmooth", [volArr, this.aif, this.nrm, this.u.normSmooth]);
    this.g.peak = this.bg("peak", [volArr, this.nrm, this.labels, this.xform, this.dio, this.conf, this.u.peak]);
    while (this.u.boxHA.length < cap4) {
      const l = this.u.boxHA.length;
      this.u.boxHA.push(this.uni("uuiu", [this.w, this.h, this.agg, l]));
    }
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
      this.g.peak = this.bg("peak", [volArr, this.nrm, this.labels, this.xform, this.dio, this.conf, this.u.peak]);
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

    // Zero-copy external texture import via VideoFrame avoids copyExternalImageToTexture stall;
    // falls back transparently to a 2D texture upload if VideoFrame is unavailable.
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
    this.uni("uuiuf", [this.w, this.h, this.winR, k, this.qscale], this.u.frame);
    this.uni("uuuuuuf", [this.w, this.h, this.W, this.H, k, this.B, this.qscale], this.u.sharpest);

    const g16 = (v) => Math.ceil(v / 16);
    const gV = Math.ceil((Math.ceil(this.h / SEG) * this.w) / 64);
    const lane = k & 3, layer = k >> 2;
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();

    if (this.B === 1) {
      const mName = "measureQ1" + sfx;
      this.dispatch(pass, mName, this.bg(mName, [srcRes, this.m0, this.q, this.u.measureQ1]), g16(this.w), g16(this.h));
    } else {
      const mName = "measure" + sfx, qName = "quarter" + sfx;
      this.dispatch(pass, mName, this.bg(mName, [srcRes, this.m0, this.u.measure]), g16(this.w), g16(this.h));
      this.dispatch(pass, qName, this.bg(qName, [srcRes, this.q, this.u.quarter]), g16(this.qw), g16(this.qh));
    }
    this.dispatch(pass, "blurX13", this.g.blurX, g16(this.qw), g16(this.qh));
    this.dispatch(pass, "blurYGrad", this.g.blurYGrad[k & 1], g16(this.qw), g16(this.qh));
    this.dispatch(pass, "gnAlign", this.g.gnAlign[k & 1], 1);
    this.dispatch(pass, "rescaleH", this.g.rescaleH, Math.ceil(this.w / 128), this.h);
    this.dispatch(pass, "storeV", this.g.storeV[lane], gV);
    if (lane === 3) {
      this.dispatch(pass, "packVol4", this.g.packFull[layer], g16(this.w), g16(this.h));
    }
    const sName = "sharpest" + sfx;
    this.dispatch(pass, sName, this.bg(sName, [srcRes, this.shared.linearSampler, this.m0, this.xform, this.sBuf[lane], this.aif, this.u.sharpest]), g16(this.w), g16(this.h));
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
    const u = this.uni("uuuuff", [this.w, this.h, this.n, r, drop, minConf], null, []);
    const enc = d.createCommandEncoder();
    if (!this.decidedCleared) { enc.clearBuffer(this.decided); this.decidedCleared = true; }
    enc.clearBuffer(this.out, 0, 16);
    const pass = enc.beginComputePass();
    const rem = this.n & 3;
    if (rem > 0) {
      this.uni("uuu", [this.w, this.h, rem], this.u.packTail);
      this.dispatch(pass, "packVol4", this.g.packTail[this.n >> 2], Math.ceil(this.w / 16), Math.ceil(this.h / 16));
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
    const t0 = performance.now(), d = this.device, n = this.n, { w, h, N } = this;
    let tempStage = null, scopeOpen = false;
    const sh = this.shared;
    try {
      d.pushErrorScope("out-of-memory");
      scopeOpen = true;
      d.queue.writeBuffer(this.labels, 0, new Float32Array(diopters));
      this.out?.destroy(); this.out = null;
      const g16 = (v) => Math.ceil(v / 16);
      const gx128 = Math.ceil(w / 128);
      const gV = Math.ceil((Math.ceil(h / SEG) * w) / 64);
      const smR = this.agg > 0 ? Math.max(1, 2 >> this.o.halvings) : 0;
      const n4 = Math.ceil(n / 4);

      this.uni("uuuuu", [w, h, n, this.o.norm ? 1 : 0, smR], this.u.normSmooth);
      const rim = Math.max(2, this.winR);
      this.uni("uuuuff", [w, h, n, this.o.peakR, this.qscale, rim], this.u.peak);

      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();

      // Flush trailing 1..3 slices into the last rgba16float volume layer if n % 4 != 0.
      const rem = n & 3;
      if (rem > 0) {
        this.uni("uuu", [w, h, rem], this.u.packTail);
        this.dispatch(pass, "packVol4", this.g.packTail[n >> 2], g16(w), g16(h));
      }

      this.dispatch(pass, "normSmooth", this.g.normSmooth, g16(w), g16(h));

      if (this.agg > 0) {
        const fb = this.ensureFinBufs();
        this.uni("uuif", [w, h, this.agg, this.o.aggEps], this.u.box);
        if (fb.volRef !== this.vol || !fb.gHA || fb.gHA.length < n4) {
          fb.gHA = Array.from({ length: this.cap4 }, (_, l) => {
            this.uni("uuiu", [w, h, this.agg, l], this.u.boxHA[l]);
            return this.bg("boxHA4", [this.volArr, this.nrm, fb.tmpP, fb.tmpIP, this.u.boxHA[l]]);
          });
          fb.gVQ = this.volLayers.map((lv) => this.bg("boxVQ4", [fb.tmpP, fb.tmpIP, this.nrm, lv, this.u.box]));
          fb.volRef = this.vol;
          fb.lastAgg = this.agg;
        } else if (fb.lastAgg !== this.agg) {
          for (let l = 0; l < n4; l++) this.uni("uuiu", [w, h, this.agg, l], this.u.boxHA[l]);
          fb.lastAgg = this.agg;
        }
        this.dispatch(pass, "boxHG", fb.gHG, gx128, h);
        this.dispatch(pass, "boxVG", fb.gVG, gV);
        for (let l = 0; l < n4; l++) {
          this.dispatch(pass, "boxHA4", fb.gHA[l], gx128, h);
          this.dispatch(pass, "boxVA4", fb.gVA, gV);
          this.dispatch(pass, "boxHQ4", fb.gHQ, gx128, h);
          this.dispatch(pass, "boxVQ4", fb.gVQ[l], gV);
        }
      }

      this.dispatch(pass, "peak", this.g.peak, g16(w), g16(h));

      const useWmf = this.agg > 0;
      if (useWmf) {
        this.dispatch(pass, "wmf2d", this.g.wmf, g16(w), g16(h));
      }

      const rgbWords = Math.ceil((N * 3) / 4);
      this.dispatch(pass, "packRGB3", this.g.packRgb, Math.ceil(rgbWords / 256));
      pass.end();

      // Single staging readback for diopter, conf, packed RGB, and alignment scales.
      const oConf = N * 4, oRgb = N * 8, oXf = oRgb + rgbWords * 4, totalBytes = oXf + n * 16;
      let stage;
      if (!sh.stageBusy) {
        sh.stageBusy = true;
        if (!sh.stage || sh.stageSize < totalBytes) {
          sh.stage?.destroy();
          sh.stage = d.createBuffer({ size: totalBytes, usage: U.MAP_READ | U.COPY_DST });
          sh.stageSize = totalBytes;
        }
        stage = sh.stage;
      } else {
        tempStage = d.createBuffer({ size: totalBytes, usage: U.MAP_READ | U.COPY_DST });
        stage = tempStage;
      }
      enc.copyBufferToBuffer(useWmf ? this.tmp1 : this.dio, 0, stage, 0, N * 4);
      enc.copyBufferToBuffer(this.conf, 0, stage, oConf, N * 4);
      enc.copyBufferToBuffer(this.m0, 0, stage, oRgb, rgbWords * 4);
      enc.copyBufferToBuffer(this.xform, 0, stage, oXf, n * 16);
      d.queue.submit([enc.finish()]);
      const oom = await d.popErrorScope();
      scopeOpen = false;
      if (oom) { this.oomFailed = true; throw new Error(`WebGPU out of memory in finish: ${oom.message}`); }

      await stage.mapAsync(GPUMapMode.READ);
      const map = stage.getMappedRange();
      // Distinct ArrayBuffers so dff-worker.js can transfer [diopter, conf, colours] independently.
      const diopter = new Float32Array(N); diopter.set(new Float32Array(map, 0, N));
      const confOut = new Float32Array(N); confOut.set(new Float32Array(map, oConf, N));
      const colours = new Uint8Array(N * 3); colours.set(new Uint8Array(map, oRgb, N * 3));
      const xf = new Float32Array(map, oXf, n * 4);
      const scales = new Float32Array(n);
      for (let k = 0; k < n; k++) scales[k] = xf[k * 4];
      stage.unmap();
      if (!tempStage) sh.stageBusy = false;

      return {
        w, h, diopter, diopterSmooth: diopter, conf: confOut, colours, scales,
        pushMs: this.pushMs, finishMs: performance.now() - t0,
      };
    } finally {
      if (scopeOpen) d.popErrorScope().catch(() => {});
      if (tempStage) tempStage.destroy();
      else if (sh.stageBusy) { try { sh.stage?.unmap(); } catch {} sh.stageBusy = false; }
      this.free();
    }
  }

  free() {
    this.out?.destroy(); this.out = null;
    if (this.ownsPool && !this.oomFailed && this.m0) {
      this.shared.pool = {
        key: this.poolKey, res: this.res, finRes: this.finRes, finBufs: this.finBufs,
        m0: this.m0, tmp1: this.tmp1, sBuf: this.sBuf, q: this.q, qt: this.qt, st: this.st,
        aif: this.aif, nrm: this.nrm, dio: this.dio, conf: this.conf, decided: this.decided,
        xform: this.xform, labels: this.labels, xfCap: this.xfCap,
        src: this.src, srcView: this.srcView,
        vol: this.vol, volArr: this.volArr, volLayers: this.volLayers, cap: this.cap, cap4: this.cap4,
        u: this.u, g: this.g,
      };
      this.shared.poolBusy = false;
      this.ownsPool = false;
    } else {
      for (const b of this.res) b.destroy();
      for (const b of this.finRes) b.destroy();
      this.src?.destroy();
      this.vol?.destroy();
      if (this.ownsPool) { this.shared.pool = null; this.shared.poolBusy = false; this.ownsPool = false; }
    }
    this.res = []; this.finRes = []; this.finBufs = null;
    this.src = null; this.srcView = null;
    this.vol = null; this.volArr = null; this.volLayers = [];
    this.g = null; this.u = null; this.m0 = null; this.cap = 0; this.cap4 = 0;
  }
}
