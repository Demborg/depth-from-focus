// Surface-aligned Anisotropic Elliptical Weighted Average (EWA) Gaussian splatting in WebGL2
// (Botsch/Zwicker):
//
// Normals, bilateral depth denoise & capture-incidence cosines are baked once per cloud on the GPU:
//   Bake A/B (smoothH, smoothV): separable 11x11 depth-aware bilateral smooth on the R32F depth
//                                texture (flattens surface micro-ripples without crossing edges).
//   Bake C   (norm):             bilateral-smoothed camera-ray normals (octahedral-packed in RG),
//                                ray-aligned denoise ratio (B), and true capture-ray cos(theta) (A).
//
// Each frame renders 3 lightweight passes:
//   Pass 1 (depth):   ray-plane intersect gl_PointCoord onto each anisotropic elliptical surfel,
//                     culling grazing occlusion curtains and writing epsilon-offset depth.
//   Pass 2 (accum):   additively accumulate Gaussian-weighted RGB (w * color, w) into RGBA16F for
//                     all surfels passing Pass 1's depth test (order-independent, zero sorting).
//   Pass 3 (resolve): normalize accum.rgb / accum.a with outer-silhouette anti-aliasing onto the
//                     main framebuffer while copying splat depth for scene overlays.
import * as THREE from "three";

const QUAD_VERT = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

// Separable 11x11 depth-aware bilateral smooth (sigma_s = 3.2 px, sigma_r = 1.5% depth, hard
// jump cutoff 3.2%): flattens flat-surface depth ripples without bleeding across depth edges.
const bilateralFrag = (srcName, axis) => /* glsl */ `
precision highp float;
uniform sampler2D ${srcName};
uniform ivec2 uSize;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float z0 = texelFetch(${srcName}, p, 0).r;
  if (z0 <= 0.0) { fragColor = vec4(0.0); return; }
  float invSigR = 1.0 / (0.015 * z0);
  float lim = 0.032 * z0;
  float s = z0, c = 1.0;
  for (int d = -5; d <= 5; d++) {
    if (d == 0) continue;
    ivec2 q = p + ivec2(${axis === "x" ? "d, 0" : "0, d"});
    if (q.${axis} >= 0 && q.${axis} < uSize.${axis}) {
      float z = texelFetch(${srcName}, q, 0).r;
      if (z > 0.0) {
        float dz = z - z0;
        if (abs(dz) <= lim) {
          float dr = dz * invSigR;
          float w = exp(-0.0488 * float(d * d) - 0.5 * dr * dr);
          s += w * z; c += w;
        }
      }
    }
  }
  fragColor = vec4(s / c, 0.0, 0.0, 0.0);
}`;

const SMOOTH_H_FRAG = bilateralFrag("tDepth", "x");
const SMOOTH_V_FRAG = bilateralFrag("tH", "y");

const OCT_ENCODE = /* glsl */ `
vec2 octEncode(vec3 n) {
  n /= (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return n.xy;
}`;

const OCT_DECODE = /* glsl */ `
vec3 octDecode(vec2 f) {
  vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  float t = max(-n.z, 0.0);
  n.x += n.x >= 0.0 ? -t : t;
  n.y += n.y >= 0.0 ? -t : t;
  return normalize(n);
}`;

const NORM_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tSmooth;
uniform sampler2D tDepth;
uniform ivec2 uSize;
uniform float uFocal;
uniform mat3 uBasis;
out vec4 fragColor;
${OCT_ENCODE}
float gradAxis(ivec2 p, ivec2 dir, float zp, float lim) {
  for (int st = 2; st >= 1; st--) {
    ivec2 pL = p - dir * st, pR = p + dir * st;
    float zL = (pL.x >= 0 && pL.y >= 0) ? texelFetch(tSmooth, pL, 0).r : 0.0;
    float zR = (pR.x < uSize.x && pR.y < uSize.y) ? texelFetch(tSmooth, pR, 0).r : 0.0;
    bool okL = zL > 0.0 && abs(zL - zp) <= lim;
    bool okR = zR > 0.0 && abs(zR - zp) <= lim;
    float inv = 1.0 / float(st);
    if (okL && okR) return (zR - zL) * (0.5 * inv);
    if (okR) return (zR - zp) * inv;
    if (okL) return (zp - zL) * inv;
  }
  return 0.0;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float zRaw = texelFetch(tDepth, p, 0).r;
  float zp = texelFetch(tSmooth, p, 0).r;
  if (zRaw <= 0.0 || zp <= 0.0) { fragColor = vec4(0.0, 0.0, 1.0, 0.0); return; }
  float lim = 0.032 * zp;
  float zx = gradAxis(p, ivec2(1, 0), zp, lim);
  float zy = gradAxis(p, ivec2(0, 1), zp, lim);
  float u = (float(p.x) + 0.5 - 0.5 * float(uSize.x)) / uFocal;
  float v = (float(p.y) + 0.5 - 0.5 * float(uSize.y)) / uFocal;
  float s = zp / uFocal;
  vec3 nRaw = vec3(zx, zy, -(s + u * zx + v * zy));
  // True un-clamped incidence cosine to the capture ray (near 0 on occlusion ramps / curtains).
  float cosCap = -dot(normalize(vec3(u, v, 1.0)), normalize(nRaw));
  // Cap rendered normal tilt at ~75 deg (tan <= 3.8) so steeply tilted planes stay aligned.
  vec3 n = nRaw;
  float tLen = length(n.xy);
  float maxT = 3.8 * abs(n.z);
  if (tLen > maxT) n.xy *= maxT / tLen;
  vec3 wn = normalize(uBasis * normalize(n));
  float zRatio = clamp(zp / zRaw, 0.97, 1.03);
  fragColor = vec4(octEncode(wn), zRatio, cosCap);
}`;

const SPLAT_VERT = /* glsl */ `
precision highp float;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform sampler2D uNormTex;
uniform float uScale;
uniform float uFocalY;
uniform float uCapFocal;
uniform vec3 uCapFwd;
uniform float uMinCos;
in vec3 position;
in vec3 color;
in vec2 aPx;
out vec3 vColor;
out vec3 vCenter;
out vec3 vNormal;
out vec3 vMaj;
out float vRadius;
${OCT_DECODE}

void main() {
  ivec2 px = ivec2(aPx);
  vec4 np = texelFetch(uNormTex, px, 0);
  float cosCap = np.w;
  if (cosCap < uMinCos) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec3 worldPos = position * np.z;
  vec4 pe = modelViewMatrix * vec4(worldPos, 1.0);
  float d = -pe.z;
  if (d <= 0.004) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec4 clip = projectionMatrix * pe;
  if (abs(clip.x) > clip.w * 1.15 || abs(clip.y) > clip.w * 1.15) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  // Screen-space grid LOD: when capture pixels project well below 1 px on screen (zoomed out /
  // top-down), decimate 4x or 16x deterministically on the capture grid and widen surviving surfels.
  float zCap = max(0.01, dot(worldPos, uCapFwd));
  float rMinRaw = (zCap / uCapFocal) * uScale;
  float rMinPx = (uFocalY / d) * rMinRaw;
  if (rMinPx < 0.26) {
    if (((px.x | px.y) & 3) != 0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    rMinRaw *= 3.6;
  } else if (rMinPx < 0.52) {
    if (((px.x | px.y) & 1) != 0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    rMinRaw *= 1.85;
  }
  vec3 wn = octDecode(np.xy);
  vec3 ne = normalize(mat3(modelViewMatrix) * wn);
  vec3 viewDir = normalize(-pe.xyz);
  if (dot(ne, viewDir) < 0.0) ne = -ne;
  // Gently ease extreme view grazing normals (>81 deg) toward viewDir so edge-on sheets don't alias out.
  float cosV = dot(ne, viewDir);
  if (cosV < 0.16) {
    ne = normalize(mix(ne, viewDir, (0.16 - cosV) * 2.5));
  }
  // Exact anisotropic EWA surfel footprint: minor axis = capture pixel width (z / f),
  // major axis stretched by 1 / cos(theta_cap) along capture foreshortening (capped at 3.5x,
  // tapering back toward isotropic only at extreme grazing angles below cosCap = 0.20).
  float rMin = max(rMinRaw, (0.70 * d) / uFocalY);
  float stretch = min(1.0 / max(cosCap, 0.285), 3.5);
  stretch = mix(1.0, stretch, smoothstep(0.12, 0.20, cosCap));
  float cosEff = 1.0 / stretch;
  float rMaj = rMin * stretch;
  vec3 capDir = normalize(pe.xyz - modelViewMatrix[3].xyz);
  vec3 pTan = capDir - dot(capDir, ne) * ne;
  float pLen = length(pTan);
  vec3 tPar = pLen > 1e-4 ? pTan / pLen : normalize(cross(ne, abs(ne.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
  vec3 tPerp = cross(ne, tPar);
  vec3 e1 = rMaj * tPar;
  vec3 e2 = rMin * tPerp;
  float pxD = pe.x / d, pyD = pe.y / d;
  float hx = (uFocalY / d) * length(vec2(e1.x + pxD * e1.z, e2.x + pxD * e2.z));
  float hy = (uFocalY / d) * length(vec2(e1.y + pyD * e1.z, e2.y + pyD * e2.z));
  float rPx = max(hx, hy);
  if (rPx > 64.0) {
    rMin *= 64.0 / rPx;
    rPx = 64.0;
  }
  rPx = max(rPx, 0.70);
  // Negative vRadius signals the fast gl_PointCoord disk path for tiny screen-space splats (<=1.75 px),
  // skipping per-fragment 3D ray-plane intersection where ellipse foreshortening is sub-pixel.
  bool smallSplat = rPx <= 1.75;
  vRadius = smallSplat ? -rMin : rMin;
  vMaj = (!smallSplat && pLen > 1e-4) ? tPar * sqrt(max(0.0, 1.0 - cosEff * cosEff)) : vec3(0.0);
  vCenter = pe.xyz;
  vNormal = ne;
  vColor = color;
  gl_Position = clip;
  gl_PointSize = 2.0 * rPx + 0.75;
}`;

const SPLAT_FRAG_HEAD = /* glsl */ `
precision highp float;
uniform vec2 uViewport;
uniform vec2 uProjXY;
uniform vec2 uProjZ;
in vec3 vColor;
in vec3 vCenter;
in vec3 vNormal;
in vec3 vMaj;
in float vRadius;
out vec4 fragColor;`;

const SPLAT_INTERSECT = /* glsl */ `
  vec2 ndc = (gl_FragCoord.xy / uViewport) * 2.0 - 1.0;
  vec3 ray = vec3(ndc.x / uProjXY.x, ndc.y / uProjXY.y, -1.0);
  float denom = dot(ray, vNormal);
  if (denom >= -1e-4) discard;
  t = dot(vCenter, vNormal) / denom;
  if (t <= 0.004) discard;
  vec3 diff = t * ray - vCenter;
  float m = dot(diff, vMaj);
  r2 = (dot(diff, diff) - m * m) / (vRadius * vRadius);
  if (r2 > 1.0) discard;`;

const DEPTH_FRAG = `${SPLAT_FRAG_HEAD}
void main() {
  float t, r2, rad = abs(vRadius);
  if (vRadius < 0.0) {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    if (dot(p, p) > 1.0) discard;
    t = -vCenter.z;
  } else {
${SPLAT_INTERSECT}
  }
  float tOff = t + max(1.4 * rad, 0.002 * t);
  gl_FragDepth = clamp(0.5 * ((uProjZ.x * (-tOff) + uProjZ.y) / tOff) + 0.5, 0.0, 1.0);
  fragColor = vec4(0.0);
}`;

const ACCUM_FRAG = `${SPLAT_FRAG_HEAD}
void main() {
  float t, r2;
  if (vRadius < 0.0) {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    r2 = dot(p, p);
    if (r2 > 1.0) discard;
    gl_FragDepth = gl_FragCoord.z;
  } else {
${SPLAT_INTERSECT}
    gl_FragDepth = clamp(0.5 * ((uProjZ.x * (-t) + uProjZ.y) / t) + 0.5, 0.0, 1.0);
  }
  // Crisp truncated Gaussian (1.0 at centre, exact 0.0 at r2 = 1.0): keeps texture sharp while
  // smoothly interpolating across inter-pixel gaps.
  float w = (exp(-3.5 * r2) - 0.030197) * 1.031138;
  fragColor = vec4(vColor * w, w);
}`;

const RESOLVE_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tAccum;
uniform sampler2D tDepth;
in vec2 vUv;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 sz = textureSize(tAccum, 0) - 1;
  vec4 acc = texelFetch(tAccum, p, 0);
  if (acc.a < 1e-4) discard;
  gl_FragDepth = texelFetch(tDepth, p, 0).r;
  // Anti-alias ONLY true outer silhouettes (touching empty background), keeping all interior
  // foreground-over-background edges 100% opaque with zero dark halo/crease.
  float aL = texelFetch(tAccum, max(p - ivec2(1, 0), ivec2(0)), 0).a;
  float aR = texelFetch(tAccum, min(p + ivec2(1, 0), sz), 0).a;
  float aD = texelFetch(tAccum, max(p - ivec2(0, 1), ivec2(0)), 0).a;
  float aU = texelFetch(tAccum, min(p + ivec2(0, 1), sz), 0).a;
  bool silhouette = min(min(aL, aR), min(aD, aU)) < 0.01;
  float alpha = silhouette ? smoothstep(0.0, 0.35, acc.a) : 1.0;
  fragColor = vec4(acc.rgb / acc.a, alpha);
}`;

export function createSplatRenderer(renderer) {
  const gl = renderer.getContext();
  const supported = gl instanceof WebGL2RenderingContext && !!renderer.extensions.get("EXT_color_buffer_float");
  if (!supported) return null;

  const size = new THREE.Vector2();
  renderer.getDrawingBufferSize(size);
  const w0 = Math.max(1, size.x), h0 = Math.max(1, size.y);

  const rt = new THREE.WebGLRenderTarget(w0, h0, {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: true,
    stencilBuffer: false,
  });
  rt.depthTexture = new THREE.DepthTexture(w0, h0, THREE.UnsignedIntType);
  rt.depthTexture.format = THREE.DepthFormat;

  const quadGeo = new THREE.BufferGeometry();
  quadGeo.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  const quadCam = new THREE.Camera();
  const quadScene = new THREE.Scene();
  const quadMesh = new THREE.Mesh(quadGeo, null);
  quadMesh.frustumCulled = false;
  quadScene.add(quadMesh);

  // GPU normal-baking materials (reused across clouds; intermediate RTs are transient).
  const smoothHMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: { tDepth: { value: null }, uSize: { value: new THREE.Vector2() } },
    vertexShader: QUAD_VERT, fragmentShader: SMOOTH_H_FRAG, depthTest: false, depthWrite: false,
  });
  const smoothVMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: { tH: { value: null }, uSize: { value: new THREE.Vector2() } },
    vertexShader: QUAD_VERT, fragmentShader: SMOOTH_V_FRAG, depthTest: false, depthWrite: false,
  });
  const normMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {
      tSmooth: { value: null }, tDepth: { value: null },
      uSize: { value: new THREE.Vector2() }, uFocal: { value: 1602 }, uBasis: { value: new THREE.Matrix3() },
    },
    vertexShader: QUAD_VERT, fragmentShader: NORM_FRAG, depthTest: false, depthWrite: false,
  });

  let rtNorm = null, rtNorm2 = null, drawCount1 = 0, drawCount2 = 0;

  const sharedUniforms = {
    uNormTex: { value: null },
    uScale: { value: 1.3 },
    uFocalY: { value: h0 * 0.5 },
    uCapFocal: { value: 1602 },
    uCapFwd: { value: new THREE.Vector3(0, 0, -1) },
    uMinCos: { value: 0.14 },
    uViewport: { value: new THREE.Vector2(w0, h0) },
    uProjXY: { value: new THREE.Vector2(1, 1) },
    uProjZ: { value: new THREE.Vector2(-1, -0.01) },
  };

  const depthMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: sharedUniforms,
    vertexShader: SPLAT_VERT,
    fragmentShader: DEPTH_FRAG,
    colorWrite: false,
    depthTest: true,
    depthWrite: true,
  });

  const accumMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: sharedUniforms,
    vertexShader: SPLAT_VERT,
    fragmentShader: ACCUM_FRAG,
    depthTest: true,
    depthWrite: false,
    transparent: true,
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneFactor,
    blendEquationAlpha: THREE.AddEquation,
    blendSrcAlpha: THREE.OneFactor,
    blendDstAlpha: THREE.OneFactor,
  });

  const splatScene = new THREE.Scene();
  const splatPoints = new THREE.Points(new THREE.BufferGeometry(), depthMat);
  splatPoints.frustumCulled = false;
  splatScene.add(splatPoints);

  const resolveMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {
      tAccum: { value: rt.texture },
      tDepth: { value: rt.depthTexture },
    },
    vertexShader: QUAD_VERT,
    fragmentShader: RESOLVE_FRAG,
    depthTest: true,
    depthWrite: true,
    transparent: true,
    blending: THREE.NormalBlending,
  });

  const clearCol = new THREE.Color(0x000000);

  function syncSize() {
    renderer.getDrawingBufferSize(size);
    const nw = Math.max(1, size.x), nh = Math.max(1, size.y);
    if (rt.width !== nw || rt.height !== nh) {
      rt.setSize(nw, nh);
      sharedUniforms.uViewport.value.set(nw, nh);
    }
  }

  function bakeNormalMap(Z, target, w, h, f, [c0, c1, c2]) {
    const depthTex = new THREE.DataTexture(Z, w, h, THREE.RedFormat, THREE.FloatType);
    depthTex.minFilter = depthTex.magFilter = THREE.NearestFilter;
    depthTex.generateMipmaps = false;
    depthTex.needsUpdate = true;

    const rtH = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType, format: THREE.RedFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthBuffer: false, stencilBuffer: false,
    });
    const rtV = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType, format: THREE.RedFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthBuffer: false, stencilBuffer: false,
    });

    smoothHMat.uniforms.tDepth.value = depthTex;
    smoothHMat.uniforms.uSize.value.set(w, h);
    quadMesh.material = smoothHMat;
    renderer.setRenderTarget(rtH);
    renderer.render(quadScene, quadCam);

    smoothVMat.uniforms.tH.value = rtH.texture;
    smoothVMat.uniforms.uSize.value.set(w, h);
    quadMesh.material = smoothVMat;
    renderer.setRenderTarget(rtV);
    renderer.render(quadScene, quadCam);

    normMat.uniforms.tSmooth.value = rtV.texture;
    normMat.uniforms.tDepth.value = depthTex;
    normMat.uniforms.uSize.value.set(w, h);
    normMat.uniforms.uFocal.value = f;
    normMat.uniforms.uBasis.value.set(
      c0[0], c1[0], c2[0],
      c0[1], c1[1], c2[1],
      c0[2], c1[2], c2[2],
    );
    quadMesh.material = normMat;
    renderer.setRenderTarget(target);
    renderer.render(quadScene, quadCam);

    depthTex.dispose();
    rtH.dispose();
    rtV.dispose();
  }

  /** Upload masked depth Z (and optional dual-layer Z2) and bake bilateral-smoothed normals on GPU. */
  function setCloud(geo, { Z, Z2 = null, count, count1, count2 = 0, w, h, f, basis }) {
    splatPoints.geometry = geo;
    const ensureNorm = (cur) => {
      if (cur && cur.width === w && cur.height === h) return cur;
      cur?.dispose();
      return new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType, format: THREE.RGBAFormat,
        minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
        depthBuffer: false, stencilBuffer: false,
      });
    };
    rtNorm = ensureNorm(rtNorm);
    drawCount1 = count1 ?? count ?? geo.getAttribute("position").count;
    drawCount2 = Z2 && count2 > 0 ? count2 : 0;
    if (drawCount2 > 0) rtNorm2 = ensureNorm(rtNorm2);

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    bakeNormalMap(Z, rtNorm, w, h, f, basis);
    if (drawCount2 > 0) bakeNormalMap(Z2, rtNorm2, w, h, f, basis);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    const [, , c2] = basis;
    sharedUniforms.uNormTex.value = rtNorm.texture;
    sharedUniforms.uCapFocal.value = f;
    sharedUniforms.uCapFwd.value.set(c2[0], c2[1], c2[2]);
  }

  function drawLayers(mat, camera) {
    splatPoints.material = mat;
    if (drawCount2 > 0 && rtNorm2) {
      sharedUniforms.uNormTex.value = rtNorm.texture;
      splatPoints.geometry.setDrawRange(0, drawCount1);
      renderer.render(splatScene, camera);
      sharedUniforms.uNormTex.value = rtNorm2.texture;
      splatPoints.geometry.setDrawRange(drawCount1, drawCount2);
      renderer.render(splatScene, camera);
      splatPoints.geometry.setDrawRange(0, drawCount1 + drawCount2);
      sharedUniforms.uNormTex.value = rtNorm.texture;
    } else {
      renderer.render(splatScene, camera);
    }
  }

  return {
    setScale(s) { sharedUniforms.uScale.value = s; },
    setCloud,
    render(scene, camera, hideObj) {
      if (!sharedUniforms.uNormTex.value) return;
      syncSize();
      const e = camera.projectionMatrix.elements;
      sharedUniforms.uProjXY.value.set(e[0], e[5]);
      sharedUniforms.uProjZ.value.set(e[10], e[14]);
      sharedUniforms.uFocalY.value = rt.height * 0.5 * e[5];

      // Pass 1: epsilon-offset visibility depth pass.
      const prevAutoClear = renderer.autoClear;
      renderer.setRenderTarget(rt);
      renderer.autoClear = false;
      renderer.setClearColor(clearCol, 0);
      renderer.clear(true, true, false);
      drawLayers(depthMat, camera);

      // Pass 2: order-independent EWA Gaussian accumulation.
      drawLayers(accumMat, camera);

      // Pass 3: normalize onto main canvas with silhouette AA + write splat depth, then scene helpers.
      renderer.setRenderTarget(null);
      renderer.setClearColor(scene.background ?? clearCol, 1);
      renderer.clear(true, true, false);
      quadMesh.material = resolveMat;
      renderer.render(quadScene, quadCam);

      const prevVis = hideObj ? hideObj.visible : false;
      if (hideObj) hideObj.visible = false;
      const prevBg = scene.background;
      scene.background = null;
      renderer.render(scene, camera);
      scene.background = prevBg;
      if (hideObj) hideObj.visible = prevVis;
      renderer.autoClear = prevAutoClear;
    },
    dispose() {
      rt.depthTexture?.dispose();
      rt.dispose();
      rtNorm?.dispose();
      rtNorm2?.dispose();
      smoothHMat.dispose();
      smoothVMat.dispose();
      normMat.dispose();
      depthMat.dispose();
      accumMat.dispose();
      resolveMat.dispose();
      quadGeo.dispose();
    },
  };
}
