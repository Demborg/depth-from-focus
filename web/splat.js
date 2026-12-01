// Surface-aligned Elliptical Weighted Average (EWA) Gaussian splatting in WebGL2 (Botsch/Zwicker).
//
// Normals & metric splat footprints are baked once per cloud on the GPU (<1 ms):
//   Bake A/B (smoothH, smoothV): separable 7x7 masked box smooth on the R32F depth texture.
//   Bake C   (norm):             central-difference camera-ray normals + 1/cos(theta) metric radius
//                                packed into an RGBA16F texture sampled via texelFetch per vertex.
//
// Each frame renders 3 lightweight passes:
//   Pass 1 (depth):   ray-plane intersect gl_PointCoord onto each surfel disk, writing depth pushed
//                     back by tolerance eps so co-planar neighbors share the front surface.
//   Pass 2 (accum):   additively accumulate Gaussian-weighted RGB (w * color, w) into RGBA16F for
//                     all surfels passing Pass 1's depth test (order-independent, zero sorting).
//   Pass 3 (resolve): normalize accum.rgb / accum.a onto the main framebuffer while copying the
//                     splatted depth so grid, gizmo, and measurement lines occlude cleanly.
import * as THREE from "three";

const QUAD_VERT = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const SMOOTH_H_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tDepth;
uniform ivec2 uSize;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float s = 0.0, c = 0.0;
  for (int dx = -3; dx <= 3; dx++) {
    int x = p.x + dx;
    if (x >= 0 && x < uSize.x) {
      float z = texelFetch(tDepth, ivec2(x, p.y), 0).r;
      if (z > 0.0) { s += z; c += 1.0; }
    }
  }
  fragColor = vec4(s, c, 0.0, 0.0);
}`;

const SMOOTH_V_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tH;
uniform sampler2D tDepth;
uniform ivec2 uSize;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float z0 = texelFetch(tDepth, p, 0).r;
  if (z0 <= 0.0) { fragColor = vec4(0.0); return; }
  float s = 0.0, c = 0.0;
  for (int dy = -3; dy <= 3; dy++) {
    int y = p.y + dy;
    if (y >= 0 && y < uSize.y) {
      vec2 sc = texelFetch(tH, ivec2(p.x, y), 0).rg;
      s += sc.x; c += sc.y;
    }
  }
  fragColor = vec4(c > 0.0 ? s / c : z0, 0.0, 0.0, 0.0);
}`;

const NORM_FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tSmooth;
uniform sampler2D tDepth;
uniform ivec2 uSize;
uniform float uFocal;
uniform mat3 uBasis;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float zRaw = texelFetch(tDepth, p, 0).r;
  float zp = texelFetch(tSmooth, p, 0).r;
  if (zRaw <= 0.0 || zp <= 0.0) { fragColor = vec4(0.0, 0.0, 1.0, 0.0); return; }
  float lim = 0.04 * zp;
  float zL = p.x >= 2 ? texelFetch(tSmooth, p + ivec2(-2, 0), 0).r : 0.0;
  float zR = p.x + 2 < uSize.x ? texelFetch(tSmooth, p + ivec2(2, 0), 0).r : 0.0;
  bool okL = zL > 0.0 && abs(zL - zp) <= lim;
  bool okR = zR > 0.0 && abs(zR - zp) <= lim;
  float zx = (okL && okR) ? (zR - zL) * 0.25 : okR ? (zR - zp) * 0.5 : okL ? (zp - zL) * 0.5 : 0.0;
  float zU = p.y >= 2 ? texelFetch(tSmooth, p + ivec2(0, -2), 0).r : 0.0;
  float zD = p.y + 2 < uSize.y ? texelFetch(tSmooth, p + ivec2(0, 2), 0).r : 0.0;
  bool okU = zU > 0.0 && abs(zU - zp) <= lim;
  bool okD = zD > 0.0 && abs(zD - zp) <= lim;
  float zy = (okU && okD) ? (zD - zU) * 0.25 : okD ? (zD - zp) * 0.5 : okU ? (zp - zU) * 0.5 : 0.0;
  float u = (float(p.x) + 0.5 - 0.5 * float(uSize.x)) / uFocal;
  float v = (float(p.y) + 0.5 - 0.5 * float(uSize.y)) / uFocal;
  float s = zp / uFocal;
  vec3 n = vec3(zx, zy, -(s + u * zx + v * zy));
  float tLen = length(n.xy);
  float maxT = 2.2 * abs(n.z);
  if (tLen > maxT) n.xy *= maxT / tLen;
  n = normalize(n);
  vec3 wn = normalize(uBasis * n);
  // Mild foreshortening boost (capped at ~1.5x) so tilted planes close gaps without blurring texture.
  float cosCap = max(0.65, -dot(vec3(u, v, 1.0), n) / length(vec3(u, v, 1.0)));
  float psize = zRaw / (uFocal * cosCap);
  fragColor = vec4(wn, psize);
}`;

const SPLAT_VERT = /* glsl */ `
precision highp float;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform sampler2D uNormTex;
uniform float uScale;
uniform float uFocalY;
in vec3 position;
in vec3 color;
in vec2 aPx;
out vec3 vColor;
out vec3 vCenter;
out vec3 vNormal;
out float vRadius;

void main() {
  vec4 pe = modelViewMatrix * vec4(position, 1.0);
  float d = -pe.z;
  if (d <= 0.004) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec4 np = texelFetch(uNormTex, ivec2(aPx), 0);
  vec3 ne = normalize(mat3(modelViewMatrix) * np.xyz);
  vec3 viewDir = normalize(-pe.xyz);
  if (dot(ne, viewDir) < 0.0) ne = -ne;
  // Gently ease extreme grazing normals (>80 deg) toward viewDir so edge-on sheets don't alias out.
  float cosV = dot(ne, viewDir);
  if (cosV < 0.18) {
    ne = normalize(mix(ne, viewDir, (0.18 - cosV) * 2.0));
  }
  float r = np.w * uScale;
  float rPx = clamp((r * uFocalY) / d, 0.75, 64.0);
  vRadius = (rPx * d) / uFocalY;
  vCenter = pe.xyz;
  vNormal = ne;
  vColor = color;
  gl_Position = projectionMatrix * pe;
  gl_PointSize = 2.0 * rPx + 1.5;
}`;

const SPLAT_INTERSECT = /* glsl */ `
  vec2 ndc = (gl_FragCoord.xy / uViewport) * 2.0 - 1.0;
  vec3 ray = vec3(ndc.x / uProjXY.x, ndc.y / uProjXY.y, -1.0);
  float denom = dot(ray, vNormal);
  if (denom >= -1e-4) discard;
  float t = dot(vCenter, vNormal) / denom;
  if (t <= 0.004) discard;
  vec3 diff = t * ray - vCenter;
  float r2 = dot(diff, diff) / (vRadius * vRadius);
  if (r2 > 1.0) discard;`;

const DEPTH_FRAG = /* glsl */ `
precision highp float;
uniform vec2 uViewport;
uniform vec2 uProjXY;
uniform vec2 uProjZ;
in vec3 vColor;
in vec3 vCenter;
in vec3 vNormal;
in float vRadius;
out vec4 fragColor;

void main() {
${SPLAT_INTERSECT}
  float eps = max(1.0 * vRadius, 0.003 * t);
  float tOff = t + eps;
  float zNdc = (uProjZ.x * (-tOff) + uProjZ.y) / tOff;
  gl_FragDepth = clamp(0.5 * zNdc + 0.5, 0.0, 1.0);
  fragColor = vec4(0.0);
}`;

const ACCUM_FRAG = /* glsl */ `
precision highp float;
uniform vec2 uViewport;
uniform vec2 uProjXY;
uniform vec2 uProjZ;
in vec3 vColor;
in vec3 vCenter;
in vec3 vNormal;
in float vRadius;
out vec4 fragColor;

void main() {
${SPLAT_INTERSECT}
  float zNdc = (uProjZ.x * (-t) + uProjZ.y) / t;
  gl_FragDepth = clamp(0.5 * zNdc + 0.5, 0.0, 1.0);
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
  vec4 acc = texture(tAccum, vUv);
  if (acc.a < 1e-4) discard;
  gl_FragDepth = texture(tDepth, vUv).r;
  fragColor = vec4(acc.rgb / acc.a, 1.0);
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
    uniforms: { tH: { value: null }, tDepth: { value: null }, uSize: { value: new THREE.Vector2() } },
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

  let rtNorm = null;

  const sharedUniforms = {
    uNormTex: { value: null },
    uScale: { value: 1.3 },
    uFocalY: { value: h0 * 0.5 },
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

  /** Upload masked depth Z (w x h) and bake smoothed world normals + metric radii on the GPU. */
  function setCloud(geo, { Z, w, h, f, basis: [c0, c1, c2] }) {
    splatPoints.geometry = geo;
    if (!rtNorm || rtNorm.width !== w || rtNorm.height !== h) {
      rtNorm?.dispose();
      rtNorm = new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType, format: THREE.RGBAFormat,
        minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
        depthBuffer: false, stencilBuffer: false,
      });
    }
    const depthTex = new THREE.DataTexture(Z, w, h, THREE.RedFormat, THREE.FloatType);
    depthTex.minFilter = depthTex.magFilter = THREE.NearestFilter;
    depthTex.generateMipmaps = false;
    depthTex.needsUpdate = true;

    const rtH = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType, format: THREE.RGFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthBuffer: false, stencilBuffer: false,
    });
    const rtV = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType, format: THREE.RedFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthBuffer: false, stencilBuffer: false,
    });

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    smoothHMat.uniforms.tDepth.value = depthTex;
    smoothHMat.uniforms.uSize.value.set(w, h);
    quadMesh.material = smoothHMat;
    renderer.setRenderTarget(rtH);
    renderer.render(quadScene, quadCam);

    smoothVMat.uniforms.tH.value = rtH.texture;
    smoothVMat.uniforms.tDepth.value = depthTex;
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
    renderer.setRenderTarget(rtNorm);
    renderer.render(quadScene, quadCam);

    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    depthTex.dispose();
    rtH.dispose();
    rtV.dispose();
    sharedUniforms.uNormTex.value = rtNorm.texture;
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
      splatPoints.material = depthMat;
      renderer.render(splatScene, camera);

      // Pass 2: order-independent EWA Gaussian accumulation.
      splatPoints.material = accumMat;
      renderer.render(splatScene, camera);

      // Pass 3: normalize onto main canvas + write splat depth, then overlay scene helpers.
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
