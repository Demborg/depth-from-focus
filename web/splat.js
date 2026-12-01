// Surface-aligned Elliptical Weighted Average (EWA) Gaussian splatting in WebGL2 (Botsch/Zwicker).
//
// Each point is rendered as a 3D metric disk lying in its estimated surface tangent plane:
//   Pass 1 (depth):  ray-plane intersect gl_PointCoord onto each disk, write depth shifted back
//                    by a small tolerance eps so co-planar neighbors share the front surface.
//   Pass 2 (accum):  additively accumulate Gaussian-weighted RGB (w * color, w) into RGBA16F for
//                    all surfels passing Pass 1's depth test (order-independent, zero sorting).
//   Pass 3 (resolve): normalize accum.rgb / accum.a onto the main framebuffer while copying the
//                     splatted depth so grid, gizmo, and measurement lines occlude cleanly.
import * as THREE from "three";

const SPLAT_VERT = /* glsl */ `
precision highp float;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform float uScale;
uniform float uFocalY;
in vec3 position;
in vec3 color;
in vec3 normal;
in float psize;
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
  vec3 ne = normalize(mat3(modelViewMatrix) * normal);
  vec3 viewDir = normalize(-pe.xyz);
  if (dot(ne, viewDir) < 0.0) ne = -ne;
  // Gently ease extreme grazing normals (>80 deg) toward viewDir so edge-on sheets don't alias out.
  float cosV = dot(ne, viewDir);
  if (cosV < 0.18) {
    ne = normalize(mix(ne, viewDir, (0.18 - cosV) * 2.0));
  }
  float r = psize * uScale;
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

const RESOLVE_VERT = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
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
  const w = Math.max(1, size.x), h = Math.max(1, size.y);

  const rt = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: true,
    stencilBuffer: false,
  });
  rt.depthTexture = new THREE.DepthTexture(w, h, THREE.UnsignedIntType);
  rt.depthTexture.format = THREE.DepthFormat;

  const sharedUniforms = {
    uScale: { value: 1.6 },
    uFocalY: { value: h * 0.5 },
    uViewport: { value: new THREE.Vector2(w, h) },
    uProjXY: { value: new THREE.Vector2(1, 1) },
    uProjZ: { value: new THREE.Vector2(-1, -0.02) },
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

  // Fullscreen triangle for Pass 3 resolve.
  const quadGeo = new THREE.BufferGeometry();
  quadGeo.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  const resolveMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {
      tAccum: { value: rt.texture },
      tDepth: { value: rt.depthTexture },
    },
    vertexShader: RESOLVE_VERT,
    fragmentShader: RESOLVE_FRAG,
    depthTest: true,
    depthWrite: true,
  });
  const resolveScene = new THREE.Scene();
  const resolveCam = new THREE.Camera();
  const resolveMesh = new THREE.Mesh(quadGeo, resolveMat);
  resolveMesh.frustumCulled = false;
  resolveScene.add(resolveMesh);

  const clearCol = new THREE.Color(0x000000);

  function syncSize() {
    renderer.getDrawingBufferSize(size);
    const nw = Math.max(1, size.x), nh = Math.max(1, size.y);
    if (rt.width !== nw || rt.height !== nh) {
      rt.setSize(nw, nh);
      sharedUniforms.uViewport.value.set(nw, nh);
    }
  }

  return {
    setScale(s) { sharedUniforms.uScale.value = s; },
    setGeometry(geo) { splatPoints.geometry = geo; },
    render(scene, camera, hideObj) {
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
      renderer.render(resolveScene, resolveCam);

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
      depthMat.dispose();
      accumMat.dispose();
      resolveMat.dispose();
      quadGeo.dispose();
    },
  };
}
