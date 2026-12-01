// Compact binary codecs for streaming phone-computed depth over WebRTC:
//   - live early points during the sweep (px u32 + z u16 at 0.1 mm + rgb u8x3)
//   - final depth volume (diopter u16 + conf u8, or 2-plane refined+raw when distinct, deflated)
//   - single all-in-focus colour JPEG (~350 KB vs ~24 MB for 60 sweep JPEGs)

const Z_SCALE = 10000;   // 0.1 mm resolution up to 6.55 m
const D_SCALE = 4000;    // 0.00025 diopter resolution up to 16.38 D
const C_SCALE = 50;      // 0.02 confidence resolution up to 5.10 (slider max is 4.0)

async function pipeStream(bytes, Ctor, fmt) {
  const s = new Blob([bytes]).stream().pipeThrough(new Ctor(fmt));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

/** Pack a batch of early decided points into a binary Blob, subsampling if > maxPts. */
export function packPoints({ w, h, px, z, rgb }, maxPts = 4000) {
  const srcN = px.length;
  const stride = srcN > maxPts ? Math.ceil(srcN / maxPts) : 1;
  const count = Math.ceil(srcN / stride);
  const zOff = 12 + count * 4;
  const rgbOff = zOff + ((count * 2 + 3) & ~3);
  const buf = new ArrayBuffer(rgbOff + count * 3);
  const hdr = new Uint32Array(buf, 0, 3);
  hdr[0] = count; hdr[1] = w; hdr[2] = h;
  const outPx = new Uint32Array(buf, 12, count);
  const outZ = new Uint16Array(buf, zOff, count);
  const outRgb = new Uint8Array(buf, rgbOff, count * 3);
  for (let i = 0, j = 0; j < count; i += stride, j++) {
    outPx[j] = px[i];
    const zi = Math.round(z[i] * Z_SCALE);
    outZ[j] = zi < 0 ? 0 : zi > 65535 ? 65535 : zi;
    outRgb[j * 3] = rgb[i * 3];
    outRgb[j * 3 + 1] = rgb[i * 3 + 1];
    outRgb[j * 3 + 2] = rgb[i * 3 + 2];
  }
  return { count, blob: new Blob([buf], { type: "application/octet-stream" }) };
}

/** Unpack a binary live-points ArrayBuffer back to { w, h, px, z, rgb }. */
export function unpackPoints(buf) {
  const hdr = new Uint32Array(buf, 0, 3);
  const count = hdr[0], w = hdr[1], h = hdr[2];
  const zOff = 12 + count * 4;
  const rgbOff = zOff + ((count * 2 + 3) & ~3);
  const px = new Uint32Array(buf, 12, count);
  const z16 = new Uint16Array(buf, zOff, count);
  const z = new Float32Array(count);
  for (let i = 0; i < count; i++) z[i] = z16[i] / Z_SCALE;
  const rgb = new Uint8Array(buf, rgbOff, count * 3);
  return { w, h, px, z, rgb };
}

/** Pack final diopter map(s) and confidence, byte-split + deflated when supported.
 *  Uses a 1-plane layout (16 + 3*n) when diopter === diopterSmooth (~50% smaller transfer),
 *  or the 2-plane layout (16 + 5*n) when distinct raw & refined maps are provided. */
export async function packResult({ w, h, diopter, diopterSmooth, conf }) {
  const n = w * h;
  const sm = diopterSmooth ?? diopter;
  const twoPlane = !!(diopter && diopterSmooth && diopter !== diopterSmooth);
  const buf = new ArrayBuffer(16 + n * (twoPlane ? 5 : 3));
  const dv = new DataView(buf);
  dv.setUint32(0, w, true);
  dv.setUint32(4, h, true);
  dv.setFloat32(8, D_SCALE, true);
  dv.setFloat32(12, C_SCALE, true);
  // Byte-plane split (hi bytes then lo bytes) + zeroing depths below slider floor (conf < 0.9)
  // lets deflate compress smooth depth maps ~2.5x smaller and faster.
  const smHi = new Uint8Array(buf, 16, n), smLo = new Uint8Array(buf, 16 + n, n);
  const rwHi = twoPlane ? new Uint8Array(buf, 16 + n * 2, n) : null;
  const rwLo = twoPlane ? new Uint8Array(buf, 16 + n * 3, n) : null;
  const cf = new Uint8Array(buf, 16 + n * (twoPlane ? 4 : 2), n);
  for (let i = 0; i < n; i++) {
    const c = Math.round(conf[i] * C_SCALE);
    cf[i] = c < 0 ? 0 : c > 255 ? 255 : c;
    if (conf[i] < 0.9) continue;
    const a = Math.round(sm[i] * D_SCALE);
    const ac = a < 0 ? 0 : a > 65535 ? 65535 : a;
    smHi[i] = ac >> 8; smLo[i] = ac & 255;
    if (twoPlane) {
      const b = Math.round(diopter[i] * D_SCALE);
      const bc = b < 0 ? 0 : b > 65535 ? 65535 : b;
      rwHi[i] = bc >> 8; rwLo[i] = bc & 255;
    }
  }
  if (typeof CompressionStream === "function") {
    const zipped = await pipeStream(new Uint8Array(buf), CompressionStream, "deflate");
    return { compressed: true, blob: new Blob([zipped], { type: "application/octet-stream" }) };
  }
  return { compressed: false, blob: new Blob([buf], { type: "application/octet-stream" }) };
}

/** Unpack final depth result (1-plane or legacy/Oracle 2-plane) back to { w, h, diopter, diopterSmooth, conf }. */
export async function unpackResult(buf, compressed) {
  const bytes = compressed ? await pipeStream(new Uint8Array(buf), DecompressionStream, "deflate") : new Uint8Array(buf);
  const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const dv = new DataView(ab);
  const w = dv.getUint32(0, true), h = dv.getUint32(4, true);
  const dScale = dv.getFloat32(8, true), cScale = dv.getFloat32(12, true);
  const n = w * h;
  const twoPlane = ab.byteLength >= 16 + n * 5;
  const smHi = new Uint8Array(ab, 16, n), smLo = new Uint8Array(ab, 16 + n, n);
  const cf8 = new Uint8Array(ab, 16 + n * (twoPlane ? 4 : 2), n);
  const diopterSmooth = new Float32Array(n), conf = new Float32Array(n);
  const invD = 1 / dScale, invC = 1 / cScale;
  if (!twoPlane) {
    for (let i = 0; i < n; i++) {
      diopterSmooth[i] = ((smHi[i] << 8) | smLo[i]) * invD;
      conf[i] = cf8[i] * invC;
    }
    return { w, h, diopter: diopterSmooth, diopterSmooth, conf };
  }
  const rwHi = new Uint8Array(ab, 16 + n * 2, n), rwLo = new Uint8Array(ab, 16 + n * 3, n);
  const diopter = new Float32Array(n);
  let same = true;
  for (let i = 0; i < n; i++) {
    const a = (smHi[i] << 8) | smLo[i], b = (rwHi[i] << 8) | rwLo[i];
    if (a !== b) same = false;
    diopterSmooth[i] = a * invD;
    diopter[i] = b * invD;
    conf[i] = cf8[i] * invC;
  }
  return { w, h, diopter: same ? diopterSmooth : diopter, diopterSmooth, conf };
}

/** Encode packed RGB Uint8Array (w * h * 3) as one JPEG Blob. */
export async function packAifJpeg(colours, w, h, quality = 0.92) {
  const cv = new OffscreenCanvas(w, h);
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let p = 0, i = 0, j = 0; p < w * h; p++, i += 3, j += 4) {
    d[j] = colours[i]; d[j + 1] = colours[i + 1]; d[j + 2] = colours[i + 2]; d[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return cv.convertToBlob({ type: "image/jpeg", quality });
}

/** Decode an all-in-focus JPEG Blob back to packed RGB Uint8Array (w * h * 3). */
export async function unpackAifJpeg(blob) {
  const bmp = await createImageBitmap(blob);
  const w = bmp.width, h = bmp.height;
  const cv = new OffscreenCanvas(w, h);
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const d = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let p = 0, i = 0, j = 0; p < w * h; p++, i += 3, j += 4) {
    rgb[i] = d[j]; rgb[i + 1] = d[j + 1]; rgb[i + 2] = d[j + 2];
  }
  return { w, h, rgb };
}
