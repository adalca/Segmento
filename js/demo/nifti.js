// Reading and writing NIfTI-1 and NIfTI-2 volumes (.nii, .nii.gz), reoriented to RAS.
//
// A volume read here holds its voxels in RAS orientation (the closest axis permutation and flips of the voxel grid,
// as voxel's `reorient("RAS")` / nibabel's `as_closest_canonical`), in C order: index (i * n1 + j) * n2 + k for voxel
// (i, j, k), axis 0 running towards Right, axis 1 towards Anterior, axis 2 towards Superior. `header` keeps what is
// needed to write a label map back on the file's own voxel grid.

const TYPED = {
  2: Uint8Array, 4: Int16Array, 8: Int32Array, 16: Float32Array, 64: Float64Array,
  256: Int8Array, 512: Uint16Array, 768: Uint32Array,
};

async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function gzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function parseHeader(view, name) {
  for (const little of [true, false]) {
    const size = view.getInt32(0, little);
    if (size === 348) return parseNifti1(view, little);
    if (size === 540) return parseNifti2(view, little);
  }
  throw new Error(`${name}: not a NIfTI file (header size ${view.getInt32(0, true)})`);
}

function parseNifti1(v, little) {
  const i16 = (o) => v.getInt16(o, little), f32 = (o) => v.getFloat32(o, little);
  return {
    little,
    dim: Array.from({ length: 8 }, (_, a) => i16(40 + 2 * a)),
    datatype: i16(70),
    pixdim: Array.from({ length: 8 }, (_, a) => f32(76 + 4 * a)),
    voxOffset: f32(108),
    sclSlope: f32(112), sclInter: f32(116),
    xyztUnits: v.getUint8(123),
    qformCode: i16(252), sformCode: i16(254),
    quatern: [f32(256), f32(260), f32(264)], qoffset: [f32(268), f32(272), f32(276)],
    srow: [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => f32(280 + 16 * r + 4 * c))),
  };
}

function parseNifti2(v, little) {
  const i64 = (o) => Number(v.getBigInt64(o, little)), f64 = (o) => v.getFloat64(o, little);
  return {
    little,
    dim: Array.from({ length: 8 }, (_, a) => i64(16 + 8 * a)),
    datatype: v.getInt16(12, little),
    pixdim: Array.from({ length: 8 }, (_, a) => f64(104 + 8 * a)),
    voxOffset: i64(168),
    sclSlope: f64(176), sclInter: f64(184),
    xyztUnits: v.getInt32(500, little),
    qformCode: v.getInt32(344, little), sformCode: v.getInt32(348, little),
    quatern: [f64(352), f64(360), f64(368)], qoffset: [f64(376), f64(384), f64(392)],
    srow: [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => f64(400 + 32 * r + 8 * c))),
  };
}

// 3x4 voxel-to-world (RAS mm) matrix: the sform if set, else the qform, else the pixdim scaling, as nibabel's
// get_best_affine.
function affineOf(h) {
  if (h.sformCode > 0) return h.srow.map((row) => row.slice());
  const [dx, dy, dz] = [h.pixdim[1], h.pixdim[2], h.pixdim[3]];
  if (h.qformCode > 0) {
    const [b, c, d] = h.quatern;
    const a = Math.sqrt(Math.max(0, 1 - (b * b + c * c + d * d)));
    const qfac = h.pixdim[0] < 0 ? -1 : 1;
    const R = [
      [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
      [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
      [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b],
    ];
    const s = [dx, dy, dz * qfac];
    return R.map((row, r) => [row[0] * s[0], row[1] * s[1], row[2] * s[2], h.qoffset[r]]);
  }
  return [[dx, 0, 0, 0], [0, dy, 0, 0], [0, 0, dz, 0]];
}

// For each RAS axis r: the voxel axis that runs along it and whether it runs backwards. Greedy on the largest
// direction cosine, as nibabel's io_orientation.
function rasOrientation(affine) {
  const cos = [0, 1, 2].map((r) => [0, 1, 2].map((c) => {
    const norm = Math.hypot(affine[0][c], affine[1][c], affine[2][c]);
    return affine[r][c] / norm;
  }));
  const out = [null, null, null], usedCol = [false, false, false];
  for (let step = 0; step < 3; step++) {
    let best = null;
    for (let r = 0; r < 3; r++) {
      if (out[r]) continue;
      for (let c = 0; c < 3; c++) {
        if (usedCol[c]) continue;
        if (!best || Math.abs(cos[r][c]) > Math.abs(cos[best.r][best.c])) best = { r, c };
      }
    }
    out[best.r] = { axis: best.c, flip: cos[best.r][best.c] < 0 };
    usedCol[best.c] = true;
  }
  return out;
}

// Voxel offsets of the file's (Fortran-order) array for a walk over the RAS grid in C order.
function rasWalk(dims, orient) {
  const strides = [1, dims[0], dims[0] * dims[1]];
  const shape = orient.map((o) => dims[o.axis]);
  const step = orient.map((o) => (o.flip ? -strides[o.axis] : strides[o.axis]));
  const start = orient.reduce((s, o) => s + (o.flip ? (dims[o.axis] - 1) * strides[o.axis] : 0), 0);
  return { shape, step, start };
}

function toRAS(src, dims, orient, Out) {
  const { shape: [n0, n1, n2], step: [s0, s1, s2], start } = rasWalk(dims, orient);
  const out = new Out(n0 * n1 * n2);
  let o = 0;
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      let p = start + i * s0 + j * s1;
      for (let k = 0; k < n2; k++, p += s2) out[o++] = src[p];
    }
  }
  return out;
}

function fromRAS(ras, dims, orient, Out) {
  const { shape: [n0, n1, n2], step: [s0, s1, s2], start } = rasWalk(dims, orient);
  const out = new Out(n0 * n1 * n2);
  let o = 0;
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      let p = start + i * s0 + j * s1;
      for (let k = 0; k < n2; k++, p += s2) out[p] = ras[o++];
    }
  }
  return out;
}

function voxelData(bytes, h, name) {
  const Typed = TYPED[h.datatype];
  if (!Typed) throw new Error(`${name}: unsupported NIfTI datatype ${h.datatype}`);
  const n = h.dim[1] * h.dim[2] * h.dim[3];
  const size = Typed.BYTES_PER_ELEMENT;
  const offset = Math.round(h.voxOffset) || 352;
  if (bytes.byteLength < offset + n * size) {
    throw new Error(`${name}: file holds ${bytes.byteLength} bytes, the header needs ${offset + n * size}`);
  }
  const raw = bytes.slice(offset, offset + n * size);  // aligned copy
  if (!h.little && size > 1) {
    for (let i = 0; i < raw.length; i += size) raw.subarray(i, i + size).reverse();
  }
  return new Typed(raw.buffer, raw.byteOffset, n);
}

// Reads a NIfTI file (ArrayBuffer or Uint8Array, gzipped or not).
// Returns { name, data (RAS, C order), shape, spacing (mm), affine (3x4, file voxel grid), dims, header,
//           orient, isFloat }. Intensity scaling (scl_slope, scl_inter) is applied to `data`.
export async function readNifti(buffer, name) {
  let bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) bytes = await gunzip(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const h = parseHeader(view, name);
  const ndim = h.dim[0];
  if (ndim < 3 || h.dim.slice(4, ndim + 1).some((n) => n !== 1)) {
    throw new Error(`${name}: expected a 3D volume, got dimensions ${h.dim.slice(1, ndim + 1).join(" x ")}`);
  }
  const dims = h.dim.slice(1, 4);
  const affine = affineOf(h);
  const orient = rasOrientation(affine);
  let src = voxelData(bytes, h, name);
  const scaled = h.sclSlope !== 0 && Number.isFinite(h.sclSlope) && (h.sclSlope !== 1 || h.sclInter !== 0);
  const isFloat = scaled || src instanceof Float32Array || src instanceof Float64Array;
  if (scaled) src = Float32Array.from(src, (x) => x * h.sclSlope + h.sclInter);
  const Out = isFloat ? Float32Array : (src instanceof Uint32Array ? Float64Array : src.constructor);
  const data = toRAS(src, dims, orient, Out);
  const spacing = orient.map((o) => Math.hypot(affine[0][o.axis], affine[1][o.axis], affine[2][o.axis]));
  return { name, data, shape: orient.map((o) => dims[o.axis]), spacing, affine, dims, header: h, orient, isFloat };
}

// True if two volumes read by readNifti share one voxel grid (shape and voxel-to-world matrix, within `tol` mm).
export function sameGrid(a, b, tol = 1e-4) {
  if (a.dims.some((n, i) => n !== b.dims[i])) return false;
  return a.affine.every((row, r) => row.every((x, c) => Math.abs(x - b.affine[r][c]) <= tol));
}

// A label map (RAS, C order, on the grid of `like`) as a gzipped NIfTI-1 file on `like`'s own voxel grid.
export async function writeLabelNifti(ras, like) {
  const max = ras.reduce((m, x) => (x > m ? x : m), 0);
  const [datatype, Typed] = max < 256 ? [2, Uint8Array] : max < 32768 ? [4, Int16Array] : [8, Int32Array];
  const data = fromRAS(ras, like.dims, like.orient, Typed);
  const h = like.header;
  const buf = new ArrayBuffer(352 + data.byteLength);
  const v = new DataView(buf);
  v.setInt32(0, 348, true);
  [3, ...like.dims, 1, 1, 1, 1].forEach((n, a) => v.setInt16(40 + 2 * a, n, true));
  v.setInt16(70, datatype, true);
  v.setInt16(72, 8 * Typed.BYTES_PER_ELEMENT, true);
  h.pixdim.forEach((x, a) => v.setFloat32(76 + 4 * a, a === 0 ? (x < 0 ? -1 : 1) : x, true));
  v.setFloat32(108, 352, true);
  v.setFloat32(112, 1, true);
  v.setUint8(123, h.xyztUnits & 0xff);
  v.setInt16(252, h.qformCode, true);
  v.setInt16(254, h.sformCode, true);
  h.quatern.forEach((x, a) => v.setFloat32(256 + 4 * a, x, true));
  h.qoffset.forEach((x, a) => v.setFloat32(268 + 4 * a, x, true));
  h.srow.forEach((row, r) => row.forEach((x, c) => v.setFloat32(280 + 16 * r + 4 * c, x, true)));
  new Uint8Array(buf, 344, 4).set([0x6e, 0x2b, 0x31, 0]);  // "n+1\0"
  new Uint8Array(buf, 352).set(new Uint8Array(data.buffer));
  return gzip(new Uint8Array(buf));
}
