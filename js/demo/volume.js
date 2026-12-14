// Preprocessing and postprocessing of segmento/inference.py, ported to JavaScript.
//
// Volumes are in RAS orientation, C order (see nifti.js). Trilinear resampling of an axis-aligned grid is separable,
// so every resampling here is three 1D passes, each a sparse matrix along one axis ("taps").

export const CUBE = 128;
export const UNLABELED = -1;  // context voxels that belong to no label
export const CT_WINDOW = [-1024, 1024];  // Hounsfield units
export const PERCENTILE_WINDOW = [0, 99.8];  // other modalities
// a volume whose minimum intensity is below this looks like CT in Hounsfield units
export const CT_MINIMUM = -500;

// Sparse 1D resampling matrix, output j = sum over t of w[t] * input[idx[t]] for t in [ptr[j], ptr[j + 1]).
function linearTaps(nOut, coord, nIn, padding) {
  const ptr = new Int32Array(nOut + 1), idx = new Int32Array(2 * nOut), w = new Float64Array(2 * nOut);
  let t = 0;
  for (let j = 0; j < nOut; j++) {
    let c = coord(j);
    if (padding === "border") c = Math.min(Math.max(c, 0), nIn - 1);
    const f = Math.floor(c), frac = c - f;
    for (const [i, wi] of [[f, 1 - frac], [f + 1, frac]]) {
      // grid_sample: a corner outside the volume is the edge value ("border", via the clamp) or 0 ("zeros")
      if (i < 0 || i >= nIn || wi === 0) continue;
      idx[t] = i;
      w[t++] = wi;
    }
    ptr[j + 1] = t;
  }
  return { ptr, idx, w, n: nOut };
}

// Length (mm) of cube voxel j's extent along an axis covered by native voxel i, for partial label maps.
function overlapTaps(nCube, cubeSpacing, nNative, spacing) {
  const ptr = [0], idx = [], w = [];
  for (let j = 0; j < nCube; j++) {
    const lo = j * cubeSpacing, hi = (j + 1) * cubeSpacing;
    const first = Math.max(0, Math.floor(lo / spacing)), last = Math.min(nNative - 1, Math.ceil(hi / spacing) - 1);
    for (let i = first; i <= last; i++) {
      const len = Math.min(hi, (i + 1) * spacing) - Math.max(lo, i * spacing);
      if (len > 0) {
        idx.push(i);
        w.push(len);
      }
    }
    ptr.push(idx.length);
  }
  return { ptr: Int32Array.from(ptr), idx: Int32Array.from(idx), w: Float64Array.from(w), n: nCube };
}

// Applies `taps` along `axis` of a C-order volume of `shape`.
function applyAxis(src, shape, axis, taps) {
  const outer = shape.slice(0, axis).reduce((a, b) => a * b, 1);
  const inner = shape.slice(axis + 1).reduce((a, b) => a * b, 1);
  const nIn = shape[axis], nOut = taps.n;
  const dst = new Float32Array(outer * nOut * inner);
  const { ptr, idx, w } = taps;
  for (let o = 0; o < outer; o++) {
    for (let j = 0; j < nOut; j++) {
      const d = (o * nOut + j) * inner;
      for (let t = ptr[j]; t < ptr[j + 1]; t++) {
        const s = (o * nIn + idx[t]) * inner, wt = w[t];
        for (let k = 0; k < inner; k++) dst[d + k] += wt * src[s + k];
      }
    }
  }
  return dst;
}

function resample(src, shape, taps) {
  let x = src, s = shape.slice();
  for (const axis of [2, 1, 0]) {
    x = applyAxis(x, s, axis, taps[axis]);
    s[axis] = taps[axis].n;
  }
  return x;
}

function minMax(x) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

// k-th smallest value of `a` (reordered in place), Hoare quickselect.
function select(a, k) {
  let lo = 0, hi = a.length - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const t = a[i]; a[i] = a[j]; a[j] = t;
        i++; j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return a[k];
  }
  return a[k];
}

// numpy.percentile (linear interpolation) of `x` at q in [0, 100].
export function percentile(x, q) {
  const a = Float32Array.from(x);
  const pos = (q / 100) * (a.length - 1), k = Math.floor(pos), frac = pos - k;
  const lo = select(a, k);
  if (frac === 0) return lo;
  let next = Infinity;  // after select, a[k + 1 ..] holds the values >= a[k]
  for (let i = k + 1; i < a.length; i++) if (a[i] < next) next = a[i];
  return lo + (next - lo) * frac;
}

export function intensityRange(image) {
  return minMax(image.data);
}

// to_cube: clip intensities (CT: fixed HU window, otherwise percentiles), resample to isotropic voxels with the
// longest side CUBE voxels long, normalize to [0, 1] and zero-pad to CUBE^3.
export function toCube(volume, ct) {
  const { data, shape, spacing } = volume;
  const [lo, hi] = ct ? CT_WINDOW : PERCENTILE_WINDOW.map((q) => percentile(data, q));
  const x = new Float32Array(data.length);
  for (let i = 0; i < x.length; i++) x[i] = Math.min(Math.max(data[i], lo), hi);
  const cubeSpacing = Math.max(...shape.map((n, a) => n * spacing[a])) / CUBE;
  const size = shape.map((n, a) => Math.min(Math.ceil((n * spacing[a]) / cubeSpacing), CUBE));
  // voxel i of the resampled volume covers [i, i + 1) * cubeSpacing from the native volume's first edge; beyond
  // the native volume the intensity is 0, as in the training data
  const taps = size.map((m, a) => linearTaps(m, (j) => ((j + 0.5) * cubeSpacing) / spacing[a] - 0.5, shape[a], "zeros"));
  const r = resample(x, shape, taps);
  const [rmin, rmax] = minMax(r);
  if (!(rmax > rmin)) throw new Error(`${volume.name}: the image is constant after resampling`);
  const offset = size.map((m) => Math.floor((CUBE - m) / 2));
  const image = new Float32Array(CUBE ** 3), valid = new Uint8Array(CUBE ** 3);
  const [n0, n1, n2] = size;
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      const s = (i * n1 + j) * n2, d = ((i + offset[0]) * CUBE + j + offset[1]) * CUBE + offset[2];
      for (let k = 0; k < n2; k++) {
        image[d + k] = (r[s + k] - rmin) / (rmax - rmin);
        valid[d + k] = 1;
      }
    }
  }
  return { image, valid, shape: shape.slice(), spacing: spacing.slice(), cubeSpacing, size, offset };
}

function pasteIntoCube(values, cube, fill) {
  const out = new Int32Array(CUBE ** 3).fill(fill);
  const [n0, n1, n2] = cube.size, o = cube.offset;
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      const s = (i * n1 + j) * n2, d = ((i + o[0]) * CUBE + j + o[1]) * CUBE + o[2];
      out.set(values.subarray(s, s + n2), d);
    }
  }
  return out;
}

// Bounding box [lo0, hi0, lo1, hi1, lo2, hi2] of each value of `label` (C order, `shape`) but `skip`, by value.
function boundingBoxes(label, shape, skip) {
  const [n0, n1, n2] = shape;
  const boxes = new Map();
  let p = 0, prev = NaN, box = null;
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      for (let k = 0; k < n2; k++, p++) {
        const v = label[p];
        if (v !== prev) {  // label maps come in long runs of one value: look the box up only when the value changes
          prev = v;
          box = v === skip ? null : boxes.get(v);
          if (v !== skip && !box) boxes.set(v, (box = [i, i, j, j, k, k]));
        }
        if (!box) continue;
        if (i > box[1]) box[1] = i;
        if (j < box[2]) box[2] = j;
        if (j > box[3]) box[3] = j;
        if (k < box[4]) box[4] = k;
        if (k > box[5]) box[5] = k;
      }
    }
  }
  return new Map(Array.from(boxes).sort((a, b) => a[0] - b[0]));
}

// `taps` for an input restricted to indices [lo, hi]: only the outputs that read the range (from output `first` on)
// and only their taps in it, the indices shifted by -lo. Returns null if no output reads the range.
function cropTaps({ ptr, idx, w, n }, lo, hi) {
  const reads = (j) => {
    for (let t = ptr[j]; t < ptr[j + 1]; t++) if (idx[t] >= lo && idx[t] <= hi) return true;
    return false;
  };
  let first = 0, last = n - 1;
  while (first < n && !reads(first)) first++;
  if (first === n) return null;
  while (!reads(last)) last--;
  const optr = [0], oidx = [], ow = [];
  for (let j = first; j <= last; j++) {
    for (let t = ptr[j]; t < ptr[j + 1]; t++) {
      if (idx[t] < lo || idx[t] > hi) continue;
      oidx.push(idx[t] - lo);
      ow.push(w[t]);
    }
    optr.push(oidx.length);
  }
  return { first, taps: { ptr: Int32Array.from(optr), idx: Int32Array.from(oidx), w: Float64Array.from(ow), n: last - first + 1 } };
}

// For each value v of `label` but `skip`, in ascending order: resamples v's mask with `taps` (cube.shape -> cube.size)
// and sets arg = v where the result exceeds `best`. A mask is zero outside v's bounding box, and so is its resampling
// outside the outputs that read the box; it is resampled only there. The skipped terms are additions of 0 and the
// skipped outputs are 0, which never exceeds `best` (>= 0), so the result is that of resampling whole masks.
function argmaxOfMasks(label, cube, taps, skip, best, arg) {
  const [, s1, s2] = cube.size, [, n1, n2] = cube.shape;
  for (const [v, box] of boundingBoxes(label, cube.shape, skip)) {
    const crops = [0, 1, 2].map((a) => cropTaps(taps[a], box[2 * a], box[2 * a + 1]));
    if (crops.includes(null)) continue;
    const shape = [0, 1, 2].map((a) => box[2 * a + 1] - box[2 * a] + 1);
    const mask = new Float32Array(shape[0] * shape[1] * shape[2]);
    let q = 0;
    for (let i = box[0]; i <= box[1]; i++) {
      for (let j = box[2]; j <= box[3]; j++) {
        const row = (i * n1 + j) * n2;
        for (let k = box[4]; k <= box[5]; k++) mask[q++] = label[row + k] === v ? 1 : 0;
      }
    }
    const r = resample(mask, shape, crops.map((c) => c.taps));
    const [m0, m1, m2] = crops.map((c) => c.taps.n), [f0, f1, f2] = crops.map((c) => c.first);
    q = 0;
    for (let a = 0; a < m0; a++) {
      for (let b = 0; b < m1; b++) {
        const row = ((a + f0) * s1 + b + f1) * s2 + f2;
        for (let c = 0; c < m2; c++, q++) if (r[q] > best[row + c]) { best[row + c] = r[q]; arg[row + c] = v; }
      }
    }
  }
}

function cubeTaps(cube, padding) {
  return cube.size.map((m, a) => linearTaps(m, (j) => ((j + 0.5) * cube.cubeSpacing) / cube.spacing[a] - 0.5,
                                            cube.shape[a], padding));
}

// label_to_cube: each label's mask (background included) is resampled like the image and the argmax taken (the
// smallest value on ties). Padding: background (0).
export function labelToCube(label, cube) {
  const n = cube.size[0] * cube.size[1] * cube.size[2];
  // starting from (0, smallest value) is the argmax with ties to the smallest value: the resampled masks are >= 0
  let smallest = Infinity;
  for (let i = 0; i < label.length; i++) if (label[i] < smallest) smallest = label[i];
  const best = new Float32Array(n), arg = new Int32Array(n).fill(smallest);
  argmaxOfMasks(label, cube, cubeTaps(cube, "border"), null, best, arg);
  return pasteIntoCube(arg, cube, 0);
}

// partial_label_to_cube: for a label map with unlabeled voxels (UNLABELED), e.g. scribbles. Each cube voxel takes
// the label that covers the most of its volume among the labelled native voxels overlapping it, and stays
// unlabeled if none overlaps it, so that thin strokes survive downsampling. Padding: background (0).
export function partialLabelToCube(label, cube) {
  const taps = cube.size.map((m, a) => overlapTaps(m, cube.cubeSpacing, cube.shape[a], cube.spacing[a]));
  const n = cube.size[0] * cube.size[1] * cube.size[2];
  const best = new Float32Array(n), out = new Int32Array(n).fill(UNLABELED);
  argmaxOfMasks(label, cube, taps, UNLABELED, best, out);
  return pasteIntoCube(out, cube, 0);
}

// to_native + argmax: (C, CUBE^3) logits -> label indices on the native grid (trilinear, edge values outside).
// Channels are resampled one at a time, keeping the running maximum, so that the memory is that of a few native
// volumes whatever the number of labels.
export function argmaxToNative(logits, C, cube) {
  const [N0, N1, N2] = cube.shape;
  const taps = cube.shape.map((n, a) => linearTaps(n, (j) => ((j + 0.5) * cube.spacing[a]) / cube.cubeSpacing - 0.5
                                                      + cube.offset[a], CUBE, "border"));
  const best = new Float32Array(N0 * N1 * N2).fill(-Infinity);
  const arg = new Uint16Array(N0 * N1 * N2);
  const plane = N1 * N2;
  for (let c = 0; c < C; c++) {
    let x = logits.subarray(c * CUBE ** 3, (c + 1) * CUBE ** 3);
    x = applyAxis(x, [CUBE, CUBE, CUBE], 2, taps[2]);
    x = applyAxis(x, [CUBE, CUBE, N2], 1, taps[1]);  // (CUBE, N1, N2)
    // along axis 0, each native slice reads one or two cube slices (border taps with weight 0 are dropped)
    const { ptr, idx, w } = taps[0];
    for (let i = 0; i < N0; i++) {
      const t = ptr[i], d = i * plane, a = idx[t] * plane, wa = w[t];
      if (ptr[i + 1] - t === 2) {
        const b = idx[t + 1] * plane, wb = w[t + 1];
        for (let k = 0; k < plane; k++) {
          const v = wa * x[a + k] + wb * x[b + k];
          if (v > best[d + k]) { best[d + k] = v; arg[d + k] = c; }
        }
      } else if (ptr[i + 1] - t === 1) {
        for (let k = 0; k < plane; k++) {
          const v = wa * x[a + k];
          if (v > best[d + k]) { best[d + k] = v; arg[d + k] = c; }
        }
      } else {
        throw new Error(`native slice ${i} reads ${ptr[i + 1] - t} cube slices`);
      }
    }
  }
  return arg;
}

// 26-connected components of the nonzero voxels of `label` (C order, `shape`), each component holding one label
// value. Returns { comp (Int32Array, 0 = background, else component id), value[id], size[id] }; ids follow the
// raster order of each component's first voxel, as scipy.ndimage.label.
function components(label, shape) {
  const [n0, n1, n2] = shape, n = label.length;
  const parent = new Int32Array(n).fill(-1);
  const find = (i) => {
    let r = i;
    while (parent[r] !== r) r = parent[r];
    while (parent[i] !== r) { const p = parent[i]; parent[i] = r; i = p; }
    return r;
  };
  // the 13 neighbors that come before a voxel in raster order
  const offsets = [];
  for (let di = -1; di <= 0; di++) {
    for (let dj = -1; dj <= 1; dj++) {
      for (let dk = -1; dk <= 1; dk++) {
        if (di === 0 && (dj > 0 || (dj === 0 && dk >= 0))) continue;
        offsets.push([di, dj, dk]);
      }
    }
  }
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      for (let k = 0; k < n2; k++) {
        const p = (i * n1 + j) * n2 + k, v = label[p];
        if (v === 0) continue;
        parent[p] = p;
        for (const [di, dj, dk] of offsets) {
          const a = i + di, b = j + dj, c = k + dk;
          if (a < 0 || b < 0 || b >= n1 || c < 0 || c >= n2) continue;
          const q = (a * n1 + b) * n2 + c;
          if (label[q] !== v) continue;
          const rp = find(p), rq = find(q);
          if (rp !== rq) parent[Math.max(rp, rq)] = Math.min(rp, rq);
        }
      }
    }
  }
  const comp = new Int32Array(n), idOfRoot = new Map(), value = [0], size = [0];
  for (let p = 0; p < n; p++) {
    if (parent[p] < 0) continue;
    const r = find(p);
    let id = idOfRoot.get(r);
    if (id === undefined) {
      id = value.length;
      idOfRoot.set(r, id);
      value.push(label[p]);
      size.push(0);
    }
    comp[p] = id;
    size[id]++;
  }
  return { comp, value, size };
}

// count_components: Map label value -> number of its 26-connected components of at least `minVoxels` voxels.
export function countComponents(label, shape, minVoxels = 2) {
  const { value, size } = components(label, shape);
  const counts = new Map();
  for (let id = 1; id < value.length; id++) {
    if (!counts.has(value[id])) counts.set(value[id], 0);
    if (size[id] >= minVoxels) counts.set(value[id], counts.get(value[id]) + 1);
  }
  return counts;
}

// filter_components: keep only the k largest 26-connected components of each label of `pred`, k = keep.get(label)
// (0 if absent); the rest becomes background. Modifies `pred` in place.
export function filterComponents(pred, shape, keep) {
  const { comp, value, size } = components(pred, shape);
  const byLabel = new Map();
  for (let id = 1; id < value.length; id++) {
    if (!byLabel.has(value[id])) byLabel.set(value[id], []);
    byLabel.get(value[id]).push(id);
  }
  const kept = new Uint8Array(value.length);
  for (const [v, ids] of byLabel) {
    ids.sort((a, b) => size[b] - size[a] || a - b);  // stable: equal sizes keep raster order
    for (const id of ids.slice(0, keep.get(v) || 0)) kept[id] = 1;
  }
  for (let p = 0; p < pred.length; p++) if (comp[p] && !kept[comp[p]]) pred[p] = 0;
}

// Dice (0-100) of each label value, between two label maps on the same grid.
export function diceScores(pred, gt, labels) {
  const inter = new Map(), sp = new Map(), sg = new Map();
  for (const c of labels) { inter.set(c, 0); sp.set(c, 0); sg.set(c, 0); }
  for (let i = 0; i < pred.length; i++) {
    const p = pred[i], g = gt[i];
    if (sp.has(p)) sp.set(p, sp.get(p) + 1);
    if (sg.has(g)) sg.set(g, sg.get(g) + 1);
    if (p === g && inter.has(p)) inter.set(p, inter.get(p) + 1);
  }
  return new Map(labels.map((c) => [c, (200 * inter.get(c)) / Math.max(sp.get(c) + sg.get(c), 1)]));
}
