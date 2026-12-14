// Runs Segmento (SegmentoPredictor.predict of the Segmento repo) in a module worker with onnxruntime-web on WebGPU.
//
// Message in:  { type: "run", modelBase, contexts: [{ image, label }], target: { image }, settings }
//              (volumes as read by nifti.js); settings = { ct: "auto" | true | false, numPoints, ccFilter, seed }
// Messages out: { type: "progress", text, fraction } ..., then { type: "done", ... } or { type: "error", message }

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { writeLabelNifti } from "./nifti.js";
import {
  CT_MINIMUM, CT_WINDOW, CUBE, PERCENTILE_WINDOW, UNLABELED, argmaxToNative, countComponents, filterComponents, intensityRange, labelToCube, partialLabelToCube, toCube,
} from "./volume.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;

const MODEL_FILES = ["segmento_encoder.onnx", "segmento_head.onnx"];
// browser cache of the model files: change the name whenever the ONNX files on Hugging Face change, or browsers
// keep using the old ones
const CACHE = "segmento-onnx-v1";
const FEATURES = 32;
// labels x queries per head run: bounds the head's activations (the FFN's is 2^17 x 512 floats, 256 MB)
const HEAD_BUDGET = 2 ** 17;

let sessions = null;
// Per-volume results kept between runs, keyed by the ids the page gives the volumes it loads: for an image (and
// intensity setting) its cube and encoder features (128^3 x 32 floats, 256 MB), for a context label map its cube
// label map. Each run drops the entries it does not use, so the cache holds the current inputs only.
const cache = new Map();

const progress = (text, fraction = null) => postMessage({ type: "progress", text, fraction });

// Downloads a model file once, then reads it from the browser's Cache Storage.
async function fetchModel(url, onBytes) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const response = await fetch(url);
  if (!response.ok) throw new Error(`downloading ${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("Content-Length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onBytes(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
  await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
  return bytes;
}

async function loadSessions(modelBase) {
  if (sessions) return sessions;
  const out = [];
  for (const file of MODEL_FILES) {
    const bytes = await fetchModel(`${modelBase}/${file}`, (received, total) => {
      const mb = (x) => (x / 2 ** 20).toFixed(0);
      progress(`Downloading ${file}: ${mb(received)}${total ? ` / ${mb(total)}` : ""} MB`, total ? received / total : null);
    });
    progress(`Loading ${file} on the GPU`);
    out.push(await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] }));
  }
  sessions = { encoder: out[0], head: out[1] };
  return sessions;
}

async function features(image) {
  const out = await sessions.encoder.run({ image: new ort.Tensor("float32", image, [1, 1, CUBE, CUBE, CUBE]) });
  return out.features.getData(true);
}

// Seeded uniform integers in [0, n): mulberry32. The draws differ from PyTorch's for the same seed.
function randomInts(seed) {
  let s = seed >>> 0;
  return (n) => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return Math.floor((((t ^ (t >>> 14)) >>> 0) / 4294967296) * n);
  };
}

// Integer label values of a label map, UNLABELED for unlabeled voxels (-1, or NaN in a float label map).
function labelValues(label, name) {
  const y = new Int32Array(label.data.length);
  for (let i = 0; i < y.length; i++) {
    const v = label.data[i];
    if (Number.isNaN(v)) { y[i] = UNLABELED; continue; }
    if (v !== Math.round(v)) throw new Error(`${name}: label values must be whole numbers, found ${v}`);
    if (v < UNLABELED) throw new Error(`${name}: label values must be >= 0, or -1 for unlabeled voxels; found ${v}`);
    y[i] = v;
  }
  return y;
}

function checkFinite(image, name) {
  for (let i = 0; i < image.data.length; i++) {
    if (!Number.isFinite(image.data[i])) throw new Error(`${name}: the image has non-finite values (NaN or Inf)`);
  }
}

// The cache entry of `key`, created by make() if absent; marks it as used by this run.
function cached(key, used, make) {
  used.add(key);
  if (!cache.has(key)) cache.set(key, make());
  return cache.get(key);
}

async function run({ modelBase, contexts, target, settings }) {
  const t0 = performance.now();
  const used = new Set();
  const timings = {};
  const lap = (name, since) => { timings[name] = (timings[name] || 0) + (performance.now() - since) / 1000; };
  const warnings = [];

  let t = performance.now();
  await loadSessions(modelBase);
  lap("model", t);

  // intensity clipping, as SegmentoPredictor(ct=...): "auto" sets it from the first volume (the first context)
  let ct = settings.ct;
  const cubeOf = (image, name) => {
    checkFinite(image, name);
    const [lo, hi] = intensityRange(image);
    const looksCt = lo < CT_MINIMUM;
    if (ct === "auto") ct = looksCt;
    else if (looksCt !== ct) {
      warnings.push(`${name}: intensities range from ${lo} to ${hi}, which ${looksCt ? "looks" : "does not look"} like `
        + `CT in Hounsfield units, but every volume is treated as ${ct ? `CT (HU window ${CT_WINDOW.join(" to ")})`
          : `not CT (${PERCENTILE_WINDOW.join("-")}th percentile window)`}.`);
    }
    if (image.id === undefined) throw new Error(`${name}: the page gave the volume no id`);
    return cached(`image ${image.id} ct ${ct}`, used, () => ({ cube: toCube(image, ct), features: null }));
  };
  const encoded = async (entry) => {
    if (!entry.features) entry.features = await features(entry.cube.image);
    return entry.features;
  };

  t = performance.now();
  const ctx = contexts.map(({ image, label }, n) => {
    const name = `Context ${n + 1}`;
    progress(`Preprocessing ${name}`);
    const entry = cubeOf(image, `${name} image`);
    const { cube } = entry;
    if (label.id === undefined) throw new Error(`${name} label map: the page gave the volume no id`);
    const labelEntry = cached(`label ${label.id} on image ${image.id}`, used, () => {
      const y = labelValues(label, `${name} label map`);
      const partial = y.includes(UNLABELED);
      return { label: partial ? partialLabelToCube(y, cube) : labelToCube(y, cube), partial };
    });
    return { entry, cube, ...labelEntry };
  });
  progress("Preprocessing the target");
  const targetEntry = cubeOf(target.image, "Target image");
  const targetCube = targetEntry.cube;
  for (const key of cache.keys()) if (!used.has(key)) cache.delete(key);
  lap("preprocessing", t);

  // label values in the context set, renumbered 0, 1, ..., C - 1; padding (exclude_padding) and unlabeled voxels
  // become UNLABELED
  const present = new Set();
  for (const { cube, label } of ctx) {
    for (let i = 0; i < label.length; i++) if (cube.valid[i] && label[i] !== UNLABELED) present.add(label[i]);
  }
  const values = [0, ...Array.from(present).filter((v) => v !== 0).sort((a, b) => a - b)];
  const C = values.length;
  if (C < 2) throw new Error("the context label maps have no labels other than background (0)");
  const index = new Map(values.map((v, i) => [v, i]));

  // the bank: numPoints context voxels per label, spread evenly over the contexts that contain the label and drawn
  // uniformly with replacement (Segmento.forward)
  const M = settings.numPoints;
  const voxels = ctx.map(({ cube, label }) => {
    const lists = Array.from({ length: C }, () => []);
    for (let i = 0; i < label.length; i++) {
      if (cube.valid[i] && label[i] !== UNLABELED) lists[index.get(label[i])].push(i);
    }
    return lists;
  });
  const rand = randomInts(settings.seed);
  const picks = ctx.map(() => Array.from({ length: C }, () => []));  // picks[context][label] = voxel indices
  for (let c = 0; c < C; c++) {
    const holders = ctx.map((_, n) => n).filter((n) => voxels[n][c].length > 0);
    if (!holders.length) throw new Error(`label ${values[c]} is in none of the context label maps`);
    holders.forEach((n, j) => {
      const k = Math.floor(M / holders.length) + (j < M % holders.length ? 1 : 0);
      const list = voxels[n][c];
      for (let p = 0; p < k; p++) picks[n][c].push(list[rand(list.length)]);
    });
  }
  const bank = new Float32Array(C * M * FEATURES);
  const filled = new Int32Array(C);
  for (let n = 0; n < ctx.length; n++) {
    progress(`Context ${n + 1} of ${ctx.length}: features`, n / (ctx.length + 1));
    t = performance.now();
    const f = await encoded(ctx[n].entry);
    lap("features", t);
    for (let c = 0; c < C; c++) {
      for (const i of picks[n][c]) {
        bank.set(f.subarray(i * FEATURES, (i + 1) * FEATURES), (c * M + filled[c]++) * FEATURES);
      }
    }
  }

  progress("Target: features", ctx.length / (ctx.length + 1));
  t = performance.now();
  const q = await encoded(targetEntry);
  lap("features", t);

  // the head on the target's real (not padding) voxels; padded voxels are background
  t = performance.now();
  const query = [];
  for (let i = 0; i < CUBE ** 3; i++) if (targetCube.valid[i]) query.push(i);
  const logits = new Float32Array(C * CUBE ** 3);
  logits.fill(-1e4, CUBE ** 3);
  const bankTensor = new ort.Tensor("float32", bank, [C, M, FEATURES]);
  const chunk = Math.max(1, Math.floor(HEAD_BUDGET / C));
  for (let start = 0; start < query.length; start += chunk) {
    progress("Segmentation head", start / query.length);
    const ids = query.slice(start, start + chunk);
    const x = new Float32Array(ids.length * FEATURES);
    ids.forEach((i, r) => x.set(q.subarray(i * FEATURES, (i + 1) * FEATURES), r * FEATURES));
    const out = await sessions.head.run({ query: new ort.Tensor("float32", x, [ids.length, FEATURES]), bank: bankTensor });
    const l = await out.logits.getData(true);
    for (let c = 0; c < C; c++) {
      const row = c * ids.length, base = c * CUBE ** 3;
      ids.forEach((i, r) => { logits[base + i] = l[row + r]; });
    }
  }
  lap("head", t);

  progress("Mapping the prediction to the target's voxel grid");
  t = performance.now();
  const arg = argmaxToNative(logits, C, targetCube);
  const pred = new Int32Array(arg.length);
  for (let i = 0; i < arg.length; i++) pred[i] = values[arg[i]];
  if (settings.ccFilter) {
    if (ctx.some((c) => c.partial)) {
      warnings.push("The connected-component filter was skipped: it takes the number of components of each label "
        + "from the context label maps, and some of them have unlabeled voxels.");
    } else {
      progress("Connected-component filter");
      const keep = new Map();
      for (const { label } of ctx) {
        for (const [v, k] of countComponents(label, [CUBE, CUBE, CUBE])) keep.set(v, Math.max(keep.get(v) || 0, k));
      }
      filterComponents(pred, targetCube.shape, keep);
    }
  }
  lap("postprocessing", t);

  const file = await writeLabelNifti(pred, target.image);
  // the page keeps every prediction: the smallest integer type that holds the label values
  const max = values[values.length - 1];
  const out = max < 256 ? Uint8Array.from(pred) : max < 65536 ? Uint16Array.from(pred) : pred;
  timings.total = (performance.now() - t0) / 1000;
  postMessage({ type: "done", pred: out, labels: values.slice(1), file, timings, warnings, ct }, [out.buffer, file.buffer]);
}

self.onmessage = async (event) => {
  if (event.data.type !== "run") throw new Error(`unknown message ${event.data.type}`);
  try {
    await run(event.data);
  } catch (err) {
    console.error(err);
    postMessage({ type: "error", message: err.message || String(err) });
  }
};
