// The in-browser Segmento demo: inputs, running the worker, showing the result.

import "./markup.js";  // first: puts the demo markup in the page
import { readNifti, sameGrid } from "./nifti.js";
import { SliceViewer } from "./viewer.js";
import { diceScores } from "./volume.js";

// The ONNX graphs (written by interseg3d/scripts/export_segmento_onnx.py) on Hugging Face
const MODEL_BASE = "https://huggingface.co/halleewong/segmento/resolve/main/onnx";
// resolved from this module, not the page, so the demo works at / and at /demo/
const EXAMPLE = new URL("../../assets/demo/nasalseg", import.meta.url).href;
// context points per label, one per step of the slider
const POINTS = [512, 1024, 2048, 4096, 8192];
const PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990",
                 "#dcbeff", "#800000", "#aaffc3", "#000075", "#fabed4", "#008080", "#9a6324", "#808000"];

const $ = (sel) => document.querySelector(sel);
const root = $("#demo-app");
// predictions: every prediction made for the current target, in order ({ pred, labels, file, settings, ... })
const state = { contexts: [], target: { image: null, label: null }, labelNames: {}, predictions: [], running: false };
const contextViewer = new SliceViewer($("#demo-context-viewer"));
const targetViewer = new SliceViewer($("#demo-target-viewer"));
let worker = null;  // started on the first run, so that a page view does not load onnxruntime

// Reads a NIfTI volume and gives it a unique id: the worker keeps its features between runs under that id.
let volumes = 0;
async function load(buffer, name) {
  const volume = await readNifti(buffer, name);
  volume.id = volumes++;
  return volume;
}

const colorOf = (labels) => new Map(labels.map((v, i) => [v, PALETTE[i % PALETTE.length]]));
const fmt = (x, d = 2) => Number(x.toFixed(d)).toString();
const describe = (v) => `${v.shape.join(" × ")} voxels, ${v.spacing.map((s) => fmt(s)).join(" × ")} mm`;

// Drops the predictions (they belong to the current target) and their download URLs.
function clearPredictions() {
  for (const p of state.predictions) if (p.url) URL.revokeObjectURL(p.url);
  state.predictions = [];
}

function setStatus(text, kind = "") {
  const el = $("#demo-status");
  el.textContent = text;
  el.className = `demo-status ${kind}`;
}

function contextLabels() {
  const values = new Set();
  for (const c of state.contexts) {
    if (!c.label) continue;
    for (const v of new Set(c.label.data)) if (v > 0) values.add(v);
  }
  return Array.from(values).sort((a, b) => a - b);
}

// ---------- inputs ----------

function fileSlot(label, onFile) {
  const wrap = document.createElement("label");
  wrap.className = "demo-file";
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".nii,.nii.gz,.gz";
  const name = document.createElement("span");
  name.className = "demo-file-name";
  name.textContent = label;
  wrap.append(input, name);
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return;
    try {
      const volume = await load(await file.arrayBuffer(), file.name);
      onFile(volume);
      // the example's label names no longer apply
      state.labelNames = {};
      name.textContent = file.name;
      wrap.title = describe(volume);
      wrap.classList.add("has-file");
      update();
    } catch (err) {
      update(err.message);
    }
  });
  return { wrap, setName: (text) => { name.textContent = text; wrap.classList.add("has-file"); } };
}

function removeButton(label, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "demo-remove";
  button.setAttribute("aria-label", label);
  button.title = label;
  button.textContent = "×";
  button.addEventListener("click", onClick);
  return button;
}

function addContextRow(entry = { image: null, label: null }) {
  state.contexts.push(entry);
  renderContexts();
}

function renderContexts() {
  const list = $("#demo-contexts");
  list.replaceChildren();
  state.contexts.forEach((entry, n) => {
    const row = document.createElement("li");
    row.className = "demo-row";
    const title = document.createElement("span");
    title.className = "demo-row-title";
    title.textContent = `Context ${n + 1}`;
    const image = fileSlot("Image", (v) => { entry.image = v; });
    const label = fileSlot("Label map", (v) => { entry.label = v; });
    if (entry.image) image.setName(entry.image.name);
    if (entry.label) label.setName(entry.label.name);
    const remove = removeButton(`Remove context ${n + 1}`, () => {
      state.contexts.splice(n, 1);
      renderContexts();
      update();
    });
    row.append(title, image.wrap, label.wrap, remove);
    list.append(row);
  });
}

function renderTarget() {
  const box = $("#demo-target");
  box.replaceChildren();
  // a new target image drops the target label map and the predictions, which belong to the previous image
  const image = fileSlot("Image", (v) => {
    state.target = { image: v, label: null };
    clearPredictions();
    renderTarget();
  });
  const label = fileSlot("Label map (optional, for Dice)", (v) => { state.target.label = v; renderTarget(); });
  if (state.target.image) image.setName(state.target.image.name);
  if (state.target.label) label.setName(state.target.label.name);
  box.append(image.wrap, label.wrap);
  if (state.target.image || state.target.label) box.append(removeButton("Remove the target", () => {
    state.target = { image: null, label: null };
    clearPredictions();
    renderTarget();
    update();
  }));
}

// Checks the inputs; returns an error message, or "" if the demo can run.
function inputError() {
  if (!state.contexts.length) return "Add at least one context (an image and its label map).";
  for (const [n, c] of state.contexts.entries()) {
    if (!c.image || !c.label) return `Context ${n + 1} needs an image and a label map.`;
    if (!sameGrid(c.image, c.label)) {
      return `Context ${n + 1}: the image and the label map are on different voxel grids (shape or affine differ).`;
    }
  }
  if (!state.target.image) return "Choose a target image.";
  if (state.target.label && !sameGrid(state.target.image, state.target.label)) {
    return "Target: the image and the label map are on different voxel grids (shape or affine differ).";
  }
  return "";
}

// Enables the run button and shows what the inputs still need; `message` is an error to show instead.
function update(message = null) {
  const error = inputError();
  $("#demo-run").disabled = state.running || Boolean(error) || !state.webgpu;
  if (message) setStatus(message, "is-error");
  else if (!state.running && state.webgpu) setStatus(error || "Ready.", error ? "" : "is-ready");
  renderViews();
}

// ---------- viewers ----------

// Sets the options of a select, keeping its current choice if it is still offered, else choosing `fallback` (if
// offered; otherwise the first option).
function fillSelect(select, options, fallback = null) {
  const current = select.value;
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (options.some(([v]) => v === current)) select.value = current;
  else if (options.some(([v]) => v === fallback)) select.value = fallback;
}

// Names of the predictions in the target viewer's menu: numbered, with the settings that differ between them.
function predictionNames(predictions) {
  if (predictions.length === 1) return ["Prediction"];
  const sets = new Map();  // context sets, lettered in order of first use
  for (const { settings } of predictions) {
    if (!sets.has(settings.contexts)) sets.set(settings.contexts, String.fromCharCode(65 + sets.size));
  }
  const fields = [
    (s) => (sets.size > 1 ? `context set ${sets.get(s.contexts)} (${s.numContexts} context${s.numContexts > 1 ? "s" : ""})` : ""),
    (s) => `${s.numPoints} points`,
    (s) => `seed ${s.seed}`,
    (s) => `filter ${s.ccFilter ? "on" : "off"}`,
    (s) => (s.ct ? "CT window" : "percentile window"),
  ];
  const varying = fields.filter((f) => new Set(predictions.map((p) => f(p.settings))).size > 1);
  return predictions.map((p, k) => {
    const differences = varying.map((f) => f(p.settings));
    return `Prediction ${k + 1}${differences.length ? `: ${differences.join(", ")}` : ""}`;
  });
}

// The prediction the legend and the download refer to: the one shown, else the latest.
function currentPrediction() {
  const view = $("#demo-target-view").value;
  if (view.startsWith("prediction-")) return state.predictions[Number(view.split("-")[1])];
  return state.predictions[state.predictions.length - 1] || null;
}

// Dice of a prediction against the current target label map, or null without one.
function diceOf(prediction) {
  const label = state.target.label;
  if (!prediction || !label) return null;
  if (!prediction.dice || prediction.dice.labelId !== label.id) {
    prediction.dice = { labelId: label.id, scores: diceScores(prediction.pred, label.data, prediction.labels) };
  }
  return prediction.dice.scores;
}

function renderViews() {
  const target = [];
  if (state.target.image) {
    const names = predictionNames(state.predictions);
    state.predictions.forEach((_, k) => target.push([`prediction-${k}`, names[k]]));
    if (state.target.label) target.push(["label", "Ground truth"]);
    target.push(["image", "Image"]);
  }
  // the target viewer starts on the image, ground truth or not (and shows each new prediction, see onMessage)
  fillSelect($("#demo-target-view"), target, "image");
  fillSelect($("#demo-context-view"), state.contexts.flatMap((c, n) => (c.image ? [[String(n), `Context ${n + 1}`]] : [])));
  showViews();
}

function showViews() {
  const prediction = currentPrediction();
  const labels = prediction ? prediction.labels : contextLabels();
  // colors by label value over every label shown anywhere, so that they do not change between predictions
  const all = new Set([...contextLabels(), ...state.predictions.flatMap((p) => p.labels)]);
  const colors = colorOf(Array.from(all).sort((a, b) => a - b));
  const contextView = $("#demo-context-view").value, targetView = $("#demo-target-view").value;
  $("#demo-context-block").hidden = !contextView;
  $("#demo-target-block").hidden = !targetView;
  $("#demo-output").hidden = !contextView && !targetView;
  if (contextView) {
    const c = state.contexts[Number(contextView)];
    contextViewer.show(c.image, c.label ? c.label.data : null, colors);
  } else {
    contextViewer.clear();
  }
  if (targetView.startsWith("prediction-")) targetViewer.show(state.target.image, prediction.pred, colors);
  else if (targetView === "label") targetViewer.show(state.target.image, state.target.label.data, colors);
  else if (targetView === "image") targetViewer.show(state.target.image, null, colors);
  else targetViewer.clear();
  renderLegend(labels, colors, diceOf(prediction));
  renderDownload(prediction);
}

function renderDownload(prediction) {
  const link = $("#demo-download");
  link.hidden = !prediction;
  if (!prediction) return;
  if (!prediction.url) prediction.url = URL.createObjectURL(new Blob([prediction.file], { type: "application/gzip" }));
  link.href = prediction.url;
  const k = state.predictions.indexOf(prediction) + 1;
  link.download = `${state.target.image.name.replace(/\.nii(\.gz)?$/, "")}_segmento${state.predictions.length > 1 ? `_${k}` : ""}.nii.gz`;
  link.textContent = state.predictions.length > 1 ? `Download prediction ${k} (.nii.gz)` : "Download the prediction (.nii.gz)";
}

function renderLegend(labels, colors, dice) {
  const legend = $("#demo-legend");
  legend.replaceChildren(...labels.map((v) => {
    const item = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "demo-swatch";
    swatch.style.background = colors.get(v);
    const name = state.labelNames[v] ? `${v}: ${state.labelNames[v]}` : `Label ${v}`;
    item.append(swatch, document.createTextNode(dice ? `${name} (Dice ${fmt(dice.get(v), 1)})` : name));
    return item;
  }));
  if (dice) {
    const mean = labels.reduce((s, v) => s + dice.get(v), 0) / labels.length;
    const item = document.createElement("li");
    item.className = "demo-mean";
    item.textContent = `Mean Dice ${fmt(mean, 1)}`;
    legend.append(item);
  }
}

// ---------- example ----------

async function loadExample() {
  setStatus("Loading the NasalSeg example…");
  const manifest = await (await fetch(`${EXAMPLE}/manifest.json`)).json();
  const read = async (file) => {
    const response = await fetch(`${EXAMPLE}/${file}`);
    if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
    return load(await response.arrayBuffer(), file);
  };
  state.contexts = await Promise.all(manifest.contexts.map(async (c) => ({ image: await read(c.image), label: await read(c.label) })));
  state.target = { image: await read(manifest.target.image), label: await read(manifest.target.label) };
  state.labelNames = manifest.labels;
  clearPredictions();
  $("#demo-ct").value = "auto";
  renderContexts();
  renderTarget();
  update();
  $("#demo-target-view").value = "image";  // even if the ground truth was shown before
  showViews();
}

// ---------- running ----------

function run() {
  state.running = true;
  $("#demo-run").disabled = true;
  $("#demo-progress").hidden = false;
  $("#demo-warnings").replaceChildren();
  $("#demo-timings").textContent = "";
  setStatus("Starting…");
  const ct = $("#demo-ct").value;
  const settings = {
    ct: ct === "auto" ? "auto" : ct === "ct",
    numPoints: POINTS[Number($("#demo-points").value)],
    ccFilter: $("#demo-cc").checked,
    seed: Number($("#demo-seed").value),
  };
  // what the prediction is named by; ct is replaced by the worker's choice when "auto"
  state.pending = { ...settings, contexts: state.contexts.map((c) => `${c.image.id}/${c.label.id}`).join(" "),
                    numContexts: state.contexts.length };
  if (!worker) startWorker();
  // structured clone: the page keeps its copies of the volumes for the viewer
  worker.postMessage({
    type: "run",
    modelBase: MODEL_BASE,
    contexts: state.contexts.map(({ image, label }) => ({ image, label })),
    target: { image: state.target.image },
    settings,
  });
}

function onMessage({ data }) {
  if (data.type === "progress") {
    setStatus(data.text);
    const bar = $("#demo-progress");
    if (data.fraction === null) bar.removeAttribute("value");
    else bar.value = data.fraction;
    return;
  }
  state.running = false;
  $("#demo-progress").hidden = true;
  if (data.type === "error") {
    update(`Error: ${data.message}`);
    return;
  }
  state.predictions.push({ ...data, settings: { ...state.pending, ct: data.ct } });
  const t = data.timings;
  $("#demo-timings").textContent = `Done in ${fmt(t.total, 1)}s: model ${fmt(t.model, 1)}s, preprocessing `
    + `${fmt(t.preprocessing, 1)}s, features ${fmt(t.features, 1)}s, head ${fmt(t.head, 1)}s, `
    + `postprocessing ${fmt(t.postprocessing, 1)}s.`;
  $("#demo-warnings").replaceChildren(...data.warnings.map((w) => Object.assign(document.createElement("li"), { textContent: w })));
  update();
  $("#demo-target-view").value = `prediction-${state.predictions.length - 1}`;
  showViews();
}

function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = onMessage;
  worker.onerror = (event) => {
    state.running = false;
    $("#demo-progress").hidden = true;
    update(`Error in the worker: ${event.message}`);
  };
}

// ---------- setup ----------

async function checkWebGPU() {
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
  state.webgpu = Boolean(adapter);
  if (!adapter) {
    setStatus("This demo needs WebGPU, which this browser does not provide. Try a recent version of Chrome, Edge "
      + "or Safari on a computer with a GPU.", "is-error");
  }
}

$("#demo-add").addEventListener("click", () => { addContextRow(); update(); });
// the glowing button is the next step: the example, then "Segment the target" once the example is in
$("#demo-example").addEventListener("click", () => {
  $("#demo-example").classList.remove("is-glow");
  loadExample().then(() => $("#demo-run").classList.add("is-glow"), (err) => {
    $("#demo-example").classList.add("is-glow");
    update(err.message);
  });
});
$("#demo-run").addEventListener("click", () => { $("#demo-run").classList.remove("is-glow"); run(); });
$("#demo-context-view").addEventListener("change", showViews);
$("#demo-target-view").addEventListener("change", showViews);
$("#demo-opacity").addEventListener("input", (e) => {
  for (const v of [contextViewer, targetViewer]) v.setOpacity(Number(e.target.value));
});
$("#demo-labels").addEventListener("change", (e) => {
  for (const v of [contextViewer, targetViewer]) v.setLabels(e.target.checked);
});
// Space or S shows or hides the segmentations while the viewers are on screen. Keys typed into a field are left to
// it, and so are keys on a button, checkbox, link or menu reached with the keyboard (Space presses it); one focused by a
// mouse click does not keep Space, so clicking "Segment the target" and then Space works. (:focus-visible cannot
// tell: browsers turn it on for the focused element as soon as a key is pressed.)
let keyboardFocus = false;
document.addEventListener("pointerdown", () => { keyboardFocus = false; }, true);
document.addEventListener("keydown", (e) => { if (e.key === "Tab") keyboardFocus = true; }, true);
function viewersOnScreen() {
  const output = $("#demo-output");
  if (output.hidden) return false;
  const rect = output.getBoundingClientRect();
  return rect.bottom > 0 && rect.top < window.innerHeight;
}
document.addEventListener("keydown", (e) => {
  const space = e.key === " ";
  if (!(space || e.key.toLowerCase() === "s") || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
  if (e.target.closest("input:not([type=range]):not([type=checkbox]), textarea, [contenteditable]")) return;
  // a menu picked from with the mouse (the viewers' Context and Target menus) keeps focus but not the keys
  if (e.target.closest("button, a, summary, select, input[type=checkbox]") && keyboardFocus) return;
  if (!viewersOnScreen()) return;
  if (space) e.preventDefault();  // instead of scrolling the page
  if (e.repeat) return;
  const box = $("#demo-labels");
  box.checked = !box.checked;
  box.dispatchEvent(new Event("change"));
});
$("#demo-crosshair").addEventListener("change", (e) => {
  for (const v of [contextViewer, targetViewer]) v.setCrosshair(e.target.checked);
});
$("#demo-points").addEventListener("input", (e) => e.target.setAttribute("aria-valuetext", `${POINTS[e.target.value]} points`));
$("#demo-points").setAttribute("aria-valuetext", `${POINTS[$("#demo-points").value]} points`);

renderContexts();
renderTarget();
root.hidden = false;
await checkWebGPU();
if (state.webgpu) addContextRow();
update();
