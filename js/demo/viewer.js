// Three-plane slice viewer of a RAS volume (see nifti.js) with a label overlay: labels filled with an adjustable
// opacity and outlined with solid lines.
//
// Axial and coronal views are in radiological convention (patient right on the left of the image); the sagittal
// view has anterior on the left. The three views share one physical scale (mm per screen pixel). In a view, the
// mouse wheel steps through the slices, and clicking or dragging moves the other two views to that point.

const VIEWS = [
  // fixed axis; volume axes along the image's columns and rows, each shown from its positive end (R, A, S) first
  { name: "Axial", axis: 2, cols: 0, rows: 1 },
  { name: "Coronal", axis: 1, cols: 0, rows: 2 },
  { name: "Sagittal", axis: 0, cols: 1, rows: 2 },
];
const CROSSHAIR = "rgba(120, 180, 255, 0.55)";
const WHEEL_STEP = 40;  // wheel distance (pixels) per slice, so that trackpads do not race through the slices

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function element(tag, className, parent) {
  const el = document.createElement(tag);
  el.className = className;
  parent.append(el);
  return el;
}

export class SliceViewer {
  constructor(root) {
    this.root = root;
    this.volume = null;
    this.overlay = null;
    this.colors = new Map();
    this.opacity = 0.5;
    this.crosshair = true;
    this.labels = true;  // whether the overlay is drawn
    this.frame = null;
    this.panes = VIEWS.map((view) => {
      const pane = element("div", "viewer-pane", root);
      const stage = element("div", "viewer-stage", pane);
      const canvas = element("canvas", "", stage);
      const title = element("span", "viewer-title", stage);
      title.textContent = view.name;
      const index = element("span", "viewer-index", stage);
      const slider = element("input", "viewer-slider", pane);
      slider.type = "range";
      slider.min = 0;
      slider.setAttribute("aria-label", `${view.name} slice`);
      slider.addEventListener("input", () => { this.cursor[view.axis] = Number(slider.value); this.schedule(); });
      const p = { view, stage, canvas, index, slider, image: document.createElement("canvas"),
                  labels: document.createElement("canvas"), wheel: 0 };
      this.listen(p);
      return p;
    });
    new ResizeObserver(() => this.schedule()).observe(root);
  }

  listen(p) {
    const { view, canvas, stage } = p;
    const point = (event) => {
      const rect = canvas.getBoundingClientRect();
      const shape = this.volume.shape;
      const c = Math.floor(((event.clientX - rect.left) / rect.width) * shape[view.cols]);
      const r = Math.floor(((event.clientY - rect.top) / rect.height) * shape[view.rows]);
      this.cursor[view.cols] = Math.min(Math.max(shape[view.cols] - 1 - c, 0), shape[view.cols] - 1);
      this.cursor[view.rows] = Math.min(Math.max(shape[view.rows] - 1 - r, 0), shape[view.rows] - 1);
      this.schedule();
    };
    canvas.addEventListener("pointerdown", (event) => {
      if (!this.volume) return;
      canvas.setPointerCapture(event.pointerId);
      point(event);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (this.volume && canvas.hasPointerCapture(event.pointerId)) point(event);
    });
    stage.addEventListener("wheel", (event) => {
      if (!this.volume) return;
      event.preventDefault();  // scroll the slices, not the page
      p.wheel += event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? event.deltaY : Math.sign(event.deltaY) * WHEEL_STEP;
      const steps = Math.trunc(p.wheel / WHEEL_STEP);
      if (!steps) return;
      p.wheel -= steps * WHEEL_STEP;
      const n = this.volume.shape[view.axis];
      this.cursor[view.axis] = Math.min(Math.max(this.cursor[view.axis] - steps, 0), n - 1);
      this.schedule();
    }, { passive: false });
  }

  // volume: { data, shape, spacing }; overlay: label values on the same grid, or null; colors: Map value -> "#rrggbb"
  show(volume, overlay = null, colors = new Map()) {
    const reset = !this.volume || this.volume.shape.some((n, a) => n !== volume.shape[a]);
    this.volume = volume;
    this.overlay = overlay;
    this.colors = new Map(Array.from(colors, ([v, hex]) => [v, hexToRgb(hex)]));
    if (reset) {
      this.cursor = volume.shape.map((n) => Math.floor(n / 2));
      this.window = displayWindow(volume.data);
    }
    if (overlay && reset) this.cursor = labelCenter(overlay, volume.shape) || this.cursor;
    for (const p of this.panes) p.slider.max = volume.shape[p.view.axis] - 1;
    this.render();
  }

  setOpacity(opacity) {
    this.opacity = opacity;
    this.schedule();
  }

  setLabels(on) {
    this.labels = on;
    this.schedule();
  }

  setCrosshair(on) {
    this.crosshair = on;
    this.schedule();
  }

  clear() {
    this.volume = null;
    for (const p of this.panes) p.canvas.getContext("2d").clearRect(0, 0, p.canvas.width, p.canvas.height);
  }

  schedule() {
    if (this.frame === null) this.frame = requestAnimationFrame(() => { this.frame = null; this.render(); });
  }

  render() {
    if (!this.volume) return;
    const { shape, spacing } = this.volume;
    // one scale for the three views: the largest at which every view fits the width of its pane
    const width = this.panes[0].stage.clientWidth;
    if (!width) return;
    const physical = this.panes.map(({ view }) => [shape[view.cols] * spacing[view.cols], shape[view.rows] * spacing[view.rows]]);
    const scale = Math.min(...physical.map(([w]) => width / w));
    const height = Math.max(...physical.map(([, h]) => h * scale));
    this.panes.forEach((p, i) => {
      p.stage.style.height = `${height}px`;
      this.renderPane(p, physical[i][0] * scale, physical[i][1] * scale);
    });
  }

  renderPane(p, cssW, cssH) {
    const { data, shape } = this.volume;
    const { view, canvas, index, slider } = p;
    const strides = [shape[1] * shape[2], shape[2], 1];
    const [lo, hi] = this.window;
    const w = shape[view.cols], h = shape[view.rows];
    // the slice as two images at voxel resolution: intensities (drawn smoothly) and labels (drawn with sharp edges)
    p.image.width = p.labels.width = w;
    p.image.height = p.labels.height = h;
    const gray = p.image.getContext("2d").createImageData(w, h);
    const labels = p.labels.getContext("2d").createImageData(w, h);
    const alpha = Math.round(this.opacity * 255);
    const base = this.cursor[view.axis] * strides[view.axis];
    const slice = new Int32Array(w * h);  // label values of the slice, for the outlines
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const i = base + (w - 1 - c) * strides[view.cols] + (h - 1 - r) * strides[view.rows];
        const o = 4 * (r * w + c);
        const g = ((data[i] - lo) / (hi - lo)) * 255;
        gray.data[o] = gray.data[o + 1] = gray.data[o + 2] = g;  // clamped by the Uint8ClampedArray
        gray.data[o + 3] = 255;
        const color = this.labels && this.overlay && this.overlay[i] !== 0 ? this.colors.get(this.overlay[i]) : null;
        if (color) {
          slice[r * w + c] = this.overlay[i];
          labels.data[o] = color[0];
          labels.data[o + 1] = color[1];
          labels.data[o + 2] = color[2];
          labels.data[o + 3] = alpha;
        }
      }
    }
    p.image.getContext("2d").putImageData(gray, 0, 0);
    p.labels.getContext("2d").putImageData(labels, 0, 0);

    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(p.image, 0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(p.labels, 0, 0, canvas.width, canvas.height);
    if (this.labels && this.overlay) this.outline(ctx, slice, w, h, dpr);

    if (this.crosshair) {  // the positions of the other two views
      const x = ((w - 1 - this.cursor[view.cols] + 0.5) / w) * canvas.width;
      const y = ((h - 1 - this.cursor[view.rows] + 0.5) / h) * canvas.height;
      ctx.strokeStyle = CROSSHAIR;
      ctx.lineWidth = dpr;
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, 0);
      ctx.lineTo(Math.round(x) + 0.5, canvas.height);
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(canvas.width, Math.round(y) + 0.5);
      ctx.stroke();
    }

    slider.value = this.cursor[view.axis];
    index.textContent = `${this.cursor[view.axis] + 1}/${shape[view.axis]}`;
  }

  // Solid outlines of the labels of a slice (label values, w x h, 0 = none): a line along every voxel edge where a
  // label meets another value, at screen resolution, one path per label.
  outline(ctx, slice, w, h, dpr) {
    const sx = ctx.canvas.width / w, sy = ctx.canvas.height / h;
    const paths = new Map();
    const edge = (v, c0, r0, c1, r1) => {
      let path = paths.get(v);
      if (!path) paths.set(v, (path = new Path2D()));
      path.moveTo(c0 * sx, r0 * sy);
      path.lineTo(c1 * sx, r1 * sy);
    };
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const v = slice[r * w + c];
        if (!v) continue;
        if (c === 0 || slice[r * w + c - 1] !== v) edge(v, c, r, c, r + 1);
        if (c === w - 1 || slice[r * w + c + 1] !== v) edge(v, c + 1, r, c + 1, r + 1);
        if (r === 0 || slice[(r - 1) * w + c] !== v) edge(v, c, r, c + 1, r);
        if (r === h - 1 || slice[(r + 1) * w + c] !== v) edge(v, c, r + 1, c + 1, r + 1);
      }
    }
    ctx.lineWidth = 1.5 * dpr;
    ctx.lineCap = "square";
    for (const [v, path] of paths) {
      ctx.strokeStyle = `rgb(${this.colors.get(v).join(",")})`;
      ctx.stroke(path);
    }
  }
}

// Display window: 0.5th to 99.5th percentile of a sample of the voxels.
function displayWindow(data) {
  const step = Math.max(1, Math.floor(data.length / 200000));
  const sample = [];
  for (let i = 0; i < data.length; i += step) sample.push(data[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(0.005 * (sample.length - 1))], hi = sample[Math.floor(0.995 * (sample.length - 1))];
  return hi > lo ? [lo, hi] : [lo, lo + 1];
}

// Center of mass of the labelled voxels, or null if there are none.
function labelCenter(label, shape) {
  const sum = [0, 0, 0];
  let n = 0;
  for (let i = 0; i < shape[0]; i++) {
    for (let j = 0; j < shape[1]; j++) {
      for (let k = 0; k < shape[2]; k++) {
        if (label[(i * shape[1] + j) * shape[2] + k] > 0) { sum[0] += i; sum[1] += j; sum[2] += k; n++; }
      }
    }
  }
  return n ? sum.map((s) => Math.round(s / n)) : null;
}
