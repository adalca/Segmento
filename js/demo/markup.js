// The demo section's markup, shared by the project page (index.html) and the demo page (demo/index.html).
// Each page has an empty <div id="demo-root"> where it goes; demo.js imports this module first, so the markup is
// in the page before demo.js looks up its elements. A page can set the section's title with data-title
// (data-title="": no title).

const root = document.getElementById("demo-root");
const title = root.dataset.title ?? "Try Segmento";
root.innerHTML = `
${title ? `<h2 class="text-center ">${title}</h2>` : ""}
<hr/>
<p>
  <b>Segment your own 3D volumes in the browser.</b>
  Give Segmento a context set of images with label maps, and a target image: it segments the context labels in the target.
  The model runs on your computer's GPU with WebGPU, so your volumes are not uploaded anywhere.
  The first run downloads the model (180 MB), which the browser then keeps.
</p>
<div class="demo-app" id="demo-app" hidden>
  <div class="demo-inputs">
    <div class="demo-block">
      <div class="demo-block-head">
        <h4>Context set</h4>
        <button type="button" class="demo-button is-light is-glow" id="demo-example">Load the NasalSeg example</button>
      </div>
      <ol class="demo-rows" id="demo-contexts"></ol>
      <button type="button" class="demo-button is-light" id="demo-add">+ Add a context</button>
      <p class="demo-help">
        NIfTI files (.nii, .nii.gz). Label maps hold whole numbers on their image's voxel grid: 0 is background,
        every other value is a label to segment. Mark unlabeled voxels (for example outside scribbles) with -1.
      </p>
    </div>
    <div class="demo-block">
      <h4>Target</h4>
      <div class="demo-row demo-target" id="demo-target"></div>
    </div>
    <details class="demo-block demo-settings">
      <summary>Settings</summary>
      <label>Image normalization
        <select id="demo-ct">
          <option value="auto" selected>Detect from the first context image</option>
          <option value="ct">CT (Hounsfield units, window -1024 to 1024)</option>
          <option value="other">Other modality (0 to 99.8th percentile window)</option>
        </select>
      </label>
      <label for="demo-points">Context points per label</label>
      <div class="demo-slider">
        <div class="demo-slider-ends" aria-hidden="true"><span>faster</span><span>slower</span></div>
        <input type="range" id="demo-points" min="0" max="4" step="1" value="2" list="demo-points-ticks">
        <datalist id="demo-points-ticks"><option value="0"></option><option value="1"></option><option value="2"></option><option value="3"></option><option value="4"></option></datalist>
        <div class="demo-slider-ticks" aria-hidden="true"><span>512</span><span>1024</span><span>2048</span><span>4096</span><span>8192</span></div>
      </div>
      <label>Seed for sampling context points <input type="number" id="demo-seed" value="0" min="0" step="1"></label>
      <label class="demo-check"><input type="checkbox" id="demo-cc" checked> Connected-component filter</label>
    </details>
    <button type="button" class="demo-button" id="demo-run" disabled>Segment the target</button>
    <progress id="demo-progress" max="1" hidden></progress>
    <p class="demo-status" id="demo-status" role="status" aria-live="polite"></p>
    <ul class="demo-warnings" id="demo-warnings"></ul>
    <p class="demo-help" id="demo-timings"></p>
  </div>
  <div class="demo-output" id="demo-output" hidden>
    <div class="demo-output-head">
      <label class="demo-control">Overlay opacity <input type="range" id="demo-opacity" min="0" max="1" step="0.05" value="0.5"></label>
      <label class="demo-control" title="Keyboard shortcut: Space or S"><input type="checkbox" id="demo-labels" checked> Overlay <kbd>Space</kbd></label>
      <label class="demo-control"><input type="checkbox" id="demo-crosshair" checked> Crosshair</label>
    </div>
    <div class="demo-view-block" id="demo-context-block" hidden>
      <div class="demo-view-head">
        <h4>Context</h4>
        <select id="demo-context-view" aria-label="Context volume to show"></select>
      </div>
      <div class="demo-viewer" id="demo-context-viewer"></div>
    </div>
    <div class="demo-view-block" id="demo-target-block" hidden>
      <div class="demo-view-head">
        <h4>Target</h4>
        <select id="demo-target-view" aria-label="Target volume to show"></select>
      </div>
      <div class="demo-viewer" id="demo-target-viewer"></div>
    </div>
    <ul class="demo-legend" id="demo-legend"></ul>
    <a class="demo-button is-light" id="demo-download" hidden>Download the prediction (.nii.gz)</a>
  </div>
</div>
<p class="demo-help">
  Example data: <a href="https://doi.org/10.5281/zenodo.13893419">NasalSeg</a> (CC BY 4.0), head CT with 5 labels:
  a target scan with its ground truth and 4 context scans.
  The browser version draws context points with its own random generator, so its predictions differ slightly from the Python code's for the same seed.
</p>
`;
