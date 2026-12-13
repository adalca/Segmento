/*
 * Animated method overview.
 * Steps follow the (consolidated) click animations of overview_animated.pptx;
 * each step reveals one or more image layers and/or dims the top panel.
 * Autoplays (looping) while visible; prev/next/dots/arrow keys step manually and pause.
 */
(function () {
  'use strict';

  var root = document.getElementById('method-anim');
  if (!root) return;

  // One entry per click (same 10 clicks as overview_animated.pptx).
  // `layers` = data-layer ids to reveal, `overlay` = dim the top panel on/off.
  var STEPS = [
    { layers: [1] },                  // feature extraction
    { layers: [2] },                  // label 0: features -> seg head -> z0
    { layers: [3] },                  // labels 1 ... k
    { layers: [4] },                  // softmax -> multi-label prediction
    { layers: [5] },                  // loss vs ground truth
    { layers: [6], overlay: true },   // zoom into the segmentation head
    { layers: [7] },                  // context features for label k + target features
    { layers: [8] },                  // sampling + cross-attention
    { layers: [9] },                  // predicted logits
    { overlay: false }                // full figure
  ];
  // Caption for each state (state 0 = before the first step).
  var CAPTIONS = [
    'Inputs: a target volume and annotated context volumes.',
    'The feature extractor computes spatial features for the target and each context volume.',
    'Label 0: context features are sampled for the label, and the segmentation head predicts logits z\u2080.',
    'The same features are reused for every other label, giving logits z\u2081 \u2026 z\u2096.',
    'A softmax across the K logits gives the multi-label prediction.',
    'Training: segmentation loss against the ground truth.',
    'Inside the segmentation head (for label k).',
    'Inputs to the head: context features for label k and the target features.',
    'Per-voxel target queries cross-attend to randomly sampled context features (keys & values).',
    'Predicted logits z\u2096 for label k.',
    'Full method overview.'
  ];
  var ICONS = {
    play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5v14l12-7z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>',
    replay: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5V2L7 6l5 4V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z"/></svg>'
  };
  var N = STEPS.length;                       // last state index
  var DELAY_FIRST = 1400, DELAY_STEP = 2000, DELAY_LAST = 5000;

  var layers = {};
  Array.prototype.forEach.call(root.querySelectorAll('.method-anim-layer'), function (el) {
    layers[el.getAttribute('data-layer')] = el;
  });
  var topPanel = root.querySelector('.method-anim-top');
  var controls = root.querySelector('.method-anim-controls');
  var btnPrev = root.querySelector('[data-action="prev"]');
  var btnPlay = root.querySelector('[data-action="play"]');
  var btnNext = root.querySelector('[data-action="next"]');
  var dotsWrap = root.querySelector('.method-anim-dots');
  var count = root.querySelector('.method-anim-count');
  var caption = root.querySelector('.method-anim-caption');

  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var state = reduceMotion ? N : 0;
  var playing = !reduceMotion;
  var inView = false;
  var timer = null;

  // dots
  var dots = [];
  for (var i = 0; i <= N; i++) {
    var d = document.createElement('button');
    d.type = 'button';
    d.className = 'method-anim-dot';
    d.setAttribute('aria-label', 'Go to step ' + i + ' of ' + N);
    d.addEventListener('click', (function (s) { return function () { pause(); go(s); }; })(i));
    dotsWrap.appendChild(d);
    dots.push(d);
  }

  function render() {
    var visible = {}, dim = false;
    for (var s = 0; s < state; s++) {
      (STEPS[s].layers || []).forEach(function (l) { visible[l] = true; });
      if ('overlay' in STEPS[s]) dim = STEPS[s].overlay;
    }
    Object.keys(layers).forEach(function (k) {
      layers[k].classList.toggle('is-off', !visible[k]);
    });
    topPanel.classList.toggle('is-dimmed', dim);
    dots.forEach(function (d, j) {
      d.classList.toggle('is-current', j === state);
      d.classList.toggle('is-done', j < state);
      d.setAttribute('aria-current', j === state ? 'step' : 'false');
    });
    count.textContent = state + ' / ' + N;
    caption.textContent = CAPTIONS[state] || '';
    btnPrev.disabled = state === 0;
    btnNext.disabled = state === N;
    var icon = playing ? 'pause' : state === N ? 'replay' : 'play';
    btnPlay.innerHTML = ICONS[icon];
    btnPlay.setAttribute('aria-label', icon === 'pause' ? 'Pause animation' : icon === 'replay' ? 'Replay animation' : 'Play animation');
  }

  function go(s) {
    state = Math.max(0, Math.min(N, s));
    render();
    schedule();
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing || !inView) return;
    var delay = state === 0 ? DELAY_FIRST : state === N ? DELAY_LAST : DELAY_STEP;
    timer = setTimeout(function () { go(state === N ? 0 : state + 1); }, delay);
  }

  function pause() { playing = false; clearTimeout(timer); render(); }
  function play() {
    playing = true;
    if (state === N) state = 0;
    render();
    schedule();
  }

  btnPrev.addEventListener('click', function () { pause(); go(state - 1); });
  btnNext.addEventListener('click', function () { pause(); go(state + 1); });
  btnPlay.addEventListener('click', function () { playing ? pause() : play(); });
  root.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowLeft') { pause(); go(state - 1); e.preventDefault(); }
    else if (e.key === 'ArrowRight') { pause(); go(state + 1); e.preventDefault(); }
  });
  root.setAttribute('tabindex', '0');

  // Only run the autoplay timer while the figure is on screen.
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      inView = entries[0].isIntersecting;
      schedule();
    }, { threshold: 0.35 }).observe(root);
  } else {
    inView = true;
  }

  controls.hidden = false;
  render();
  schedule();
})();
