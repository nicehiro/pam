// Staggered denoising: gamma_Z = clip(b - eta), gamma_A = clip(b), b = 1 + eta - k / K.
(function () {
  'use strict';
  const root = document.getElementById('schedule-demo');
  if (!root) return;

  const NS = 'http://www.w3.org/2000/svg';
  const K = 16, N_SKETCH = 11, N_ACTION = 16, X_MAX = 2 * K;
  const SKETCH = '#659e89', ACTION = '#b06a3c';
  // Image-based Push-T, 16-step DDIM base budget (paper, lead ablation).
  const PUSHT = {
    0: '0.779 ± 0.015 (153.0 ms)', 1: '0.801 ± 0.018 (155.2 ms)', 2: '0.805 ± 0.011 (158.1 ms)',
    4: '0.785 ± 0.029 (193.1 ms)', 8: '0.788 ± 0.023 (230.0 ms)', 16: '0.809 ± 0.027 (280.0 ms)',
  };

  const svg = root.querySelector('.schedule-plot');
  const leadInput = root.querySelector('[data-role=lead]');
  const iterInput = root.querySelector('[data-role=iter]');
  const playBtn = root.querySelector('[data-role=play]');
  const state = { lead: +leadInput.value, iter: 0, timer: null };

  const clip = (v) => Math.min(1, Math.max(0, v));
  const gammas = (i) => {
    const eta = state.lead / K, b = 1 + eta - i / K;
    return { z: clip(b - eta), a: clip(b) };
  };
  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(str, attrs, parent) {
    const t = el('text', Object.assign({ 'font-family': 'Source Sans 3, sans-serif', 'font-size': 12, fill: '#6b7178' }, attrs), parent);
    t.textContent = str;
    return t;
  }

  const makeTokens = (row, n, color) => Array.from({ length: n }, () => {
    const t = document.createElement('span');
    t.className = 'token';
    t.style.setProperty('--c', color);
    row.appendChild(t);
    return t;
  });
  const sketchTokens = makeTokens(root.querySelector('[data-role=sketch-tokens]'), N_SKETCH, SKETCH);
  const actionTokens = makeTokens(root.querySelector('[data-role=action-tokens]'), N_ACTION, ACTION);

  function drawPlot() {
    svg.replaceChildren();
    const box = { x0: 46, x1: 506, y0: 206, y1: 18 };
    const mapY = (g) => box.y0 - g * (box.y0 - box.y1);
    const mapX = (i) => box.x0 + (i / X_MAX) * (box.x1 - box.x0);
    for (let i = 0; i <= X_MAX; i += 4) {
      el('line', { x1: mapX(i), y1: box.y0, x2: mapX(i), y2: box.y1, stroke: '#f2f0f0' }, svg);
      text(String(i), { x: mapX(i), y: box.y0 + 16, 'text-anchor': 'middle', 'font-size': 10.5, 'font-family': 'Source Code Pro, monospace', fill: '#a0a5ab' }, svg);
    }
    [0, 0.5, 1].forEach((g) => text(g.toFixed(1), { x: box.x0 - 8, y: mapY(g) + 4, 'text-anchor': 'end', 'font-size': 10.5, 'font-family': 'Source Code Pro, monospace', fill: '#a0a5ab' }, svg));
    el('line', { x1: box.x0, y1: box.y0, x2: box.x1, y2: box.y0, stroke: '#c9ccd0' }, svg);
    el('line', { x1: box.x0, y1: box.y0, x2: box.x0, y2: box.y1, stroke: '#c9ccd0' }, svg);
    text('sampler iteration', { x: box.x1, y: box.y0 + 34, 'text-anchor': 'end', 'font-size': 11.5 }, svg);
    text('noise level γ', { x: 12, y: box.y1 + 90, transform: `rotate(-90 12 ${box.y1 + 90})`, 'text-anchor': 'middle', 'font-size': 11.5 }, svg);

    const end = K + state.lead;
    el('rect', { x: mapX(end), y: box.y1, width: box.x1 - mapX(end), height: box.y0 - box.y1, fill: '#fafafa' }, svg);
    [['z', SKETCH, 'Z', 'sketch'], ['a', ACTION, 'A', 'action']].forEach(([key, color, sub, name], idx) => {
      const pts = [];
      for (let i = 0; i <= end; i++) pts.push([mapX(i), mapY(gammas(i)[key])]);
      el('polyline', { points: pts.map((p) => p.join(',')).join(' '), fill: 'none', stroke: color, 'stroke-width': 2.6, 'stroke-linejoin': 'round' }, svg);
      pts.forEach((p) => el('circle', { cx: p[0], cy: p[1], r: 2.4, fill: color }, svg));
      const lx = box.x1 - 6, ly = box.y1 + 14 + idx * 18;
      el('line', { x1: lx - 118, y1: ly - 4, x2: lx - 98, y2: ly - 4, stroke: color, 'stroke-width': 3 }, svg);
      text('', { x: lx - 92, y: ly, 'font-size': 12, fill: '#26282b' }, svg)
        .innerHTML = `γ<tspan baseline-shift="sub" font-size="9">${sub}</tspan> ${name}`;
    });
    const g = gammas(state.iter);
    el('line', { x1: mapX(state.iter), y1: box.y0, x2: mapX(state.iter), y2: box.y1, stroke: '#232323', 'stroke-dasharray': '3 3' }, svg);
    el('circle', { cx: mapX(state.iter), cy: mapY(g.z), r: 5, fill: '#fff', stroke: SKETCH, 'stroke-width': 2.5 }, svg);
    el('circle', { cx: mapX(state.iter), cy: mapY(g.a), r: 5, fill: '#fff', stroke: ACTION, 'stroke-width': 2.5 }, svg);
  }

  function render() {
    const end = K + state.lead;
    iterInput.max = String(end);
    if (state.iter > end) state.iter = end;
    iterInput.value = state.iter;
    const g = gammas(state.iter), next = gammas(Math.min(state.iter + 1, end));
    const zActive = state.iter < end && next.z !== g.z, aActive = state.iter < end && next.a !== g.a;
    sketchTokens.forEach((t) => { t.style.setProperty('--noise', g.z); t.classList.toggle('is-updating', zActive); });
    actionTokens.forEach((t) => { t.style.setProperty('--noise', g.a); t.classList.toggle('is-updating', aActive); });
    drawPlot();

    const frac = state.lead === 0 ? '0' : state.lead === K ? '1' : `${state.lead / gcd(state.lead, K)}/${K / gcd(state.lead, K)}`;
    root.querySelector('[data-role=lead-value]').textContent = frac;
    root.querySelector('[data-role=iter-value]').textContent = `${state.iter} / ${end}`;
    root.querySelector('[data-role=status]').textContent = `NFE = ${end}`;
    const next_ = zActive && aActive ? 'both streams' : zActive ? 'sketch only' : aActive ? 'actions only' : 'done';
    const stats = [
      ['γ_Z, γ_A', `${g.z.toFixed(3)}, ${g.a.toFixed(3)}`],
      ['next update', next_],
      ['updates per stream', `${K} each`],
      ['NFE', `${end} (K = ${K})`],
      ['Push-T coverage', PUSHT[state.lead] || 'not evaluated at this lead'],
    ];
    const dl = root.querySelector('[data-role=stats]');
    dl.replaceChildren();
    stats.forEach(([k, v]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = k;
      dd.textContent = v;
      dl.append(dt, dd);
    });
  }
  function gcd(a, b) { return b ? gcd(b, a % b) : a; }

  function stop() {
    clearInterval(state.timer);
    state.timer = null;
    playBtn.textContent = 'Play';
  }
  leadInput.addEventListener('input', () => { state.lead = +leadInput.value; render(); });
  iterInput.addEventListener('input', () => { state.iter = +iterInput.value; render(); });
  playBtn.addEventListener('click', () => {
    if (state.timer) return stop();
    playBtn.textContent = 'Pause';
    if (state.iter >= K + state.lead) state.iter = 0;
    let hold = 0;
    state.timer = setInterval(() => {
      if (state.iter >= K + state.lead) {
        if (++hold > 5) { hold = 0; state.iter = 0; render(); }
        return;
      }
      state.iter += 1;
      render();
    }, 260);
  });
  render();
})();
