// Interactive 2D illustration of the proprioceptive sketch: arc-length phase,
// endpoint-constrained clamped cubic B-spline fit, and invariance to re-timing.
(function () {
  'use strict';
  const root = document.getElementById('sketch-demo');
  if (!root) return;

  const NS = 'http://www.w3.org/2000/svg';
  const T = 64;            // time steps in the demonstration
  const H = 8;             // action chunk length shown
  const N_PHASE = 64;      // phase samples used for fitting
  const LIGHT = [159, 203, 184];
  const DARK = [52, 94, 78];
  const WAYPOINTS = [[0.07, 0.30], [0.20, 0.72], [0.42, 0.86], [0.60, 0.62], [0.50, 0.36], [0.66, 0.14], [0.86, 0.26], [0.93, 0.62]];
  const TIMINGS = {
    constant: () => 1,
    accelerate: (u) => 0.2 + 1.6 * u,
    pause: (u) => (u > 0.38 && u < 0.58 ? 0 : 1),
  };

  const pathSvg = root.querySelector('.path-view');
  const timeSvg = root.querySelector('.time-plot');
  const phaseSvg = root.querySelector('.phase-plot');
  const stepInput = root.querySelector('[data-role=step]');
  const mInput = root.querySelector('[data-role=m]');
  const playBtn = root.querySelector('[data-role=play]');
  const status = root.querySelector('[data-role=status]');

  const lerp = (a, b, t) => a + (b - a) * t;
  const phaseColor = (p) => `rgb(${LIGHT.map((c, i) => Math.round(lerp(c, DARK[i], p))).join(',')})`;
  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  // Dense Catmull-Rom curve through the waypoints, parameterized by arc length.
  const dense = [];
  const pts = [WAYPOINTS[0], ...WAYPOINTS, WAYPOINTS[WAYPOINTS.length - 1]];
  for (let i = 1; i < pts.length - 2; i++) {
    const [p0, p1, p2, p3] = [pts[i - 1], pts[i], pts[i + 1], pts[i + 2]];
    for (let j = 0; j < 200; j++) {
      const t = j / 200, t2 = t * t, t3 = t2 * t;
      dense.push([0, 1].map((d) => 0.5 * (2 * p1[d] + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)));
    }
  }
  dense.push(WAYPOINTS[WAYPOINTS.length - 1]);
  const denseS = [0];
  for (let i = 1; i < dense.length; i++) denseS.push(denseS[i - 1] + Math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]));
  const total = denseS[denseS.length - 1];
  function pathAt(s) {
    const target = s * total;
    let lo = 0, hi = denseS.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (denseS[mid] <= target) lo = mid; else hi = mid; }
    const w = (target - denseS[lo]) / Math.max(denseS[hi] - denseS[lo], 1e-12);
    return [lerp(dense[lo][0], dense[hi][0], w), lerp(dense[lo][1], dense[hi][1], w)];
  }

  // Time-indexed demonstration under a speed profile.
  function demonstration(timing) {
    const v = TIMINGS[timing], F = 2000, cum = [0];
    for (let i = 1; i <= F; i++) cum.push(cum[i - 1] + v((i - 0.5) / F));
    const s = [];
    for (let t = 0; t < T; t++) {
      const f = (t / (T - 1)) * F, i = Math.floor(f);
      s.push((i >= F ? cum[F] : lerp(cum[i], cum[i + 1], f - i)) / cum[F]);
    }
    return { s, q: s.map(pathAt) };
  }

  // Clamped cubic B-spline basis with uniform interior knots.
  function knots(M) {
    const k = [0, 0, 0, 0];
    for (let j = 1; j <= M - 4; j++) k.push(j / (M - 3));
    return k.concat([1, 1, 1, 1]);
  }
  function basis(M, u) {
    const k = knots(M), p = 3;
    if (u >= 1) { const b = new Array(M).fill(0); b[M - 1] = 1; return b; }
    let N = [];
    for (let i = 0; i < k.length - 1; i++) N.push(k[i] <= u && u < k[i + 1] ? 1 : 0);
    for (let d = 1; d <= p; d++) {
      const next = [];
      for (let i = 0; i < k.length - 1 - d; i++) {
        const a = k[i + d] - k[i] > 0 ? ((u - k[i]) / (k[i + d] - k[i])) * N[i] : 0;
        const b = k[i + d + 1] - k[i + 1] > 0 ? ((k[i + d + 1] - u) / (k[i + d + 1] - k[i + 1])) * N[i + 1] : 0;
        next.push(a + b);
      }
      N = next;
    }
    return N.slice(0, M);
  }
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let piv = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
      [M[c], M[piv]] = [M[piv], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }

  // Sketch of the remaining path q[t0:], relative to q[t0].
  function sketch(q, t0, M) {
    const rel = q.slice(t0).map((p) => [p[0] - q[t0][0], p[1] - q[t0][1]]);
    const eps = 1e-9, kept = [rel[0]], cum = [0];
    for (let i = 1; i < rel.length; i++) {
      const d = Math.hypot(rel[i][0] - kept[kept.length - 1][0], rel[i][1] - kept[kept.length - 1][1]);
      if (d > eps) { kept.push(rel[i]); cum.push(cum[cum.length - 1] + d); }
    }
    const L = cum[cum.length - 1];
    const end = rel[rel.length - 1];
    if (L < eps) return null;
    const targets = [];
    for (let n = 0; n < N_PHASE; n++) {
      const s = (n / (N_PHASE - 1)) * L;
      let j = 1;
      while (j < cum.length - 1 && cum[j] < s) j++;
      const w = (s - cum[j - 1]) / Math.max(cum[j] - cum[j - 1], eps);
      targets.push([lerp(kept[j - 1][0], kept[j][0], w), lerp(kept[j - 1][1], kept[j][1], w)]);
    }
    targets[0] = [0, 0];
    targets[N_PHASE - 1] = end.slice();
    const B = targets.map((_, n) => basis(M, n / (N_PHASE - 1)));
    const inner = M - 2;
    const G = Array.from({ length: inner }, (_, i) => Array.from({ length: inner }, (_, j) => B.reduce((acc, row) => acc + row[i + 1] * row[j + 1], 0)));
    const ctrl = [[0, 0]];
    const coords = [0, 1].map((d) => solve(G, Array.from({ length: inner }, (_, i) => B.reduce((acc, row, n) => acc + row[i + 1] * (targets[n][d] - row[M - 1] * end[d]), 0))));
    for (let i = 0; i < inner; i++) ctrl.push([coords[0][i], coords[1][i]]);
    ctrl.push(end.slice());
    const decode = (u) => basis(M, u).reduce((acc, b, m) => [acc[0] + b * ctrl[m][0], acc[1] + b * ctrl[m][1]], [0, 0]);
    let err = 0;
    B.forEach((_, n) => { const p = decode(n / (N_PHASE - 1)); err += (p[0] - targets[n][0]) ** 2 + (p[1] - targets[n][1]) ** 2; });
    const k = knots(M);
    const greville = ctrl.map((_, m) => (k[m + 1] + k[m + 2] + k[m + 3]) / 3);
    return { ctrl, decode, rmse: Math.sqrt(err / (2 * N_PHASE)), greville };
  }

  // Drawing helpers.
  const PV = { x0: 26, x1: 494, y0: 354, y1: 26 };
  const px = (p) => [lerp(PV.x0, PV.x1, p[0]), lerp(PV.y0, PV.y1, p[1])];
  function polyline(points, attrs, parent) {
    return el('polyline', Object.assign({ points: points.map((p) => p.join(',')).join(' '), fill: 'none' }, attrs), parent);
  }

  const state = { timing: 'constant', t0: 0, M: 8, playing: null };
  let demo = demonstration(state.timing);

  function drawPath(sk) {
    pathSvg.replaceChildren();
    for (let g = 0; g <= 4; g++) {
      const a = px([g / 4, 0]), b = px([g / 4, 1]), c = px([0, g / 4]), d = px([1, g / 4]);
      el('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: '#f1efef' }, pathSvg);
      el('line', { x1: c[0], y1: c[1], x2: d[0], y2: d[1], stroke: '#f1efef' }, pathSvg);
    }
    polyline(dense.map(px), { stroke: '#d3d6da', 'stroke-width': 3, 'stroke-linecap': 'round' }, pathSvg);
    demo.q.forEach((p, t) => { const c = px(p); el('circle', { cx: c[0], cy: c[1], r: t < state.t0 ? 1.8 : 2.4, fill: t < state.t0 ? '#d0d3d7' : '#9aa0a6' }, pathSvg); });
    const q0 = demo.q[state.t0];
    if (sk) {
      const K = 120;
      let prev = null;
      for (let i = 0; i <= K; i++) {
        const d = sk.decode(i / K), cur = px([q0[0] + d[0], q0[1] + d[1]]);
        if (prev) el('line', { x1: prev[0], y1: prev[1], x2: cur[0], y2: cur[1], stroke: phaseColor(i / K), 'stroke-width': 6, 'stroke-linecap': 'round' }, pathSvg);
        prev = cur;
      }
      const cps = sk.ctrl.map((c) => px([q0[0] + c[0], q0[1] + c[1]]));
      polyline(cps, { stroke: '#a3a7ac', 'stroke-width': 1.2, 'stroke-dasharray': '4 4' }, pathSvg);
      cps.forEach((c, m) => {
        if (m === 0) return;
        el('rect', { x: c[0] - 5.5, y: c[1] - 5.5, width: 11, height: 11, fill: phaseColor(m / (cps.length - 1)), stroke: '#fff', 'stroke-width': 2 }, pathSvg);
      });
    }
    for (let h = 1; h <= H; h++) {
      const p = demo.q[Math.min(state.t0 + h, T - 1)], c = px(p);
      el('circle', { cx: c[0], cy: c[1], r: 5.2, fill: '#b06a3c', stroke: '#fff', 'stroke-width': 1.5 }, pathSvg);
    }
    const c0 = px(q0);
    el('circle', { cx: c0[0], cy: c0[1], r: 7.5, fill: '#fff', stroke: '#232323', 'stroke-width': 3.5 }, pathSvg);
  }

  function axes(svg, xLabel, xMax) {
    svg.replaceChildren();
    const box = { x0: 34, x1: 346, y0: 124, y1: 12 };
    el('line', { x1: box.x0, y1: box.y0, x2: box.x1, y2: box.y0, stroke: '#c9ccd0' }, svg);
    el('line', { x1: box.x0, y1: box.y0, x2: box.x0, y2: box.y1, stroke: '#c9ccd0' }, svg);
    const t = el('text', { x: box.x1, y: 143, 'text-anchor': 'end', 'font-size': 11, fill: '#8a9097', 'font-family': 'Source Sans 3, sans-serif' }, svg);
    t.textContent = xLabel;
    [0, xMax].forEach((v, i) => {
      const s = el('text', { x: i ? box.x1 : box.x0, y: 137, 'text-anchor': i ? 'end' : 'start', 'font-size': 10, fill: '#a0a5ab', 'font-family': 'Source Code Pro, monospace' }, svg);
      s.textContent = v;
    });
    return (x, y) => [lerp(box.x0, box.x1, x / xMax), lerp(box.y0, box.y1, y)];
  }
  const COORD = [{ name: 'x', color: '#2f3336' }, { name: 'y', color: '#8b98a8' }];

  function drawTime() {
    const map = axes(timeSvg, 'time step t', T - 1);
    COORD.forEach((c, d) => {
      polyline(demo.q.slice(0, state.t0 + 1).map((p, t) => map(t, p[d])), { stroke: '#e3e5e8', 'stroke-width': 1.5 }, timeSvg);
      const rem = demo.q.slice(state.t0).map((p, i) => map(state.t0 + i, p[d]));
      polyline(rem, { stroke: c.color, 'stroke-width': 1.6 }, timeSvg);
      rem.forEach((p) => el('circle', { cx: p[0], cy: p[1], r: 1.8, fill: c.color }, timeSvg));
      const last = rem[rem.length - 1];
      const lbl = el('text', { x: last[0] - 4, y: last[1] - 5, 'text-anchor': 'end', 'font-size': 11, 'font-style': 'italic', fill: c.color }, timeSvg);
      lbl.textContent = c.name;
    });
    const a = map(state.t0, 0), b = map(state.t0, 1);
    el('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: '#232323', 'stroke-dasharray': '3 3' }, timeSvg);
  }

  function drawPhase(sk) {
    const map = axes(phaseSvg, 'phase φ', 1);
    if (!sk) return;
    const q0 = demo.q[state.t0];
    COORD.forEach((c, d) => {
      const curve = [];
      for (let i = 0; i <= 100; i++) curve.push(map(i / 100, q0[d] + sk.decode(i / 100)[d]));
      polyline(curve, { stroke: c.color, 'stroke-width': 2 }, phaseSvg);
      sk.ctrl.forEach((cp, m) => {
        const p = map(sk.greville[m], q0[d] + cp[d]);
        el('rect', { x: p[0] - 3.5, y: p[1] - 3.5, width: 7, height: 7, fill: m === 0 ? '#fff' : phaseColor(m / (sk.ctrl.length - 1)), stroke: c.color, 'stroke-width': 1 }, phaseSvg);
      });
      const lbl = el('text', { x: curve[curve.length - 1][0] - 4, y: curve[curve.length - 1][1] - 6, 'text-anchor': 'end', 'font-size': 11, 'font-style': 'italic', fill: c.color }, phaseSvg);
      lbl.textContent = c.name;
    });
  }

  function render() {
    const sk = sketch(demo.q, state.t0, state.M);
    drawPath(sk);
    drawTime();
    drawPhase(sk);
    root.querySelector('[data-role=step-value]').textContent = `t = ${state.t0}`;
    root.querySelector('[data-role=m-value]').textContent = state.M;
    status.textContent = sk
      ? `${state.M - 1} predicted coefficients · ${T - state.t0} remaining steps · fit RMSE ${(sk.rmse * 100).toFixed(2)}% of width`
      : 'remaining path has zero length: sketch = 0';
  }

  stepInput.max = String(T - 1 - H);
  stepInput.addEventListener('input', () => { state.t0 = +stepInput.value; render(); });
  mInput.addEventListener('input', () => { state.M = +mInput.value; render(); });
  root.querySelectorAll('[data-timing]').forEach((btn) => {
    btn.addEventListener('click', () => {
      root.querySelectorAll('[data-timing]').forEach((b) => b.classList.toggle('is-active', b === btn));
      // Keep the current position on the path fixed when re-timing.
      const s0 = demo.s[state.t0];
      state.timing = btn.dataset.timing;
      demo = demonstration(state.timing);
      let best = 0;
      demo.s.forEach((s, t) => { if (t <= T - 1 - H && Math.abs(s - s0) < Math.abs(demo.s[best] - s0)) best = t; });
      state.t0 = best;
      stepInput.value = best;
      render();
    });
  });
  playBtn.addEventListener('click', () => {
    if (state.playing) {
      clearInterval(state.playing);
      state.playing = null;
      playBtn.textContent = 'Play';
      return;
    }
    playBtn.textContent = 'Pause';
    state.playing = setInterval(() => {
      state.t0 = state.t0 >= T - 1 - H ? 0 : state.t0 + 1;
      stepInput.value = state.t0;
      render();
    }, 160);
  });
  render();
})();
