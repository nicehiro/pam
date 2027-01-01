// Recorded PAM-DP predictions drawn over real-robot videos. Geometry comes from
// assets/data/<name>.json in source pixels: per replanning step k, the projected
// sketch path (s), control points (c) and action chunk (a) of each arm, plus the
// recorded denoising states (d) and schedule when available.
(function () {
  'use strict';

  const STOPS = [[214, 233, 223], [163, 203, 184], [101, 158, 137], [47, 107, 82], [23, 61, 44]];
  const ACTION = 'rgb(218,147,105)';
  const ARMS = ['L', 'R'];
  const cache = {};

  function phaseColor(p) {
    const x = Math.min(Math.max(p, 0), 1) * 4, j = Math.min(Math.floor(x), 3), w = x - j;
    return `rgb(${STOPS[j].map((c, i) => Math.round(c * (1 - w) + STOPS[j + 1][i] * w)).join(',')})`;
  }
  function points(flat) {
    const out = [];
    for (let i = 0; i < flat.length; i += 2) out.push(flat[i] === null ? null : [flat[i], flat[i + 1]]);
    return out;
  }
  function loadData(name) {
    cache[name] = cache[name] || fetch(`assets/data/${name}.json`).then((r) => r.json());
    return cache[name];
  }

  function drawSketch(ctx, flat, alpha) {
    const p = points(flat);
    ctx.globalAlpha = alpha;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 17;
    ctx.beginPath();
    p.forEach((q, i) => { if (!q) return; if (i && p[i - 1]) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.stroke();
    ctx.lineWidth = 11;
    for (let i = 1; i < p.length; i++) {
      if (!p[i] || !p[i - 1]) continue;
      ctx.strokeStyle = phaseColor(i / (p.length - 1));
      ctx.beginPath();
      ctx.moveTo(p[i - 1][0], p[i - 1][1]);
      ctx.lineTo(p[i][0], p[i][1]);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  function drawControls(ctx, flat, alpha) {
    const p = points(flat);
    ctx.globalAlpha = alpha;
    ctx.setLineDash([10, 12]);
    ctx.strokeStyle = 'rgb(155,155,155)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    p.forEach((q, i) => { if (!q) return; if (i && p[i - 1]) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.stroke();
    ctx.setLineDash([]);
    p.forEach((q, i) => {
      if (!q || i === 0) return;
      ctx.fillStyle = '#fff';
      ctx.fillRect(q[0] - 13, q[1] - 13, 26, 26);
      ctx.fillStyle = phaseColor(i / (p.length - 1));
      ctx.fillRect(q[0] - 10, q[1] - 10, 20, 20);
    });
    ctx.globalAlpha = 1;
  }
  function drawActions(ctx, flat, alpha) {
    ctx.globalAlpha = alpha;
    points(flat).forEach((q) => {
      if (!q) return;
      ctx.fillStyle = '#fff';
      ctx.beginPath(); ctx.arc(q[0], q[1], 14, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = ACTION;
      ctx.beginPath(); ctx.arc(q[0], q[1], 10.5, 0, 2 * Math.PI); ctx.fill();
    });
    ctx.globalAlpha = 1;
  }
  function drawCurrent(ctx, flat) {
    const q = points(flat)[0];
    if (!q) return;
    ctx.fillStyle = '#232323';
    ctx.beginPath(); ctx.arc(q[0], q[1], 15, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.beginPath(); ctx.arc(q[0], q[1], 10, 0, 2 * Math.PI); ctx.fill();
  }
  function drawTrail(ctx, flat, alpha) {
    const p = points(flat);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = 'rgb(47,107,82)';
    ctx.lineWidth = 7;
    ctx.lineCap = 'round';
    ctx.setLineDash([2, 14]);
    ctx.beginPath();
    p.forEach((q, i) => { if (!q) return; if (i && p[i - 1]) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  // Base player: a video with a canvas overlay synced to its frames.
  class OverlayPlayer {
    constructor(stage, video, data, layers) {
      this.stage = stage;
      this.video = video;
      this.data = data;
      this.layers = layers;
      this.denoising = null;          // {k, call}
      this.onStep = null;
      this.lastK = -1;
      this.canvas = document.createElement('canvas');
      this.canvas.className = 'overlay-canvas';
      stage.appendChild(this.canvas);
      stage.style.aspectRatio = `${data.size[0]} / ${data.size[1]}`;
      new ResizeObserver(() => this.draw()).observe(stage);
      ['seeked', 'pause', 'play', 'loadeddata'].forEach((e) => video.addEventListener(e, () => this.draw()));
      if ('requestVideoFrameCallback' in video) {
        const tick = () => { this.draw(); video.requestVideoFrameCallback(tick); };
        video.requestVideoFrameCallback(tick);
      } else {
        const tick = () => { if (!video.paused) this.draw(); requestAnimationFrame(tick); };
        requestAnimationFrame(tick);
      }
    }
    get steps() { return this.data.steps; }
    get hasDenoise() { return !!this.data.schedule && this.steps.some((s) => s.d); }
    canDenoise(k) { return !!this.data.schedule && !!this.steps[k].d; }
    // 'lead' while only the sketch is updated, 'joint' once both streams are.
    phase(call) {
      const c = this.data.schedule.calls;
      return call > 0 && c[call][1] === c[call - 1][1] && c[call][0] > c[call - 1][0] ? 'lead' : 'joint';
    }
    stepAt(t) {
      let lo = 0, hi = this.steps.length - 1;
      if (t < this.steps[0].t) return 0;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (this.steps[mid].t <= t + 1e-3) lo = mid; else hi = mid - 1; }
      return lo;
    }
    currentK() { return this.stepAt(this.video.currentTime); }
    seekStep(k) {
      k = Math.max(0, Math.min(this.steps.length - 1, k));
      this.video.currentTime = Math.min(this.steps[k].t + 0.02, (this.video.duration || 1e9) - 0.05);
      return k;
    }
    draw() {
      const c = this.canvas, dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth, h = c.clientHeight;
      if (!w) return;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      const ctx = c.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, c.width, c.height);
      const s = (w * dpr) / this.data.size[0];
      ctx.setTransform(s, 0, 0, s, 0, 0);
      const k = this.denoising ? this.denoising.k : this.currentK();
      const step = this.steps[k], L = this.layers;
      if (this.denoising) {
        const [si, ai] = this.data.schedule.calls[this.denoising.call];
        const ns = this.data.schedule.noise_s[si], na = this.data.schedule.noise_a[ai];
        ARMS.forEach((arm) => {
          if (L.sketch) drawSketch(ctx, step.d[arm].s[si], 1 - 0.55 * ns);
          if (L.controls) drawControls(ctx, step.d[arm].c[si], 1 - 0.55 * ns);
        });
        ARMS.forEach((arm) => {
          if (L.actions) drawActions(ctx, step.d[arm].a[ai], 1 - 0.55 * na);
          drawCurrent(ctx, step[arm].s);
        });
      } else {
        if (L.trail) {
          for (let j = 3; j >= 1; j--) {
            if (k - j < 0) continue;
            ARMS.forEach((arm) => drawTrail(ctx, this.steps[k - j][arm].s, 0.75 - 0.2 * j));
          }
        }
        ARMS.forEach((arm) => {
          if (L.sketch) drawSketch(ctx, step[arm].s, 1);
          if (L.controls) drawControls(ctx, step[arm].c, 1);
        });
        ARMS.forEach((arm) => {
          if (L.actions) drawActions(ctx, step[arm].a, 1);
          if (L.sketch || L.actions) drawCurrent(ctx, step[arm].s);
        });
      }
      if (k !== this.lastK || this.denoising) {
        const prev = this.lastK;
        this.lastK = k;
        if (this.onStep) this.onStep(k, prev);
      }
    }
    // Replay the recorded denoising of step k; resolves when done or cancelled.
    denoise(k, ms) {
      this.cancelDenoise();
      if (!this.canDenoise(k)) return Promise.resolve(true);
      const n = this.data.schedule.calls.length - 1;
      return new Promise((resolve) => {
        const t0 = performance.now();
        const token = { cancelled: false, resolve };
        this.denoiseToken = token;
        const frame = (now) => {
          if (token.cancelled) return;
          const call = Math.min(n, Math.max(0, Math.floor(((now - t0) / ms) * (n + 1))));
          this.denoising = { k, call };
          this.draw();
          if (call < n) requestAnimationFrame(frame);
          else setTimeout(() => { if (!token.cancelled) { this.denoising = null; this.draw(); resolve(true); } }, 250);
        };
        requestAnimationFrame(frame);
      });
    }
    cancelDenoise() {
      if (this.denoiseToken) { this.denoiseToken.cancelled = true; this.denoiseToken.resolve(false); this.denoiseToken = null; }
      if (this.denoising) { this.denoising = null; this.draw(); }
    }
  }

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function button(label, cls, onClick) {
    const b = el('button', cls, label);
    b.type = 'button';
    b.addEventListener('click', onClick);
    return b;
  }
  function group(labels, initial, onSelect) {
    const g = el('div', 'btn-group');
    const bs = labels.map((l, i) => button(l, 'tab-btn' + (i === initial ? ' is-active' : ''), () => {
      bs.forEach((x) => x.classList.toggle('is-active', x === bs[i]));
      onSelect(i);
    }));
    g.append(...bs);
    return g;
  }
  function makeStage(poster) {
    const stage = el('div', 'overlay-stage');
    const video = el('video');
    Object.assign(video, { muted: true, playsInline: true, preload: 'none', poster });
    const badge = el('div', 'player-badge');
    const progress = el('div', 'player-progress');
    const fill = el('span');
    progress.appendChild(fill);
    stage.append(video, badge, progress);
    video.addEventListener('timeupdate', () => { fill.style.width = video.duration ? `${(100 * video.currentTime) / video.duration}%` : '0'; });
    progress.addEventListener('click', (ev) => {
      if (!video.duration) return;
      const r = progress.getBoundingClientRect();
      video.currentTime = ((ev.clientX - r.left) / r.width) * video.duration;
    });
    return { stage, video, badge, progress };
  }
  const visible = new IntersectionObserver((entries) => entries.forEach((e) => {
    const v = e.target;
    if (e.isIntersecting && v.dataset.autoplay === 'on') v.play().catch(() => {});
    if (!e.isIntersecting) v.pause();
  }), { threshold: 0.35 });

  // Rollout players: episode tabs, layer toggles, replanning steps, speed, denoising replay.
  document.querySelectorAll('.task-video').forEach((section) => {
    const task = section.dataset.task;
    const episodes = section.dataset.episodes.split(',');
    const layers = { sketch: true, controls: true, actions: true, trail: false };
    const controls = section.querySelector('.player-controls');
    const { stage, video, badge } = makeStage('');
    video.loop = true;
    video.dataset.autoplay = 'on';
    stage.tabIndex = 0;
    section.appendChild(stage);
    const tools = el('div', 'player-tools');
    section.appendChild(tools);
    let player = null, rate = 2, loadId = 0;

    const layerBar = el('div', 'chip-row');
    [['sketch', 'Sketch'], ['controls', 'Control points'], ['actions', 'Action chunk'], ['trail', 'Previous sketches']].forEach(([key, label]) => {
      const chip = button(label, 'chip' + (layers[key] ? ' is-on' : ''), () => {
        layers[key] = !layers[key];
        chip.classList.toggle('is-on', layers[key]);
        if (player) player.draw();
      });
      chip.setAttribute('aria-pressed', layers[key]);
      layerBar.appendChild(chip);
    });
    const stepBar = el('div', 'step-row');
    const prev = button('‹ Prev replan', 'demo-btn small', () => step(-1));
    const next = button('Next replan ›', 'demo-btn small', () => step(1));
    const dn = button('Replay denoising', 'demo-btn small', () => {
      if (!player) return;
      video.pause();
      player.denoise(player.currentK(), 1800);
    });
    stepBar.append(prev, next, dn);
    tools.append(layerBar, stepBar);

    function step(d) {
      if (!player) return;
      video.pause();
      player.cancelDenoise();
      player.seekStep(player.currentK() + d);
    }
    stage.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); step(e.key === 'ArrowLeft' ? -1 : 1); }
      if (e.key === ' ') { e.preventDefault(); video.paused ? video.play() : video.pause(); }
    });
    video.addEventListener('click', () => { if (player) player.cancelDenoise(); video.paused ? video.play().catch(() => {}) : video.pause(); });

    function updateBadge(k) {
      if (!player) return;
      const d = player.denoising;
      badge.textContent = d
        ? `Replan ${d.k + 1} · denoising call ${d.call}/${player.data.schedule.calls.length - 1}`
        : `Replan ${k + 1}/${player.steps.length} · ${rate === 1 ? '1× real time' : `${rate}×`}`;
    }
    function load(i) {
      const name = `${task}_${episodes[i]}`, id = ++loadId;
      const wasPlaying = !video.paused;
      video.poster = `assets/posters/${name}.jpg`;
      video.src = `assets/videos/${name}.mp4`;
      video.playbackRate = video.defaultPlaybackRate = rate;
      loadData(name).then((data) => {
        if (id !== loadId) return;
        if (player) { player.cancelDenoise(); player.data = data; player.lastK = -1; player.draw(); }
        else {
          player = new OverlayPlayer(stage, video, data, layers);
          player.onStep = (k) => updateBadge(k);
        }
        dn.hidden = !player.hasDenoise;
        updateBadge(player.currentK());
        if (wasPlaying) video.play().catch(() => {});
      });
    }
    if (episodes.length > 1) controls.appendChild(group(episodes.map((_, i) => `Episode ${i + 1}`), 0, load));
    controls.appendChild(group(['1×', '2×', '4×'], 1, (i) => {
      rate = [1, 2, 4][i];
      video.playbackRate = video.defaultPlaybackRate = rate;
      if (player) updateBadge(player.currentK());
    }));
    load(0);
    visible.observe(video);
  });

  // Teaser: recorded denoising replayed at chapter moments (or every replan).
  const teaser = document.getElementById('teaser');
  if (teaser) {
    const name = teaser.dataset.name;
    const { stage, video, badge, progress } = makeStage(`assets/posters/${name}.jpg`);
    video.src = `assets/videos/${name}.mp4`;
    video.preload = 'auto';
    video.dataset.autoplay = 'on';
    teaser.querySelector('.teaser-stage').appendChild(stage);
    const caption = teaser.querySelector('[data-role=chapter-caption]');
    const chapterButtons = Array.from(teaser.querySelectorAll('[data-chapter]'));
    const bands = { s: teaser.querySelector('[data-band=s]'), a: teaser.querySelector('[data-band=a]') };
    const playBtn = teaser.querySelector('[data-role=play]');
    const layers = { sketch: true, controls: true, actions: true, trail: true };
    let mode = 'chapters', player = null, busy = false;

    loadData(name).then((data) => {
      player = new OverlayPlayer(stage, video, data, layers);
      const sched = data.schedule, n = sched.calls.length - 1;
      const cells = {};
      ['s', 'a'].forEach((key) => {
        cells[key] = sched.calls.map((c) => {
          const cell = el('span', 'band-cell');
          cell.style.setProperty('--noise', key === 's' ? sched.noise_s[c[0]] : sched.noise_a[c[1]]);
          bands[key].appendChild(cell);
          return cell;
        });
      });
      // Bracket over the calls in which only the sketch is updated.
      const lead = sched.calls.findIndex((c) => c[1] > 0) - 1;
      const K = sched.noise_s.length - 1, g = (a, b) => (b ? g(b, a % b) : a);
      const leadMark = el('span', 'lead-mark');
      leadMark.appendChild(el('span', 'lead-label', `sketch lead η = ${lead / g(lead, K)}/${K / g(lead, K)}`));
      leadMark.style.width = `calc(${(100 * (lead + 1)) / (n + 1)}% - 2px)`;
      bands.s.parentElement.querySelector('.band-lead').appendChild(leadMark);
      data.chapters.forEach((k, i) => {
        const tick = el('span', 'tick is-chapter', `t${i + 1}`);
        tick.style.left = `${(100 * data.steps[k].t) / (data.frames / data.fps)}%`;
        progress.appendChild(tick);
      });
      function showCall(call) {
        ['s', 'a'].forEach((key) => cells[key].forEach((c, i) => {
          c.classList.toggle('is-current', i === call);
          c.classList.toggle('is-done', i <= call);
        }));
      }
      function chapterOf(k) {
        let idx = -1;
        data.chapters.forEach((c, i) => { if (k >= c) idx = i; });
        return idx;
      }
      player.onStep = (k, prev) => {
        const d = player.denoising;
        showCall(d ? d.call : n);
        badge.textContent = d
          ? `Call ${d.call}/${n} · ${player.phase(d.call) === 'lead' ? 'sketch leads' : 'sketch + actions'}`
          : `t = ${video.currentTime.toFixed(1)} s · replan ${k + 1}/${data.steps.length}`;
        leadMark.classList.toggle('is-active', !!d && player.phase(d.call) === 'lead');
        const ch = chapterOf(d ? d.k : k);
        chapterButtons.forEach((b, i) => b.classList.toggle('is-active', i === ch));
        caption.innerHTML = ch >= 0 ? chapterButtons[ch].dataset.caption : caption.dataset.default;
        if (d || busy || video.paused || k === prev || prev < 0 || k !== prev + 1) return;
        if (mode === 'every' || (mode === 'chapters' && data.chapters.includes(k))) run(k, mode === 'every' ? 650 : 2600);
      };
      async function run(k, ms) {
        busy = true;
        video.pause();
        const done = await player.denoise(k, ms);
        busy = false;
        if (done && playBtn.dataset.state === 'playing') video.play().catch(() => {});
      }
      chapterButtons.forEach((b, i) => b.addEventListener('click', () => {
        player.cancelDenoise();
        busy = false;
        video.pause();
        const k = player.seekStep(data.chapters[i]);
        video.addEventListener('seeked', () => run(k, 2600), { once: true });
      }));
      teaser.querySelector('[data-role=mode]').append(group(['At t₁, t₂, t₃', 'Every replan', 'Off'], 0, (i) => {
        mode = ['chapters', 'every', 'off'][i];
      }));
    });

    function setPlaying(on) {
      playBtn.dataset.state = on ? 'playing' : 'paused';
      playBtn.textContent = on ? 'Pause' : 'Play';
      video.dataset.autoplay = on ? 'on' : 'off';
    }
    playBtn.addEventListener('click', () => {
      const on = playBtn.dataset.state !== 'playing';
      setPlaying(on);
      if (on) { if (player) player.cancelDenoise(); busy = false; video.play().catch(() => {}); } else { video.pause(); }
    });
    video.addEventListener('click', () => playBtn.click());
    video.addEventListener('ended', () => { video.currentTime = 0; if (playBtn.dataset.state === 'playing') video.play().catch(() => {}); });
    setPlaying(true);
    visible.observe(video);
  }
})();
