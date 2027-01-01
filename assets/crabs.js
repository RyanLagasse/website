// Release the crabs. Click the crab in the header; crabs burst out, fall, and wander.
// Once they're out: send a wave, drop a little nuke, try the other toys, or clear them.
(() => {
  const btn = document.querySelector('.crab-btn');
  if (!btn) return;
  const base = btn.dataset.crabs;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const clamp01 = (t) => (t < 0 ? 0 : t > 1 ? 1 : t);
  const lerp = (a, b, t) => a + (b - a) * t;
  const rnd = (a, b) => a + Math.random() * (b - a);

  // [file, display px, visible top, visible bottom (fractions of the box), spawn weight]. Just the computer crab.
  const SPRITES = [
    ['code.gif',          62, 0.388, 1.000, 34],
  ];
  const total = SPRITES.reduce((s, p) => s + p[4], 0);
  const pick = () => { let r = Math.random() * total; for (const p of SPRITES) { r -= p[4]; if (r <= 0) return p; } return SPRITES[0]; };

  const G = 0.55;
  // fewer, smaller crabs on narrow screens so the pile doesn't bury the page
  const budget = () => { const w = innerWidth; return { batch: reduced ? 6 : Math.round(Math.min(16, Math.max(6, w / 80))), max: Math.round(Math.max(30, Math.min(140, w / 9))), scale: w < 600 ? 0.72 : 1 }; };

  const layer = document.createElement('div'); layer.className = 'crab-layer'; document.body.appendChild(layer);

  // effects canvas sits behind the crabs so they ride on the water.
  // the falling nuke is drawn on a low-res buffer and scaled up, so it matches the pixel crabs.
  const PS = 3;
  const fx = document.createElement('canvas'); fx.className = 'crab-fx'; fx.setAttribute('aria-hidden', 'true'); layer.appendChild(fx);
  const pix = document.createElement('canvas');
  let fctx, pctx, FW = 0, FH = 0;
  const fitFx = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2); FW = innerWidth; FH = innerHeight;
    fx.width = Math.round(FW * dpr); fx.height = Math.round(FH * dpr);
    fctx = fx.getContext('2d'); fctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    pix.width = Math.ceil(FW / PS); pix.height = Math.ceil(FH / PS); pctx = pix.getContext('2d');
  };
  fitFx(); addEventListener('resize', fitFx);

  // tool stack, bottom right, only while crabs are out
  const tools = document.createElement('div'); tools.className = 'crab-tools'; tools.hidden = true;
  const tool = (label, title) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'crab-tool'; b.textContent = label; b.title = title; tools.appendChild(b); return b; };
  const waveBtn = tool('wave', 'send a wave');
  const boomBtn = tool('kaboom', 'drop a little nuke');
  const clear = tool('clear crabs', 'remove all crabs');
  document.body.appendChild(tools);

  const crabs = [];
  const nukes = [], booms = [], bits = [];
  let running = false;
  const start = () => { if (!running) { running = true; requestAnimationFrame(tick); } };

  const spawn = () => {
    const r = btn.getBoundingClientRect();
    const ox = r.left + r.width / 2, oy = r.top + r.height / 2;
    const { batch, max, scale } = budget();
    for (let i = 0; i < batch; i++) {
      const [file, px, top, bot] = pick();
      const s = px * scale * (0.75 + Math.random() * 0.5);
      const el = new Image(); el.src = base + file; el.alt = ''; el.draggable = false;
      el.style.width = el.style.height = s + 'px';
      layer.appendChild(el);
      const c = {
        el, s, top, bot,
        x: ox - s / 2, y: oy - s * (top + bot) / 2,
        vx: (Math.random() - 0.5) * (reduced ? 3 : 14),
        vy: reduced ? 0 : -(6 + Math.random() * 9),
        dir: Math.random() < 0.5 ? -1 : 1,
        speed: 0.3 + Math.random() * 1.1,
        grounded: false, held: false, idle: 0, wet: 0, rot: 0, vr: 0,
      };
      grab(c);
      crabs.push(c);
    }
    while (crabs.length > max) { const old = crabs.shift(); old.el.remove(); if (old.bubble) old.bubble.remove(); }
    update();
    arm();
    start();
  };

  // drag and fling
  const grab = (c) => {
    let lastX = 0, lastY = 0, offX = 0, offY = 0, lastT = 0;
    c.el.addEventListener('pointerdown', (e) => {
      e.preventDefault(); c.held = true; c.el.classList.add('held'); c.el.setPointerCapture(e.pointerId);
      offX = e.clientX - c.x; offY = e.clientY - c.y; lastX = e.clientX; lastY = e.clientY; c.vx = c.vy = 0;
    });
    c.el.addEventListener('pointermove', (e) => {
      if (!c.held) return;
      c.vx = (e.clientX - lastX) * 0.9; c.vy = (e.clientY - lastY) * 0.9; lastX = e.clientX; lastY = e.clientY; lastT = performance.now();
      c.x = e.clientX - offX; c.y = e.clientY - offY;
    });
    const drop = () => {
      if (!c.held) return; c.held = false; c.grounded = false; c.el.classList.remove('held');
      if (performance.now() - lastT > 80) c.vx = c.vy = 0;   // paused before letting go: a drop, not a throw
      if (Math.hypot(c.vx, c.vy) > 7) { yippee(c); c.vr = c.vx * 0.012; }   // a real throw, not a gentle drop
    };
    c.el.addEventListener('pointerup', drop); c.el.addEventListener('pointercancel', drop);
  };

  // speech bubble that rides along with a thrown crab
  const yippee = (c, say = 'yippeeee!') => {
    if (c.bubble) c.bubble.remove();
    const b = document.createElement('div'); b.className = 'crab-bubble'; b.textContent = say;
    layer.appendChild(b); c.bubble = b; c.bubbleUntil = 0;   // 0 = still airborne; timer starts on landing
    requestAnimationFrame(() => b.classList.add('on'));
  };
  const dropBubble = (c) => {
    const b = c.bubble; if (!b) return; c.bubble = null;
    b.classList.remove('on'); setTimeout(() => b.remove(), 250);
  };
  // lots of crabs get launched at once; only some of them shout, or it's bubble soup
  const maybeYippee = (c, odds) => { if (Math.random() < odds) yippee(c); };
  /* ================= the wave =================
     A real (small) water simulation lives in wave.js, fetched the first time someone asks for a wave.
     Here the crabs just ask it, at their own position, whether they're wet and where the water is going. */
  // the koi pond idles at a lower frame rate while there's a wave or a weapon going, so those get the machine
  let calm = false;
  const calmPond = (on) => { if (on === calm) return; calm = on; const f = document.querySelector('.pond-hero iframe'); if (f && f.contentWindow) f.contentWindow.postMessage({ pondCalm: on }, '*'); };
  let lastTick = 0;
  let sea = null, seaLoading = false, seaDir = -1;
  const sendWave = () => {
    const go = () => { seaDir = -seaDir; sea.send(seaDir); calmPond(true); start(); };   // alternate sides so the pile doesn't end up against one wall
    if (sea) return go();
    if (seaLoading) return; seaLoading = true;
    const el = document.createElement('script'); el.src = base + '../wave.js';
    el.onload = () => { sea = window.CrabWave && CrabWave.create(layer); if (sea) go(); else waveBtn.hidden = true; };
    el.onerror = () => { seaLoading = false; el.remove(); };
    document.head.appendChild(el);
  };
  const swim = (c, H) => {
    const mid = c.y + c.s * (c.top + c.bot) / 2, cx = c.x + c.s / 2, low = sea.at(cx, Math.min(H - 2, mid + c.s * 0.22)), w = sea.at(cx, mid) || low;
    if (!w) { if (c.wet > 0) c.wet--; return; }
    const ux = w.vx / 60, uy = w.vy / 60, rush = Math.hypot(ux - c.vx, uy - c.vy), k = 0.10 + 0.16 * w.full;
    if (!c.wet && rush > 7) { maybeYippee(c, 0.3); c.vr += clampv(ux * 0.03, -0.4, 0.4); }   // swept off its feet
    c.wet = 20; c.grounded = false; c.idle = 0;
    c.vx += (ux - c.vx) * k; c.vy += (uy - c.vy) * k;
    c.vy -= G * (low && sea.at(cx, mid - c.s * 0.1) ? 1.35 : 0.9);   // crabs float
    c.vr = c.vr * 0.93 + clampv((ux - c.vx) * 0.004, -0.05, 0.05) + (rush > 5 ? rnd(-0.03, 0.03) : 0);
    if (rush < 2.5) c.rot *= 0.93;                                   // right themselves once it calms down
  };
  const clampv = (v, a, b) => (v < a ? a : v > b ? b : v);

  // rattle the page. Never move <body> itself: that drags every fixed thing (crabs, buttons, water) out of place.
  const shake = (px, ms) => {
    if (reduced) return;
    const jolt = [0, 1, 2, 3, 4, 5].map(i => ({ transform: i === 5 ? 'none' : `translate(${rnd(-px, px)}px,${rnd(-px, px)}px)` }));
    for (const el of document.body.children) if (el === layer || (el !== tools && getComputedStyle(el).position !== 'fixed')) el.animate(jolt, { duration: ms, easing: 'ease-out' });
  };

  /* ================= kaboom: a little nuke ================= */
  const NUKE = [   // nose points down; drawn on the low-res buffer
    'kk..k..kk',
    'kfk.k.kfk',
    'kffkkkffk',
    '.kkbbbkk.',
    '..kbbbk..',
    '.kbbhbbk.',
    'kbbhbbbbk',
    'kyyyyyyyk',
    'kbbkykbbk',
    'kbhbbbbbk',
    'kbbbbbbbk',
    '.kbbbbbk.',
    '..kbbbk..',
    '...kkk...',
  ];
  const NUKE_COL = { k: '#2a2622', f: '#4a5535', b: '#6b7a4a', h: '#95a56b', y: '#f2c230' };
  const dropNuke = () => {
    let x = FW / 2;
    if (crabs.length) { const c = crabs[(Math.random() * crabs.length) | 0]; x = c.x + c.s / 2; }
    x = Math.max(60, Math.min(FW - 60, x + rnd(-60, 60)));
    nukes.push({ x, y: -50, vy: 1, t0: performance.now() });
    start();
  };
  // the explosion: the old bomb's flash, ring, and debris, at double scale
  const BOOM_MS = 600;
  const detonate = (x) => {
    const now = performance.now(), y = FH - 10;
    booms.push({ x, y, t0: now });
    const palette = [css('--accent'), css('--ink'), '#f2b544', '#f7e2a0'];
    for (let i = 0; i < 96; i++) {
      const a = Math.random() * Math.PI * 2, sp = rnd(4, 16);
      bits.push({ x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 6, g: 0.35, s: rnd(3, 8), t0: now, life: rnd(700, 1400), c: palette[i % palette.length] });
    }
    const R = Math.max(340, FW * 0.4);
    for (const c of crabs) {
      if (c.held) continue;
      const cx = c.x + c.s / 2, cy = c.y + c.s * (c.top + c.bot) / 2;
      const dx = cx - x, dy = cy - y, d = Math.hypot(dx, dy) || 1;
      if (d > R) continue;
      const f = 1 - d / R;
      c.vx += (dx / d) * 28 * f + rnd(-2, 2);
      c.vy += (dy / d) * 18 * f - 16 * f - 2;
      c.vr += rnd(-0.5, 0.5) * f;
      c.grounded = false; c.idle = 0;
      if (f > 0.3) maybeYippee(c, 0.35);
    }
    shake(8, 400);
  };
  const drawBoom = (k, now) => {
    const p = Math.min(1, Math.max(0, (now - k.t0) / BOOM_MS));
    fctx.fillStyle = `rgba(255,214,130,${0.55 * (1 - p)})`; fctx.beginPath(); fctx.arc(k.x, k.y, 48 + 340 * p, 0, Math.PI * 2); fctx.fill();
    fctx.strokeStyle = css('--accent'); fctx.globalAlpha = 1 - p; fctx.lineWidth = 4;
    fctx.beginPath(); fctx.arc(k.x, k.y, 60 + 560 * p, 0, Math.PI * 2); fctx.stroke(); fctx.globalAlpha = 1;
  };
  const drawNuke = (n, now) => {
    const wob = Math.sin((now - n.t0) / 90) * 0.6;
    const ox = Math.round(n.x / PS - 4.5 + wob), oy = Math.round(n.y / PS - 7);
    NUKE.forEach((row, j) => { for (let i = 0; i < row.length; i++) { const ch = row[i]; if (ch === '.') continue; pctx.fillStyle = NUKE_COL[ch]; pctx.fillRect(ox + i, oy + j, 1, 1); } });
  };

  /* ---------- everything else in the toy box lives in weapons.js ---------- */
  let weapons = null, armed = false;
  const arm = () => {
    if (armed) return; armed = true;
    const el = document.createElement('script'); el.src = base + '../weapons.js';
    el.onload = () => {
      weapons = window.CrabWeapons({ crabs, bits, layer, yippee, start, rnd, clampv, G, PS, sea: () => sea, size: () => [innerWidth, innerHeight],
        tool: (label, title, fn) => { tool(label, title).addEventListener('click', fn); tools.appendChild(clear); } });
    };
    document.head.appendChild(el);
  };

  /* ---------- drawing all effects ---------- */
  const drawFx = (now) => {
    fctx.clearRect(0, 0, FW, FH);
    for (const k of booms) drawBoom(k, now);
    if (nukes.length || (weapons && (weapons.busy() || weapons.shrunk()))) {
      pctx.clearRect(0, 0, pix.width, pix.height);
      if (weapons) weapons.draw(pctx, now);
      for (const n of nukes) drawNuke(n, now);
      fctx.imageSmoothingEnabled = false;
      fctx.drawImage(pix, 0, 0, pix.width * PS, pix.height * PS);
    }
    for (const q of bits) {
      fctx.globalAlpha = Math.max(0, 1 - (now - q.t0) / q.life); fctx.fillStyle = q.c;
      fctx.fillRect(q.x - q.s / 2, q.y - q.s / 2, q.s, q.s);
    }
    fctx.globalAlpha = 1;
  };
  const fxBusy = () => (sea && sea.active) || nukes.length || booms.length || (weapons && weapons.busy()) || bits.length;

  const tick = () => {
    if (!crabs.length && !fxBusy()) { fctx.clearRect(0, 0, FW, FH); calmPond(false); running = false; return; }
    if (document.hidden) { requestAnimationFrame(tick); return; }
    const W = innerWidth, H = innerHeight, now = performance.now();

    if (!(sea && sea.active)) for (const c of crabs) c.wet = 0;
    if (sea && sea.active) { sea.step(Math.min(1 / 30, Math.max(1 / 120, (now - lastTick) / 1000))); sea.draw(); for (const c of crabs) if (!c.held && sea.active) swim(c, H); }
    for (let i = nukes.length - 1; i >= 0; i--) {
      const n = nukes[i]; n.vy += G * 0.7; n.y += n.vy;
      if (n.y + 20 >= H - 2) { nukes.splice(i, 1); detonate(n.x); }
    }
    if (weapons) weapons.step(now);
    calmPond(!!((sea && sea.active) || (weapons && weapons.busy())));
    for (let i = booms.length - 1; i >= 0; i--) if (now - booms[i].t0 > BOOM_MS) booms.splice(i, 1);
    for (let i = bits.length - 1; i >= 0; i--) {
      const q = bits[i]; q.vy += q.g; q.x += q.vx; q.y += q.vy; q.vx *= 0.99;
      if (now - q.t0 > q.life || q.y > H + 20) bits.splice(i, 1);
    }

    for (const c of crabs) {
      if (c.held) { c.rot *= 0.8; continue; }
      const floor = H - c.s * c.bot;           // y at which the crab's feet touch the bottom
      if (c.grounded) {
        // wander: sometimes idle, sometimes turn, sometimes hop
        if (c.idle > 0) { c.idle--; c.vx *= 0.8; }
        else {
          c.vx += (c.dir * c.speed - c.vx) * 0.08;
          if (Math.random() < 0.006) c.dir *= -1;
          if (Math.random() < 0.004) c.idle = 40 + (Math.random() * 120) | 0;
          if (!reduced && Math.random() < 0.0035) { c.vy = -(4 + Math.random() * 6); c.grounded = false; }
        }
        // settle back upright after a tumble
        c.vr = 0; c.rot = Math.atan2(Math.sin(c.rot), Math.cos(c.rot)) * 0.75;
      } else {
        c.vy += G; c.vx *= 0.995;
        c.rot += c.vr; c.vr *= 0.985;
      }
      c.x += c.vx; c.y += c.vy;
      if (c.y > floor) {
        c.y = floor;
        if (c.vy > 2.5) { c.vy *= -0.32; c.vx *= 0.7; } else { c.vy = 0; c.grounded = true; }
      }
      if (c.y < -c.s * c.top - 220) c.vy = Math.abs(c.vy) * 0.5;
      if (c.x < -c.s * 0.1) { c.x = -c.s * 0.1; c.vx = Math.abs(c.vx) * 0.6; c.dir = 1; }
      if (c.x > W - c.s * 0.9) { c.x = W - c.s * 0.9; c.vx = -Math.abs(c.vx) * 0.6; c.dir = -1; }
    }
    // crabs shove each other so they pile up instead of overlapping perfectly
    for (let i = 0; i < crabs.length; i++) for (let j = i + 1; j < crabs.length; j++) {
      const a = crabs[i], b = crabs[j];
      const ar = a.s * 0.3 * (a.small || 1), br = b.s * 0.3 * (b.small || 1);
      const ax = a.x + a.s / 2, ay = a.y + a.s * (a.top + a.bot) / 2, bx = b.x + b.s / 2, by = b.y + b.s * (b.top + b.bot) / 2;
      const dx = bx - ax, dy = by - ay, d = Math.hypot(dx, dy) || 0.01, min = ar + br;
      if (d < min) {
        const push = (min - d) * 0.25, nx = dx / d, ny = dy / d;
        if (!a.held) { a.x -= nx * push; a.y -= ny * push; }
        if (!b.held) { b.x += nx * push; b.y += ny * push; }
        // the one on top rests on the one below
        if (ny > 0.5 && !a.held && !a.wet) { a.vy = Math.min(a.vy, 0); a.grounded = true; }
        if (ny < -0.5 && !b.held && !b.wet) { b.vy = Math.min(b.vy, 0); b.grounded = true; }
      }
    }
    // a crab resting on nothing starts falling again
    for (const c of crabs) if (c.grounded && c.y < H - c.s * c.bot - 1 && Math.random() < 0.15) c.grounded = false;
    for (const c of crabs) {
      const face = (Math.abs(c.vx) > 0.15 ? Math.sign(c.vx) : c.dir) < 0 ? -1 : 1;
      const k = c.small || 1;   // a black hole shrinks them
      c.el.style.transform = `translate3d(${c.x}px, ${c.y}px, 0) rotate(${c.rot}rad) scale(${face * k}, ${k})`;
      if (c.bubble) {
        if (c.grounded && !c.bubbleUntil) c.bubbleUntil = now + 900;   // linger a moment after landing
        if (c.bubbleUntil && now > c.bubbleUntil) dropBubble(c);
        else {
          const bw = c.bubble.offsetWidth, bh = c.bubble.offsetHeight;
          const bx = Math.max(4, Math.min(W - bw - 4, c.x + c.s * 0.55 - bw * 0.25));
          const by = Math.max(4, c.y + c.s * c.top - bh - 6);
          c.bubble.style.transform = `translate3d(${bx}px, ${by}px, 0)`;
        }
      }
    }
    drawFx(now);
    lastTick = now;
    requestAnimationFrame(tick);
  };

  const update = () => { tools.hidden = !crabs.length; clear.textContent = `clear crabs · ${crabs.length}`; };
  const reset = () => { crabs.splice(0).forEach(c => { c.el.remove(); if (c.bubble) c.bubble.remove(); }); if (weapons) weapons.clear(); update(); };
  btn.addEventListener('click', spawn);
  waveBtn.addEventListener('click', sendWave);
  boomBtn.addEventListener('click', dropNuke);
  clear.addEventListener('click', reset);
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && crabs.length) reset(); });
  // a link ending in #crabs arrives with crabs already out
  if (location.hash === '#crabs') { spawn(); setTimeout(spawn, 350); setTimeout(spawn, 700); }
})();
