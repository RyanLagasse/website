// More ways to bother the crabs: a UFO and a black hole.
// Loaded by crabs.js the first time crabs come out. The crabs are invincible. They're having a great time.
window.CrabWeapons = (api) => {
  const { crabs, bits, layer, tool, yippee, start, rnd, clampv, G, PS } = api;
  const T2 = Math.PI * 2, oneOf = (a) => a[(Math.random() * a.length) | 0];
  const ufos = [], holes = [], all = [ufos, holes];
  let W = 0, H = 0, p = null;   // p: the low-res canvas, one unit = PS screen px

  const mid = (c) => [c.x + c.s / 2, c.y + c.s * (c.top + c.bot) / 2];
  const target = () => { const [w] = api.size(); return crabs.length ? mid(oneOf(crabs))[0] : w / 2; };
  const loft = (c) => { c.grounded = false; c.idle = 0; };
  const spark = (x, y, vx, vy, g, s, life, c) => bits.push({ x, y, vx, vy, g, s, t0: performance.now(), life, c });
  const box = (x, y, w, h, c) => { p.fillStyle = c; p.fillRect(Math.round(x), Math.round(y), w, h); };
  const ell = (cx, cy, rx, ry, c) => { p.fillStyle = c; for (let y = -Math.floor(ry); y <= ry; y++) { const w = Math.round(rx * Math.sqrt(Math.max(0, 1 - (y / ry) ** 2))); if (w > 0) p.fillRect(Math.round(cx) - w, Math.round(cy) + y, w * 2, 1); } };
  /* ---------- the UFO ---------- */
  const sendUfo = () => {
    if (ufos.length) return; const [w, h] = api.size(), x = clampv(target(), 90, w - 90);
    ufos.push({ x: x < w / 2 ? -80 : w + 80, y: h * 0.16, tx: x, to: x < w / 2 ? w * 0.8 : w * 0.2, state: 'in', t0: performance.now(), got: [], last: 0, beam: 0 }); start();
  };
  const stepUfo = (u, now) => {
    const t = now - u.t0, go = (x, k) => { u.x += clampv((x - u.x) * k, -14, 14); }, next = (s) => { u.state = s; u.t0 = now; };
    const was = u.x; u.y = H * 0.16 + Math.sin(now / 260) * 5;
    if (u.state === 'in') { go(u.tx, 0.07); if (Math.abs(u.x - u.tx) < 6 || t > 4000) next('suck'); }
    else if (u.state === 'suck') {
      u.beam = Math.min(1, u.beam + 0.05);
      if (now - u.last > 110 && u.got.length < 12) {
        const c = crabs.filter(c => !c.held && !u.got.includes(c) && Math.abs(mid(c)[0] - u.x) < 150).sort((a, b) => Math.abs(mid(a)[0] - u.x) - Math.abs(mid(b)[0] - u.x))[0];
        if (c) { u.got.push(c); u.last = now; if (Math.random() < 0.2) yippee(c, 'beam me up!'); }
      }
      if (t > 2600) next('carry');
    } else if (u.state === 'carry') { go(u.to, 0.035); if (Math.abs(u.x - u.to) < 12 || t > 5000) { for (const c of u.got) { c.vx = rnd(-5, 5); c.vy = rnd(-3, 2); c.vr = rnd(-0.2, 0.2); if (Math.random() < 0.35) yippee(c); } u.got = []; next('out'); } }
    else { u.beam = Math.max(0, u.beam - 0.08); if (t > 350) u.x += (u.to > W / 2 ? 1 : -1) * Math.min(22, (t - 350) / 30); if (u.x < -120 || u.x > W + 120) return false; }
    u.got = u.got.filter(c => crabs.includes(c) && !c.held);
    u.got.forEach((c, i) => {
      const a = now / 520 + i * 2.4, tx = u.x + Math.cos(a) * 46, ty = u.y + 95 + (i % 6) * Math.min(44, H * 0.05) + Math.sin(a * 1.3) * 12, [cx, cy] = mid(c);
      c.x += (tx - cx) * 0.09 + (u.x - was) * 0.91; c.y += clampv((ty - cy) * 0.07, -11, 11); c.vx = 0; c.vy = -G; c.vr = 0; c.rot += 0.045; c.wet = 1; loft(c);
    });
    return true;
  };
  const drawUfo = (u, now) => {
    const cx = u.x / PS, cy = u.y / PS, gy = H / PS;
    if (u.beam > 0) for (let y = Math.round(cy + 5); y < gy; y++) {
      const half = Math.round((7 + (y - cy) * 0.13) * u.beam), band = (y - Math.floor(now / 28)) % 9; p.fillStyle = (band + 9) % 9 < 2 ? 'rgba(190,255,190,.42)' : 'rgba(120,235,150,.17)'; p.fillRect(Math.round(cx) - half, y, half * 2, 1);
    }
    ell(cx, cy - 4, 9, 7, '#8fdcf0'); ell(cx - 3, cy - 6, 3, 2, '#e4fbff'); box(cx - 2, cy - 6, 4, 5, '#6fc46a'); box(cx - 2, cy - 5, 1, 2, '#10231a'); box(cx + 1, cy - 5, 1, 2, '#10231a');
    ell(cx, cy + 1, 24, 4.6, '#59636d'); ell(cx, cy, 24, 3.6, '#b9c6cf'); ell(cx, cy - 1, 19, 1.9, '#e6eef2');
    for (let i = -3; i <= 3; i++) box(cx + i * 6 - 1, cy + 1, 2, 2, (i + Math.floor(now / 130)) % 3 ? '#8a5a2a' : '#ffd75e');
  };

  /* ---------- the black hole ---------- */
  const HOLE = 4300;
  const openHole = () => { if (holes.length) return; const [w, h] = api.size(); holes.push({ x: clampv(target(), Math.min(w / 2, 210), Math.max(w / 2, w - 210)), y: h * 0.46, t0: performance.now() }); start(); };
  const stepHole = (k, now) => {
    const t = now - k.t0, on = Math.min(1, t / 700);
    if (t > HOLE) {   // it gets full, and gives them all back
      for (const c of crabs) { if (c.held) continue; const [cx, cy] = mid(c), d = Math.hypot(cx - k.x, cy - k.y); if (d > 340) continue; const a = Math.random() * T2, v = rnd(9, 20); c.vx = Math.cos(a) * v; c.vy = Math.sin(a) * v - 5; c.vr = rnd(-0.5, 0.5); loft(c); if (Math.random() < 0.3) yippee(c); }
      for (let i = 0; i < 70; i++) { const a = Math.random() * T2, v = rnd(3, 13); spark(k.x, k.y, Math.cos(a) * v, Math.sin(a) * v, 0.05, oneOf([3, 3, 6]), rnd(400, 900), oneOf(['#ffe9b8', '#ff9a4a', '#b18cff', '#7fd0ff'])); }
      return false;
    }
    for (const c of crabs) {
      if (c.held) continue; const [cx, cy] = mid(c), dx = k.x - cx, dy = k.y - cy, d = Math.hypot(dx, dy) || 1, nx = dx / d, ny = dy / d;
      const pull = on * (d > 46 ? 1.1 + 90 / (d + 50) : 0.1), turn = on * 0.5 * Math.min(1, 260 / d);
      c.vx = (c.vx + nx * pull - ny * turn) * 0.94; c.vy = (c.vy + ny * pull + nx * turn) * 0.94 - G * on; c.vr = 0.12; c.wet = 1; loft(c);
      c.small = clampv(d / 210, 0.25, 1);
    }
    if (Math.random() < 0.7) { const a = Math.random() * T2, r = rnd(90, 190); spark(k.x + Math.cos(a) * r, k.y + Math.sin(a) * r * 0.6, -Math.cos(a) * 4 - Math.sin(a) * 3, -Math.sin(a) * 3 + Math.cos(a) * 2, 0, 3, 480, oneOf(['#ff9a4a', '#b18cff', '#ffe9b8'])); }
    return true;
  };
  const drawHole = (k, now) => {
    const t = now - k.t0, r = 13 * Math.min(1, t / 600) * (t > HOLE - 260 ? 1 + (t - HOLE + 260) / 500 : 1) + Math.sin(now / 90) * 0.4, cx = Math.round(k.x / PS), cy = Math.round(k.y / PS); if (r < 1) return;
    const X = Math.ceil(r * 3), Y = Math.ceil(r * 1.5), disc = (front) => {
      for (let y = front ? 0 : -Y; y <= (front ? Y : 0); y++) for (let x = -X; x <= X; x++) {
        const d = Math.hypot(x, y * 2.9) / r; if (d < 1.35 || d > 2.8) continue;
        const a = Math.atan2(y * 2.9, x), v = Math.sin(a * 3 + d * 5 - now / 130) * 0.35 + (2.8 - d) * 0.62 + ((x + y) & 1 ? 0.1 : -0.1); if (v < 0.22) continue;
        box(cx + x, cy + y, 1, 1, v > 1 ? '#fff1cc' : v > 0.72 ? '#ffb55c' : v > 0.45 ? '#f0703a' : '#8a5ad6');
      }
    };
    disc(false); ell(cx, cy, r + 1.6, r + 1.6, '#ffcf86'); ell(cx, cy, r, r, '#000'); disc(true);
  };

  /* ---------- buttons ---------- */
  tool('ufo', 'abduct some crabs', sendUfo); tool('black hole', 'open a black hole', openHole);

  const sweep = (list, step) => { for (let i = list.length - 1; i >= 0; i--) if (!step(list[i])) list.splice(i, 1); };
  return {
    busy: () => all.some(l => l.length),
    clear: () => all.forEach(l => { l.length = 0; }),
    step(now) {
      [W, H] = api.size();
      for (const c of crabs) c.small = c.small && c.small < 0.99 ? c.small + (1 - c.small) * 0.12 : 1;
      sweep(ufos, u => stepUfo(u, now)); sweep(holes, k => stepHole(k, now));
    },
    shrunk: () => crabs.some(c => c.small && c.small < 0.99),
    draw(ctx, now) {   // on the low-res canvas
      p = ctx;
      for (const k of holes) drawHole(k, now);
      for (const u of ufos) drawUfo(u, now);
    },
  };
};
