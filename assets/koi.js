// Koi theme (preview): keeps the embedded pond's palette in step with the site theme,
// and draws the Game of Life window in ASCII characters.
(() => {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const isDark = () => {
    const t = document.documentElement.dataset.theme;
    return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  };

  /* ---------- pond <-> site theme ---------- */
  const pond = document.querySelector('.pond-hero iframe');
  const syncPond = () => { if (pond && pond.contentWindow) pond.contentWindow.postMessage({ pondTheme: isDark() ? 'night' : 'paper' }, '*'); };
  if (pond) {
    pond.src = pond.dataset.src + (pond.dataset.src.includes('?') ? '&' : '?') + 'theme=' + (isDark() ? 'night' : 'paper');
    pond.addEventListener('load', syncPond);
    new MutationObserver(syncPond).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', syncPond);
  }

  /* ---------- Game of Life in filled dots ---------- */
  const c = document.getElementById('life-ascii');
  if (!c) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const CW = 11, CH = 11;   // square cells, one dot each
  let ctx, W, H, cols, rows, a, b, age, gen = 0, running = true, visible = true, last = 0;
  const genEl = document.getElementById('life-gen');
  const step = (warm) => {
    let alive = 0;
    for (let y = 0; y < rows; y++) {
      const up = ((y - 1 + rows) % rows) * cols, mid = y * cols, dn = ((y + 1) % rows) * cols;
      for (let x = 0; x < cols; x++) {
        const l = (x - 1 + cols) % cols, r = (x + 1) % cols;
        const n = a[up + l] + a[up + x] + a[up + r] + a[mid + l] + a[mid + r] + a[dn + l] + a[dn + x] + a[dn + r];
        const i = mid + x, v = a[i] ? (n === 2 || n === 3 ? 1 : 0) : (n === 3 ? 1 : 0);
        b[i] = v; age[i] = v ? 0 : Math.min(99, age[i] + 1); alive += v;
      }
    }
    [a, b] = [b, a]; gen++;
    if (!warm && alive < cols * rows * 0.035) seed();
  };
  const seed = () => {
    for (let i = 0; i < a.length; i++) { a[i] = Math.random() < 0.22 ? 1 : 0; age[i] = a[i] ? 0 : 99; }
    gen = 0; for (let k = 0; k < 36; k++) step(true);
  };
  const size = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2); W = c.clientWidth; H = c.clientHeight;
    c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cols = Math.floor(W / CW); rows = Math.floor(H / CH);
    a = new Uint8Array(cols * rows); b = new Uint8Array(cols * rows); age = new Uint8Array(cols * rows);
    seed(); draw();
  };
  const draw = () => {
    ctx.clearRect(0, 0, W, H);
    const ox = (W - cols * CW) / 2 + CW / 2, oy = (H - rows * CH) / 2 + CH / 2;
    const ink = css('--ink'), trail = css('--trail'), teal = css('--teal');
    const dot = (i, r) => { ctx.beginPath(); ctx.arc(ox + (i % cols) * CW, oy + ((i / cols) | 0) * CH, r, 0, 6.2832); ctx.fill(); };
    // live cells: full dots; just-died cells: smaller dots fading from koi orange to pond teal
    ctx.fillStyle = ink;
    for (let i = 0; i < a.length; i++) if (a[i]) dot(i, CW * 0.38);
    for (let i = 0; i < a.length; i++) {
      if (a[i] || age[i] >= 12) continue;
      const f = age[i] / 12;
      ctx.globalAlpha = age[i] < 4 ? 0.85 - f * 0.4 : 0.55 * (1 - f);
      ctx.fillStyle = age[i] < 4 ? `rgb(${trail})` : teal;
      dot(i, CW * (0.3 - f * 0.16));
    }
    ctx.globalAlpha = 1;
    if (genEl) genEl.textContent = String(gen).padStart(4, '0');
  };
  const loop = (t) => { if (running && visible && t - last > (reduced ? 900 : 120)) { step(); draw(); last = t; } requestAnimationFrame(loop); };
  let down = false;
  const paint = (e) => {
    const r = c.getBoundingClientRect(), ox = (W - cols * CW) / 2, oy = (H - rows * CH) / 2;
    const cx = Math.floor((e.clientX - r.left - ox) / CW), cy = Math.floor((e.clientY - r.top - oy) / CH);
    [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => {
      const x = (cx + dx + cols) % cols, y = (cy + dy + rows) % rows, i = y * cols + x; a[i] = 1; age[i] = 0;
    });
    draw();
  };
  c.addEventListener('pointerdown', (e) => { down = true; c.setPointerCapture(e.pointerId); paint(e); });
  c.addEventListener('pointermove', (e) => { if (down) paint(e); });
  c.addEventListener('pointerup', () => { down = false; });
  const pauseBtn = document.getElementById('life-pause');
  if (pauseBtn) pauseBtn.addEventListener('click', () => { running = !running; pauseBtn.textContent = running ? 'pause' : 'play'; });
  const resetBtn = document.getElementById('life-reset');
  if (resetBtn) resetBtn.addEventListener('click', () => { seed(); draw(); });
  new IntersectionObserver(([en]) => { visible = en.isIntersecting; }).observe(c);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  addEventListener('resize', size);
  size(); requestAnimationFrame(loop);
})();
