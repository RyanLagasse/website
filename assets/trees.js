// ASCII trees on a character grid, swaying in the wind. Same idea as the koi pond: shapes are
// rasterised into cells, and each cell becomes a glyph and a colour.
//   AsciiTrees.scene(canvas, { trees: [{ kind, x, h, seed }], ground: true })
// x is the trunk position as a fraction of the width, h the tree height as a fraction of the height.
(() => {
  const TAU = Math.PI * 2;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const hash = (x, y) => { let h = ((x | 0) * 374761393 + (y | 0) * 668265263) >>> 0; h = ((h ^ (h >>> 13)) * 1274126177) >>> 0; return (h & 0xffff) / 65536; };
  const vnoise = (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    return lerp(lerp(hash(xi, yi), hash(xi + 1, yi), u), lerp(hash(xi, yi + 1), hash(xi + 1, yi + 1), u), v);
  };
  const pick = (s, h) => s[Math.min(s.length - 1, Math.floor(h * s.length))];

  // palettes are written for the night (dark) theme; paper theme darkens them so they read on cream
  const PAL = {
    pine:    { bark: ['#5a4836', '#70593f', '#8c7254'], leaf: ['#265c34', '#337540', '#45904f', '#64ad63', '#93cb84'] },
    white:   { bark: ['#6a5644', '#7f6852', '#9a8168'], leaf: ['#29604b', '#36795d', '#4a9372', '#69ad8b', '#9acbab'], pot: ['#6b3a2a', '#8a4b33', '#a8613f'] },
    sakura:  { bark: ['#3b2a26', '#4c3530', '#5e433c'], leaf: ['#b8476f', '#d9628d', '#ef8db0', '#f8b8cf', '#ffe1ec'], fall: ['#f8b8cf', '#ef8db0', '#ffe1ec'] },
    maple:   { bark: ['#3e2c24', '#523a2e', '#664839'], leaf: ['#7a1518', '#a8191f', '#d4322f', '#f06233', '#ff9a3c'], fall: ['#d4322f', '#f06233', '#ff9a3c'] },
    cypress: { bark: ['#5b4836', '#705943', '#8a7055'], leaf: ['#1a4d45', '#246356', '#2f7b69', '#45967f', '#6db39b'] },
    euc:     { bark: ['#b9ab98', '#d2c7b6', '#e7e0d3', '#9b8a76'], leaf: ['#4e6e5d', '#628676', '#7d9f8c', '#a2bfa9'] },
    redwood: { bark: ['#7d3420', '#9c442a', '#b95c36'], leaf: ['#1f4f31', '#29663d', '#367f4b', '#4c9a5c', '#70b377'] },
    oak:     { bark: ['#54452f', '#6a573b', '#836c4a'], leaf: ['#36552a', '#476c32', '#5c853d', '#78a04c', '#9cbb62'] },
    ground:  ['#33592d', '#467238', '#5d8c45', '#7a6646'],
  };
  const hexRgb = (h) => { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
  const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; };
  const tone = (hex) => {
    if (isDark()) return hex;
    const [r, g, b] = hexRgb(hex), lum = (0.3 * r + 0.59 * g + 0.11 * b) / 255;
    const k = lum > 0.6 ? 0.5 : lum > 0.35 ? 0.28 : 0.12, ink = [58, 51, 40];   // pull light colours toward ink
    return `rgb(${[r, g, b].map((v, i) => Math.round(lerp(v, ink[i], k))).join(',')})`;
  };

  /* ---------------- the grid ---------------- */
  class Grid {
    constructor(cols, rows) { this.cols = cols; this.rows = rows; this.ch = new Array(cols * rows); this.co = new Array(cols * rows); this.z = new Float32Array(cols * rows); }
    clear() { this.ch.fill(null); this.z.fill(-1e9); }
    put(x, y, ch, co, z = 0) {
      x = Math.round(x); y = Math.round(y);
      if (x < 0 || y < 0 || x >= this.cols || y >= this.rows) return;
      const i = y * this.cols + x;
      if (z >= this.z[i]) { this.z[i] = z; this.ch[i] = ch; this.co[i] = co; }
    }
  }

  /* ---------------- primitives ---------------- */
  const dirGlyph = (dx, dy) => {
    const ax = Math.abs(dx), ay = Math.abs(dy);
    if (ax < ay * 0.4) return '|';
    if (ay < ax * 0.35) return '_';
    return dx * dy > 0 ? '\\' : '/';   // y grows downward
  };
  // a limb along a polyline, width (in columns) tapering from w0 to w1. Upright segments are filled
  // row by row as solid runs with sloped edges; flat ones column by column as a stroke.
  function limb(g, pts, w0, w1, bark, z = 1, seed = 0) {
    const lens = []; let total = 0;
    for (let i = 1; i < pts.length; i++) { const L = Math.hypot(pts[i][0] - pts[i - 1][0], (pts[i][1] - pts[i - 1][1]) * 1.8); lens.push(L); total += L; }
    let acc = 0;
    for (let i = 1; i < pts.length; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], dx = x1 - x0, dy = y1 - y0, L = lens[i - 1];
      const wAt = (f) => lerp(w0, w1, (acc + L * f) / (total || 1));
      if (Math.abs(dy) * 1.8 >= Math.abs(dx)) {
        const ya = Math.round(Math.min(y0, y1)), yb = Math.round(Math.max(y0, y1)), slope = dy ? dx / dy : 0;
        const edgeL = Math.abs(slope) < 0.3 ? '(' : slope > 0 ? '\\' : '/', edgeR = Math.abs(slope) < 0.3 ? ')' : edgeL;
        const one = Math.abs(slope) < 0.3 ? '|' : edgeL;
        for (let y = ya; y <= yb; y++) {
          const f = dy ? (y - y0) / dy : 0, x = x0 + dx * clamp(f, 0, 1), w = wAt(clamp(f, 0, 1));
          if (w < 1.6) { g.put(x, y, one, bark[1], z); continue; }
          const a = Math.round(x - w / 2), b = Math.round(x + w / 2);
          for (let c = a; c <= b; c++) {
            const ch = c === a ? edgeL : c === b ? edgeR : pick('||:|!|', hash(c + seed, y * 3));
            g.put(c, y, ch, c === a || c === b ? bark[0] : pick(bark, hash(c, y + seed)), z);
          }
        }
      } else {
        const xa = Math.round(Math.min(x0, x1)), xb = Math.round(Math.max(x0, x1)), slope = dx ? dy / dx : 0;
        const glyph = Math.abs(slope) < 0.22 ? '_' : slope < 0 ? '/' : '\\';
        for (let x = xa; x <= xb; x++) {
          const f = dx ? (x - x0) / dx : 0, y = y0 + dy * clamp(f, 0, 1), rows = Math.max(1, Math.round(wAt(clamp(f, 0, 1)) / 3.2));
          for (let r = 0; r < rows; r++) g.put(x, y - r, r === rows - 1 ? glyph : '=', pick(bark, hash(x + seed, y + r)), z);
        }
      }
      acc += L;
    }
  }
  // a foliage cloud: a noisy ellipse, lit from the top, darker and sparser underneath and at the rim
  function pad(g, cx, cy, rx, ry, leaf, o = {}) {
    const flat = o.flat ?? 1, density = o.density ?? 1, z = o.z ?? 2, seed = o.seed ?? 0, glyphs = o.glyphs || '%&@#*8';
    for (let y = Math.floor(cy - ry - 1); y <= Math.ceil(cy + ry * 1.2 + 1); y++) for (let x = Math.floor(cx - rx - 1); x <= Math.ceil(cx + rx + 1); x++) {
      let nx = (x - cx) / rx, ny = (y - cy) / ry;
      if (ny > 0) ny *= flat;                       // flatten the underside (pine pads)
      const d = Math.hypot(nx, ny) + (vnoise(x * 0.45 + seed, y * 0.8 + seed) - 0.5) * 0.5;
      if (d > 1) continue;
      const h = hash(x + seed * 7, y);
      if (h > density * (d > 0.78 ? 0.6 : 1)) continue;
      const lit = clamp(0.62 - ny * 0.42 - nx * 0.12 + (vnoise(x * 0.3, y * 0.5 + seed) - 0.5) * 0.5, 0, 0.999);
      const ch = d > 0.8 ? pick('.:,\'*', h) : ny > 0.45 ? pick('#8%', h) : pick(glyphs, h);
      g.put(x, y, ch, leaf[Math.floor(lit * leaf.length)], z + (1 - d) * 0.1);
    }
  }
  // a conifer crown: stacked tiers that widen downward, edged with / and \
  function cone(g, cx, top, bottom, maxw, leaf, sway, seed) {
    const H = bottom - top, tiers = Math.max(3, Math.round(H / 4));
    for (let y = top; y <= bottom; y++) {
      const f = (y - top) / H, tf = (f * tiers) % 1;
      const hw = maxw * (0.08 + 0.92 * Math.pow(f, 0.9)) * (0.72 + 0.28 * tf) + 0.5;
      const sx = cx + sway * (1 - f);
      for (let x = Math.floor(sx - hw); x <= Math.ceil(sx + hw); x++) {
        const e = Math.abs(x - sx) / hw, h = hash(x + seed, y);
        if (e > 1 || (e > 0.75 && h > 0.7)) continue;
        const ch = y === top ? '^' : x < sx - hw + 1 ? '/' : x > sx + hw - 1 ? '\\' : pick('^*#%A^', h);
        const lit = clamp(0.75 - f * 0.35 - e * 0.25 + (h - 0.5) * 0.3, 0, 0.999);
        g.put(x, y, ch, leaf[Math.floor(lit * leaf.length)], 2);
      }
    }
  }
  // hanging strands of leaves (eucalyptus, and the trailing edges of other crowns)
  function droop(g, x0, y0, len, leaf, sway, seed) {
    for (let j = 0; j < len; j++) {
      const f = j / len, h = hash(x0 * 5 + j, y0 + seed);
      g.put(x0 + sway * f * f, y0 + j, pick(',\'|;', h), leaf[Math.floor((1 - f * 0.6) * (leaf.length - 1))], 1.5);
    }
  }

  /* ---------------- species ----------------
     Each builds into the grid given the trunk base (bx, by), height H in rows, wind w in columns,
     and the column/row aspect A. U(u, v) maps tree units (u across, v up, 1 = tree height) to cells. */
  const SPECIES = {
    // Japanese black pine, cloud-pruned (niwaki): a wandering trunk with flat, layered pads
    kuromatsu(g, bx, by, H, w, A, s) {
      const P = PAL.pine, U = (u, v) => [bx + u * H * A, by - v * H];
      const trunk = [U(0, 0), U(0.07, 0.2), U(-0.04, 0.4), U(0.05, 0.58), U(-0.01, 0.76), U(0.02, 0.86)];
      limb(g, trunk, H * 0.12, H * 0.03, P.bark, 1, s);
      const arms = [[0.4, 0.3, 0.42], [0.47, -0.3, 0.52], [0.6, 0.27, 0.66], [0.7, -0.22, 0.76]];
      for (const [v, du, v2] of arms) {
        const base = U(trunk[0][0] === bx ? 0 : 0, v); const t = trunk.reduce((a, p) => (Math.abs(p[1] - (by - v * H)) < Math.abs(a[1] - (by - v * H)) ? p : a));
        const end = U(du, v2);
        limb(g, [[t[0], t[1]], [lerp(t[0], end[0], 0.5), lerp(t[1], end[1], 0.6)], end], H * 0.05, H * 0.025, P.bark, 1, s);
        pad(g, end[0] + w * v2, end[1] - H * 0.04, H * 0.21 * A * (0.82 + 0.25 * hash(v * 99, s)), H * 0.085, P.leaf, { flat: 1.9, seed: s + v * 10 });
      }
      const top = U(0.02, 0.9);
      pad(g, top[0] + w, top[1], H * 0.16 * A, H * 0.1, P.leaf, { flat: 1.6, seed: s + 3 });
    },
    // Japanese white pine as bonsai, in a shallow pot
    bonsai(g, bx, by, H, w, A, s) {
      const P = PAL.white, U = (u, v) => [bx + u * H * A, by - v * H];
      // pot: a shallow rectangle sitting on the ground line
      const pw = Math.round(H * 0.3 * A), ph = Math.max(3, Math.round(H * 0.11));
      for (let r = 0; r < ph; r++) for (let c = -pw; c <= pw; c++) {
        const y = by - ph + 1 + r, inset = r === ph - 1 ? 2 : r === 0 ? 0 : 1;
        if (Math.abs(c) > pw - inset) continue;
        const ch = r === 0 ? (Math.abs(c) === pw ? '[' : '=') : r === ph - 1 ? (Math.abs(c) >= pw - inset ? (c < 0 ? '\\' : '/') : '_') : Math.abs(c) >= pw - inset ? (c < 0 ? '\\' : '/') : pick('::.', hash(c, r));
        g.put(bx + c, y, Math.abs(c) === pw && r === 0 ? (c < 0 ? '[' : ']') : ch, pick(P.pot, hash(c + s, r)), 3);
      }
      const b = by - ph;
      const V = (u, v) => [bx + u * H * A, b - v * H];
      const trunk = [V(0.05, 0), V(-0.12, 0.16), V(0.06, 0.33), V(0.16, 0.46), V(0.02, 0.6)];
      limb(g, trunk, H * 0.11, H * 0.035, P.bark, 1, s);
      limb(g, [V(-0.1, 0.18), V(-0.28, 0.24), V(-0.4, 0.22)], H * 0.05, H * 0.02, P.bark, 1, s);
      limb(g, [V(0.12, 0.42), V(0.3, 0.46)], H * 0.04, H * 0.02, P.bark, 1, s);
      pad(g, V(-0.42, 0.26)[0] + w * 0.5, V(0, 0.26)[1], H * 0.18 * A, H * 0.08, P.leaf, { flat: 2, seed: s + 1 });
      pad(g, V(0.32, 0.5)[0] + w * 0.7, V(0, 0.5)[1], H * 0.16 * A, H * 0.08, P.leaf, { flat: 2, seed: s + 2 });
      pad(g, V(0.03, 0.68)[0] + w, V(0, 0.68)[1], H * 0.19 * A, H * 0.1, P.leaf, { flat: 1.8, seed: s + 3 });
    },
    // Japanese cherry in bloom: a short dark trunk opening into a broad cloud of pink
    sakura(g, bx, by, H, w, A, s) {
      const P = PAL.sakura, U = (u, v) => [bx + u * H * A, by - v * H];
      limb(g, [U(0, 0), U(0.02, 0.3)], H * 0.13, H * 0.08, P.bark, 1, s);
      const limbs = [[-0.32, 0.6], [-0.12, 0.72], [0.12, 0.74], [0.34, 0.58]];
      for (const [u, v] of limbs) limb(g, [U(0.02, 0.28), U(u * 0.5, lerp(0.3, v, 0.5)), U(u, v)], H * 0.06, H * 0.02, P.bark, 1, s);
      const blooms = [[-0.36, 0.62, 0.2], [-0.14, 0.76, 0.22], [0.12, 0.78, 0.22], [0.36, 0.62, 0.2], [0, 0.6, 0.24], [-0.24, 0.48, 0.14], [0.26, 0.48, 0.14]];
      for (const [u, v, r] of blooms) { const c = U(u, v); pad(g, c[0] + w * v, c[1], r * H * A * 0.95, r * H * 0.62, P.leaf, { flat: 1.2, density: 0.92, seed: s + u * 50, glyphs: '*@%&o*' }); }
    },
    // Japanese maple: several slender stems under a low, layered dome of red and orange
    momiji(g, bx, by, H, w, A, s) {
      const P = PAL.maple, U = (u, v) => [bx + u * H * A, by - v * H];
      for (const [u, v] of [[-0.3, 0.55], [-0.05, 0.62], [0.2, 0.6], [0.36, 0.48]]) limb(g, [U(0, 0), U(u * 0.4, 0.25), U(u, v)], H * 0.06, H * 0.02, P.bark, 1, s);
      const layers = [[0, 0.62, 0.42, 0.16], [-0.22, 0.48, 0.24, 0.1], [0.24, 0.47, 0.24, 0.1], [0, 0.74, 0.28, 0.1]];
      for (const [u, v, rx, ry] of layers) { const c = U(u, v); pad(g, c[0] + w * v, c[1], rx * H * A, ry * H, P.leaf, { flat: 1.6, density: 0.88, seed: s + v * 30, glyphs: '*%&#@*' }); }
    },
    // Monterey cypress, sculpted by the wind off the ocean: a leaning trunk and a flat-topped crown streaming one way
    cypress(g, bx, by, H, w, A, s) {
      const P = PAL.cypress, U = (u, v) => [bx + u * H * A, by - v * H];
      limb(g, [U(0.08, 0), U(-0.02, 0.22), U(-0.2, 0.4), U(-0.42, 0.52)], H * 0.1, H * 0.04, P.bark, 1, s);
      limb(g, [U(-0.02, 0.22), U(0.14, 0.42), U(0.28, 0.5)], H * 0.06, H * 0.025, P.bark, 1, s);
      const crowns = [[-0.5, 0.6, 0.42, 0.1], [-0.12, 0.64, 0.4, 0.11], [0.26, 0.58, 0.26, 0.09], [-0.32, 0.5, 0.3, 0.07]];
      for (const [u, v, rx, ry] of crowns) { const c = U(u, v); pad(g, c[0] + w * 0.7, c[1], rx * H * A, ry * H, P.leaf, { flat: 1.4, seed: s + u * 40 }); }
      // the windward edge: ragged wisps trailing off the crown
      for (let k = 0; k < 6; k++) { const c = U(-0.85 + k * 0.03, 0.6 + (hash(k, s) - 0.5) * 0.1); g.put(c[0] + w, c[1], pick('~-=', hash(k, s + 1)), P.leaf[1], 2); }
    },
    // blue gum eucalyptus: a tall pale trunk, high open crown and long hanging leaves
    eucalyptus(g, bx, by, H, w, A, s) {
      const P = PAL.euc, U = (u, v) => [bx + u * H * A, by - v * H];
      limb(g, [U(0, 0), U(0.02, 0.4), U(-0.02, 0.7), U(0.02, 0.95)], H * 0.08, H * 0.03, P.bark, 1, s);
      const arms = [[0.55, -0.2, 0.72], [0.62, 0.18, 0.8], [0.75, -0.12, 0.92], [0.5, 0.16, 0.62]];
      for (const [v, u, v2] of arms) {
        const a = U(0.01, v), e = U(u, v2); limb(g, [a, e], H * 0.035, H * 0.015, P.bark, 1, s);
        pad(g, e[0] + w * v2, e[1], H * 0.14 * A, H * 0.085, P.leaf, { density: 0.88, seed: s + v * 20, glyphs: '%*&@' });
        for (const k of [-1, 1]) droop(g, e[0] + k * 3 + w * v2 * 0.6, e[1] + 2, 2 + Math.round(hash(k, s + v) * 3), P.leaf, w * 0.8, s + k);
      }
      // peeling bark patches
      for (let k = 0; k < 6; k++) { const p = U((hash(k, s) - 0.5) * 0.04, 0.1 + k * 0.13); g.put(p[0], p[1], '%', P.bark[3], 1.2); }
    },
    // coast redwood: a straight red trunk and a narrow, tiered spire
    redwood(g, bx, by, H, w, A, s) {
      const P = PAL.redwood, U = (u, v) => [bx + u * H * A, by - v * H];
      limb(g, [U(0, 0), U(0, 0.95)], H * 0.08, H * 0.03, P.bark, 1, s);
      for (let k = -1; k <= 1; k += 2) g.put(U(0, 0)[0] + k * (H * 0.06 + 1), by, k < 0 ? '/' : '\\', P.bark[1], 1);   // buttress flare
      const t = U(0, 1), b = U(0, 0.22);
      cone(g, t[0], Math.round(t[1]), Math.round(b[1]), H * 0.16 * A, P.leaf, w * 1.2, s);
    },
    // coast live oak: a low, twisting trunk with a broad, dense crown
    oak(g, bx, by, H, w, A, s) {
      const P = PAL.oak, U = (u, v) => [bx + u * H * A, by - v * H];
      limb(g, [U(0, 0), U(0.04, 0.18), U(-0.02, 0.3)], H * 0.14, H * 0.09, P.bark, 1, s);
      for (const [u, v] of [[-0.42, 0.48], [-0.16, 0.62], [0.16, 0.64], [0.44, 0.46]]) limb(g, [U(-0.01, 0.28), U(u * 0.45, lerp(0.3, v, 0.35)), U(u, v)], H * 0.07, H * 0.025, P.bark, 1, s);
      const crown = [[-0.44, 0.52, 0.22, 0.12], [-0.16, 0.64, 0.24, 0.14], [0.16, 0.66, 0.24, 0.14], [0.44, 0.5, 0.22, 0.12], [0, 0.52, 0.3, 0.1]];
      for (const [u, v, rx, ry] of crown) { const c = U(u, v); pad(g, c[0] + w * v, c[1], rx * H * A, ry * H, P.leaf, { flat: 1.5, seed: s + u * 70 }); }
    },
  };

  /* ---------------- falling petals, leaves and needles ---------------- */
  const FALLS = { sakura: { rate: 2.2, glyphs: '*.\'`', pal: PAL.sakura.fall }, momiji: { rate: 1.2, glyphs: '*,', pal: PAL.maple.fall },
                  kuromatsu: { rate: 0.25, glyphs: '\'`,', pal: PAL.pine.leaf.slice(2) }, eucalyptus: { rate: 0.35, glyphs: '\',', pal: PAL.euc.leaf } };

  /* ---------------- scene ---------------- */
  function scene(canvas, opts) {
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const fontPx = opts.font || 12;
    let ctx, Wpx, Hpx, CW, CH, grid, A, falls = [], t = Math.random() * 100, last = 0, visible = true;
    const size = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2); Wpx = canvas.clientWidth; Hpx = canvas.clientHeight;
      canvas.width = Math.round(Wpx * dpr); canvas.height = Math.round(Hpx * dpr);
      ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = `${fontPx}px ui-monospace, Menlo, Consolas, monospace`;
      CW = Math.max(5, ctx.measureText('M').width); CH = Math.round(fontPx * 1.18); A = CH / CW;
      grid = new Grid(Math.floor(Wpx / CW), Math.floor(Hpx / CH));
      falls = [];
      draw();
    };
    const wind = (tt) => 0.55 * Math.sin(tt * 0.45) + 0.3 * Math.sin(tt * 1.17 + 1.3) + 0.15 * Math.sin(tt * 2.3 + 0.4);
    const build = () => {
      grid.clear();
      const gy = grid.rows - 2, w = reduced ? 0 : wind(t);
      if (opts.ground !== false) for (let x = 0; x < grid.cols; x++) {
        const h = hash(x, 7);
        grid.put(x, gy + 1, pick('"\',.`;', h), tone(pick(PAL.ground, hash(x, 3))), 0);
        if (h > 0.55) grid.put(x, gy, pick('"\'`,', hash(x, 9)), tone(PAL.ground[Math.floor(hash(x, 11) * 3)]), 0);
      }
      for (const tr of opts.trees) {
        const bx = Math.round(tr.x * grid.cols), H = Math.max(6, tr.h * grid.rows);
        const before = grid.ch.slice();   // to find this tree's crown cells for falling things
        SPECIES[tr.kind](grid, bx, gy, H, w * (tr.windy ?? 1) * Math.min(2.4, H / 12), A, tr.seed || 1);
        const f = FALLS[tr.kind];
        if (f && !reduced && Math.random() < f.rate * 0.05) {
          // drop from a random crown cell of this tree
          for (let k = 0; k < 12; k++) {
            const x = bx + Math.round((Math.random() - 0.5) * H * A * 0.9), y = gy - Math.round(H * (0.4 + Math.random() * 0.45));
            const i = y * grid.cols + x;
            if (i >= 0 && i < grid.ch.length && grid.ch[i] && !before[i]) { falls.push({ x, y, vx: 0, vy: 0, ph: Math.random() * TAU, ch: pick(f.glyphs, Math.random()), co: pick(f.pal, Math.random()) }); break; }
          }
        }
      }
      for (const p of falls) {
        p.vx = lerp(p.vx, w * 1.6 + Math.sin(t * 2 + p.ph) * 0.6, 0.08); p.vy = lerp(p.vy, 0.35, 0.05);
        p.x += p.vx * 0.25; p.y += p.vy * 0.25;
        grid.put(p.x, p.y, p.ch, p.co, 3);
      }
      falls = falls.filter(p => p.y < gy + 1 && p.x > -2 && p.x < grid.cols + 2).slice(-160);
    };
    const draw = () => {
      build();
      ctx.clearRect(0, 0, Wpx, Hpx);
      ctx.textBaseline = 'top';
      const ox = (Wpx - grid.cols * CW) / 2;
      const cache = new Map();
      for (let i = 0; i < grid.ch.length; i++) {
        const ch = grid.ch[i]; if (!ch || ch === ' ') continue;
        const raw = grid.co[i]; let col = cache.get(raw); if (!col) { col = raw.startsWith('#') ? tone(raw) : raw; cache.set(raw, col); }
        ctx.fillStyle = col;
        ctx.fillText(ch, ox + (i % grid.cols) * CW, (i / grid.cols | 0) * CH);
      }
    };
    const loop = (now) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      if (visible && now - last > (reduced ? 2000 : 70)) { t += reduced ? 0 : dt; draw(); last = now; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver(([en]) => { visible = en.isIntersecting; }).observe(canvas);
    new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    addEventListener('resize', size);
    size(); last = performance.now(); requestAnimationFrame(loop);
  }
  window.AsciiTrees = { scene, SPECIES: Object.keys(SPECIES) };
})();
