// A breaking wave, simulated. A few thousand water particles are carried on a pressure grid (FLIP), a
// wavemaker just off screen drives a steepening swell, and from the moment it lets go the curl, the
// slam, the rush up the screen and the backwash are all just physics. A small shader
// draws the water as pixel art: flat bands, woodblock contour lines and chunky foam.
//   const sea = CrabWave.create(layer); sea.send(dir); sea.step(dt); sea.draw(); sea.at(x, y)
(() => {
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

  /* ================= the water ================= */
  class Water {
    constructor(W, H, big) {
      this.W = W; this.A = Math.min(big ? 270 : 210, H * 0.36);      // crest height, px
      const h = this.h = clamp(W / 150, 6, 11), A = this.A;
      this.off = Math.ceil((A * 4.6) / h) * h;                        // hidden sea beyond the edge
      this.nx = Math.ceil((W + this.off) / h) + 2; this.ny = Math.ceil(Math.min(H, A * 2.7) / h) + 2;
      const n = this.n = this.nx * this.ny, N = this.max = 9000;
      this.u = new Float32Array(n); this.v = new Float32Array(n); this.du = new Float32Array(n); this.dv = new Float32Array(n);
      this.pu = new Float32Array(n); this.pv = new Float32Array(n); this.rho = new Float32Array(n);
      this.type = new Uint8Array(n); this.s = new Uint8Array(n);      // type: 0 air, 1 water, 2 solid
      this.x = new Float32Array(N); this.y = new Float32Array(N); this.vx = new Float32Array(N); this.vy = new Float32Array(N);
      this.foam = new Float32Array(N); this.lone = new Uint8Array(N);
      this.count = 0; this.t = 0; this.g = A * 3.5; this.r = h * 0.3; this.rest = 0;
      this.drops = [];
      for (let i = 0; i < this.nx; i++) for (let j = 0; j < this.ny; j++) this.s[i * this.ny + j] = (j === 0 || (i === this.nx - 1 && (j - 1) * h < A * 0.3)) ? 0 : 1;   // floor, and a low wall at the far edge
      this.cellStart = new Int32Array(n + 2); this.cellIds = new Int32Array(N);
      this.load();
    }
    // the swell waiting off screen: a low sea with one tall, steep-fronted hump in it
    load() {
      const { A, h, off } = this, dx = 2 * this.r, dy = dx * 0.866, d = A * 0.13;
      this.c = Math.sqrt(this.g * A) * 1.1; this.d = d; this.x0 = off - A * 1.35; this.t = 0;
      this.tBreak = (A * 1.35 + this.W * 0.34) / this.c;               // when the wavemaker lets go
      let row = 0;
      for (let y = h + this.r; y < A * 1.4 && this.count < this.max; y += dy, row++)
        for (let x = h * 2 + (row % 2 ? this.r : 0); x < off - A * 0.1 && this.count < this.max; x += dx) {
          if (y - h > d + this.eta(x - this.x0)) continue;
          const i = this.count++; this.x[i] = x; this.y[i] = y; this.vx[i] = this.c * 0.5; this.vy[i] = 0;
          // scraps of old foam ride on the surface
          const top = d + this.eta(x - this.x0) - (y - h), m = Math.sin(x * 0.021 + 1.3) * Math.sin(x * 0.0083) + 0.5 * Math.sin(x * 0.057);
          this.foam[i] = top < h * 2.2 && m > 0.1 ? 0.45 : 0;
        }
    }
    eta(q) { const w = q < 0 ? this.A * 1.25 : this.A * 0.52; return this.A * Math.exp(-(q / w) * (q / w)); }

    step(dt) {
      const { h, nx, ny, A } = this, N = this.count, x = this.x, y = this.y, vx = this.vx, vy = this.vy;
      this.t += dt;
      const guiding = this.t < this.tBreak, xc = this.x0 + this.c * this.t, late = guiding ? 0 : this.t - this.tBreak;
      const ease = guiding ? clamp((this.tBreak - this.t) / 0.05, 0, 1) : 0, lean = clamp(1 - (this.tBreak - this.t) / 0.62, 0, 1);   // lean: 0 a round swell, 1 throwing over
      const slope = guiding ? 0 : -this.g * clamp(late * 0.12, 0, 0.17);   // the beach tilts back toward the sea
      const hold = guiding ? 0 : clamp(1 - late / 0.75, 0, 1);              // the body stands while the lip falls past it
      const grav = this.g * (1 + 0.75 * clamp(late / 0.15, 0, 1));          // once it lets go, it drops
      for (let i = 0; i < N; i++) {
        vx[i] += slope * dt; vy[i] -= grav * dt;
        if (!guiding && late < 2.6 && this.foam[i] > 0.5) {
          const k = A * 9 * dt * this.foam[i] * (1 - late / 2.6), fx = x[i] / (A * 0.13), fy = y[i] / (A * 0.13), T = this.t * 5;
          vx[i] += k * Math.sin(fy + T + 1.7 * Math.sin(fx * 0.6)); vy[i] += k * 1.25 * Math.sin(fx - T * 1.3 + 1.4 * Math.sin(fy * 0.7));
        }
        if (ease > 0) {
          // the wave's shape is sheared forward with height as it steepens, so the top hangs out over a hollow face
          const yA = clamp((y[i] - h) / A, 0, 1.15), sh = A * 0.62 * lean * lean * yA * yA, q = x[i] - xc - sh, e = this.eta(q + A * 0.30 * lean * (1 - yA));
          if (e > A * 0.03) {
            const w = q < 0 ? A * 1.25 : A * 0.52, H = this.d + e, yy = clamp((y[i] - h) / H, 0, 1.05);
            const ut = this.c * (e / H) * (1 - 0.34 * lean * (1 - yA)) + (lean > 0 ? 2 * sh / Math.max(lean, 0.2) / 0.62 : 0), de = -2 * q / (w * w) * e, vt = yy * (this.c * (e / H) - this.c) * de * (1 - 0.6 * lean);
            const k = 0.34 * ease; vx[i] += (ut - vx[i]) * k; vy[i] += (vt - vy[i]) * k;
          }
        }
        if (hold > 0) {
          // support fades out smoothly toward the hollow face and the root of the lip
          const q = x[i] - xc, yA = clamp((y[i] - h) / A, 0, 1.2), edge = A * (0.74 - 0.46 * yA * yA), m = clamp((edge - q) / (A * 0.62), 0, 1);
          if (q > edge && late < 0.5 && y[i] > h + A * 0.12) vy[i] -= A * 11 * dt * clamp((q - edge) / (A * 0.5), 0, 1.6);   // the lip curls over as it falls
          if (m > 0 && q > -A * 2.4) {
            const e = this.eta(q * (q > 0 ? 0.8 : 1)) * (0.7 + 0.3 * hold), H = this.d + e, w = q < 0 ? A * 1.25 : A * 0.65, yy = clamp((y[i] - h) / H, 0, 1.05), de = -2 * q / (w * w) * e;
            const k = 0.26 * Math.min(1, hold * 1.8) * m * m * (3 - 2 * m), ut = this.c * (0.25 + 0.75 * e / H) * 0.95, vt = yy * clamp((ut - this.c) * de, -A * 0.55, A * 1.4) - A * 0.14 * yy;
            vx[i] += (ut - vx[i]) * k; vy[i] += (vt - vy[i]) * k;
          }
        }
        x[i] += vx[i] * dt; y[i] += vy[i] * dt;
      }
      this.separate();
      this.collide(late);
      this.toGrid(); this.density(); this.solve(dt); this.toParticles(dt, guiding);
      this.spray(dt);
    }
    collide(late) {
      const { h, nx, ny, r } = this, x0 = h * 1.05, x1 = (nx - 1) * h - r, y0 = h + r, y1 = (ny - 1) * h - r;
      for (let i = this.count - 1; i >= 0; i--) {
        if (this.x[i] < x0 || (late > 5.2 && Math.random() < 0.02)) { this.kill(i); continue; }   // out to sea, or into the sand
        if (this.x[i] > x1) { if (this.y[i] > this.A * 0.3) { this.kill(i); continue; } this.x[i] = x1; this.vx[i] = Math.min(0, this.vx[i]); }
        if (this.y[i] < y0) { this.y[i] = y0; this.vy[i] = Math.max(0, this.vy[i]); }
        if (this.y[i] > y1) { this.y[i] = y1; this.vy[i] = Math.min(0, this.vy[i]); }
      }
    }
    kill(i) { const l = --this.count; this.x[i] = this.x[l]; this.y[i] = this.y[l]; this.vx[i] = this.vx[l]; this.vy[i] = this.vy[l]; this.foam[i] = this.foam[l]; }
    separate() {
      const { h, nx, ny, x, y, cellStart: cs, cellIds: ids } = this, N = this.count, md = 2 * this.r, md2 = md * md;
      cs.fill(0);
      const cell = (i) => clamp((x[i] / h) | 0, 0, nx - 1) * ny + clamp((y[i] / h) | 0, 0, ny - 1);
      for (let i = 0; i < N; i++) cs[cell(i)]++;
      let a = 0; for (let c = 0; c <= this.n; c++) { a += cs[c]; cs[c] = a; }
      for (let i = 0; i < N; i++) ids[--cs[cell(i)]] = i;
      for (let i = 0; i < N; i++) {
        const ci = clamp((x[i] / h) | 0, 0, nx - 1), cj = clamp((y[i] / h) | 0, 0, ny - 1);
        const i0 = Math.max(0, ((x[i] - md) / h) | 0), i1 = Math.min(nx - 1, ((x[i] + md) / h) | 0), j0 = Math.max(0, ((y[i] - md) / h) | 0), j1 = Math.min(ny - 1, ((y[i] + md) / h) | 0);
        for (let p = i0; p <= i1; p++) for (let q = j0; q <= j1; q++) { const c = p * ny + q; for (let k = cs[c]; k < cs[c + 1]; k++) {
          const j = ids[k]; if (j === i) continue;
          const dx = x[j] - x[i], dy = y[j] - y[i], d2 = dx * dx + dy * dy; if (d2 > md2 || d2 === 0) continue;
          const d = Math.sqrt(d2), s = 0.5 * (md - d) / d; x[i] -= dx * s; y[i] -= dy * s; x[j] += dx * s; y[j] += dy * s;
        } }
      }
    }
    toGrid() {
      const { h, nx, ny, n, u, v, du, dv, type, s, x, y, vx, vy } = this, N = this.count, ih = 1 / h;
      u.fill(0); v.fill(0); du.fill(0); dv.fill(0);
      for (let c = 0; c < n; c++) type[c] = s[c] ? 0 : 2;
      for (let i = 0; i < N; i++) { const c = clamp((x[i] * ih) | 0, 0, nx - 1) * ny + clamp((y[i] * ih) | 0, 0, ny - 1); if (type[c] === 0) type[c] = 1; }
      for (let i = 0; i < N; i++) {
        let gx = x[i] * ih, gy = y[i] * ih - 0.5, a = clamp(gx | 0, 0, nx - 2), b = clamp(gy | 0, 0, ny - 2), tx = gx - a, ty = clamp(gy - b, 0, 1), c = a * ny + b;
        let w0 = (1 - tx) * (1 - ty), w1 = tx * (1 - ty), w2 = tx * ty, w3 = (1 - tx) * ty, q = vx[i];
        u[c] += q * w0; du[c] += w0; u[c + ny] += q * w1; du[c + ny] += w1; u[c + ny + 1] += q * w2; du[c + ny + 1] += w2; u[c + 1] += q * w3; du[c + 1] += w3;
        gx = x[i] * ih - 0.5; gy = y[i] * ih; a = clamp(gx | 0, 0, nx - 2); b = clamp(gy | 0, 0, ny - 2); tx = clamp(gx - a, 0, 1); ty = gy - b; c = a * ny + b;
        w0 = (1 - tx) * (1 - ty); w1 = tx * (1 - ty); w2 = tx * ty; w3 = (1 - tx) * ty; q = vy[i];
        v[c] += q * w0; dv[c] += w0; v[c + ny] += q * w1; dv[c + ny] += w1; v[c + ny + 1] += q * w2; dv[c + ny + 1] += w2; v[c + 1] += q * w3; dv[c + 1] += w3;
      }
      for (let c = 0; c < n; c++) { if (du[c] > 0) u[c] /= du[c]; if (dv[c] > 0) v[c] /= dv[c]; }
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
        const c = i * ny + j, sol = !s[c];
        if (sol || (i > 0 && !s[c - ny])) u[c] = 0;
        if (sol || (j > 0 && !s[c - 1])) v[c] = 0;
      }
      this.pu.set(u); this.pv.set(v);
    }
    density() {
      const { h, nx, ny, rho, x, y, type } = this, N = this.count, ih = 1 / h; rho.fill(0);
      for (let i = 0; i < N; i++) {
        const gx = x[i] * ih - 0.5, gy = y[i] * ih - 0.5, a = clamp(gx | 0, 0, nx - 2), b = clamp(gy | 0, 0, ny - 2), tx = clamp(gx - a, 0, 1), ty = clamp(gy - b, 0, 1), c = a * ny + b;
        rho[c] += (1 - tx) * (1 - ty); rho[c + ny] += tx * (1 - ty); rho[c + ny + 1] += tx * ty; rho[c + 1] += (1 - tx) * ty;
      }
      if (!this.rest) { let s = 0, k = 0; for (let c = 0; c < this.n; c++) if (type[c] === 1) { s += rho[c]; k++; } this.rest = k ? s / k : 1; }
      const rest = this.rest;
      for (let i = 0; i < N; i++) { const c = clamp((x[i] * ih) | 0, 0, nx - 1) * ny + clamp((y[i] * ih) | 0, 0, ny - 1); this.lone[i] = rho[c] < rest * 0.34 ? 1 : 0; }
    }
    solve() {
      const { nx, ny, u, v, s, type, rho, rest } = this, cells = this.list || (this.list = new Int32Array(this.n)); let m = 0;
      for (let i = 1; i < nx - 1; i++) for (let j = 1; j < ny - 1; j++) { const c = i * ny + j; if (type[c] === 1) cells[m++] = c; }
      for (let it = 0; it < 20; it++) for (let k = 0; k < m; k++) {
        const c = cells[k], sl = s[c - ny], sr = s[c + ny], sb = s[c - 1], st = s[c + 1], q = sl + sr + sb + st; if (!q) continue;
        let div = u[c + ny] - u[c] + v[c + 1] - v[c];
        const over = rho[c] - rest; if (over > 0) div -= over * this.h * 0.55;
        const p = -div / q * 1.9;
        u[c] -= sl * p; u[c + ny] += sr * p; v[c] -= sb * p; v[c + 1] += st * p;
      }
    }
    toParticles(dt, guiding) {
      const { h, nx, ny, u, v, pu, pv, du, dv, x, y, vx, vy, foam, lone, A } = this, N = this.count, ih = 1 / h, flip = 0.94, hit = A * 9.5;
      for (let i = 0; i < N; i++) {
        let gx = x[i] * ih, gy = y[i] * ih - 0.5, a = clamp(gx | 0, 0, nx - 2), b = clamp(gy | 0, 0, ny - 2), tx = gx - a, ty = clamp(gy - b, 0, 1), c = a * ny + b;
        let w0 = (1 - tx) * (1 - ty) * (du[c] > 0), w1 = tx * (1 - ty) * (du[c + ny] > 0), w2 = tx * ty * (du[c + ny + 1] > 0), w3 = (1 - tx) * ty * (du[c + 1] > 0), sum = w0 + w1 + w2 + w3;
        const ox = vx[i], oy = vy[i];
        if (sum > 0) {
          const pic = (w0 * u[c] + w1 * u[c + ny] + w2 * u[c + ny + 1] + w3 * u[c + 1]) / sum, was = (w0 * pu[c] + w1 * pu[c + ny] + w2 * pu[c + ny + 1] + w3 * pu[c + 1]) / sum;
          vx[i] = (1 - flip) * pic + flip * (vx[i] + pic - was);
        }
        gx = x[i] * ih - 0.5; gy = y[i] * ih; a = clamp(gx | 0, 0, nx - 2); b = clamp(gy | 0, 0, ny - 2); tx = clamp(gx - a, 0, 1); ty = gy - b; c = a * ny + b;
        w0 = (1 - tx) * (1 - ty) * (dv[c] > 0); w1 = tx * (1 - ty) * (dv[c + ny] > 0); w2 = tx * ty * (dv[c + ny + 1] > 0); w3 = (1 - tx) * ty * (dv[c + 1] > 0); sum = w0 + w1 + w2 + w3;
        if (sum > 0) {
          const pic = (w0 * v[c] + w1 * v[c + ny] + w2 * v[c + ny + 1] + w3 * v[c + 1]) / sum, was = (w0 * pv[c] + w1 * pv[c + ny] + w2 * pv[c + ny + 1] + w3 * pv[c + 1]) / sum;
          vy[i] = (1 - flip) * pic + flip * (vy[i] + pic - was);
        }
        // air gets beaten into the water where it slams: foam follows hard changes in velocity
        const acc = Math.hypot(vx[i] - ox, vy[i] - oy) / dt;
        if (!guiding || x[i] > this.off) foam[i] += clamp((acc - hit) / (hit * 2.2), 0, 1) * 0.5 + (lone[i] && !guiding ? 0.05 : 0);
        if (!guiding && acc > hit * 2.1 && x[i] > this.off && this.drops.length < 1500 && Math.random() < 0.4) {
          const a = 0.35 + Math.random() * 1.5, sp = A * (1.1 + Math.random() * 2.3) * Math.min(1.25, acc / (hit * 4));
          this.drops.push({ x: x[i], y: y[i] + 3, vx: ox * 0.45 + Math.cos(a) * sp * 0.8, vy: Math.sin(a) * sp, r: 0.7 + Math.random() * Math.random() * 3.4, a: 1.1, k: 0.45 + Math.random() * 0.8 });
        }
        foam[i] = Math.min(1, foam[i]) * (1 - dt * (guiding ? 0.12 : foam[i] > 0.5 ? 0.38 : 0.55));
      }
    }
    // fine droplets thrown off wherever foamy water is moving fast (only drawn, they don't push back)
    spray(dt) {
      const D = this.drops, { x, y, vx, vy, foam, lone, h, A } = this, lean = clamp(1 - Math.abs(this.tBreak + 0.1 - this.t) / 0.75, 0, 1);
      if (lean > 0) for (let k = 0; k < 260 * lean && this.count; k++) {
        const i = (Math.random() * this.count) | 0; if (D.length > 900 || y[i] < h + A * 0.84 || x[i] < this.off - 40) continue;
        const c = Math.floor(x[i] / h) * this.ny + Math.floor(y[i] / h); if (this.type[c + 1] !== 0) continue;
        D.push({ x: x[i], y: y[i] + 2, vx: vx[i] * 0.45 - Math.random() * A * 0.9, vy: A * (0.15 + Math.random() * 0.75), r: 0.6 + Math.random() * 1.3, a: 0.35 + Math.random() * 0.5, k: 0.55 + Math.random() * 0.6 });
      }
      for (let k = 0; k < 70 && this.count; k++) {
        const i = (Math.random() * this.count) | 0, sp = Math.hypot(vx[i], vy[i]);
        if (D.length < 700 && lone[i] && foam[i] > 0.12 && sp > this.A * 1.3 && x[i] > this.off - 40) {
          const j = 0.28 * sp; D.push({ x: x[i], y: y[i], vx: vx[i] * 0.9 + (Math.random() - 0.5) * j, vy: vy[i] * 0.9 + Math.random() * j, r: 0.8 + Math.random() * Math.random() * 2.6, a: 1, k: 0.5 + Math.random() });
        }
      }
      for (let i = D.length - 1; i >= 0; i--) {
        const q = D[i]; q.vy -= this.g * 0.8 * dt; const drag = 1 - dt * (1.1 / q.r); q.vx *= drag; q.vy *= drag;
        q.x += q.vx * dt; q.y += q.vy * dt; q.a -= dt * q.k; if (q.a <= 0 || q.y < h) { D[i] = D[D.length - 1]; D.pop(); }
      }
    }
  }

  /* ================= how it looks ================= */
  const VS = `attribute vec2 p; varying vec2 uv; void main(){ uv=p*.5+.5; gl_Position=vec4(p,0.,1.); }`;
  const FS = `precision highp float; varying vec2 uv;
  uniform sampler2D A,B; uniform vec2 tex, px, span; uniform float t, crest, flipx, off;
  float h21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
  float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }
  float fbm(vec2 p){ float s=0.,a=.5; for(int i=0;i<4;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }
  // cell edges: the lacy net foam pulls itself into
  float lace(vec2 p){ vec2 i=floor(p),f=fract(p); float a=9.,b=9.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 g=vec2(x,y); vec2 o=vec2(h21(i+g),h21(i+g+17.3)); float d=length(g+o-f); if(d<a){b=a;a=d;}else if(d<b)b=d; } return b-a; }
  vec4 cub(sampler2D s, vec2 q){ q=q*tex-.5; vec2 f=fract(q); q-=f; vec2 f2=f*f,f3=f2*f;
    vec2 w0=f2-.5*(f3+f), w1=1.5*f3-2.5*f2+1., w3=.5*(f3-f2), w2=1.-w0-w1-w3; w0=(1.-3.*f+3.*f2-f3)/6.; w1=(4.-6.*f2+3.*f3)/6.; w2=(1.+3.*f+3.*f2-3.*f3)/6.; w3=f3/6.;
    vec2 g0=w0+w1,g1=w2+w3,h0=(q-.5+w1/g0)/tex,h1=(q+1.5+w3/g1)/tex;
    return g0.y*(g0.x*texture2D(s,vec2(h0.x,h0.y))+g1.x*texture2D(s,vec2(h1.x,h0.y)))+g1.y*(g0.x*texture2D(s,vec2(h0.x,h1.y))+g1.x*texture2D(s,vec2(h1.x,h1.y))); }
  float bayer(vec2 p){ vec2 a=mod(p,4.), b=mod(floor(p/2.),2.), c=mod(p,2.); return (4.*mod(c.x*2.+c.y*3.-4.*c.x*c.y,4.)+mod(b.x*2.+b.y*3.-4.*b.x*b.y,4.)+.5)/16.-.5; }
  vec3 ink(float k){ return k<.5?vec3(.027,.118,.200): k<1.5?vec3(.043,.212,.325): k<2.5?vec3(.063,.376,.475): k<3.5?vec3(.125,.580,.604): k<4.5?vec3(.353,.792,.733): vec3(.690,.941,.847); }
  void main(){
    vec2 cell=floor(gl_FragCoord.xy); vec2 q=uv; if(flipx>.5) q.x=1.-q.x; vec2 P=vec2(q.x*span.x+off, q.y*span.y);
    vec2 st=vec2(P.x/px.x, P.y/px.y);
    vec4 a=cub(A,st), b=cub(B,st); float d=a.r*2.; if(d<.47){ gl_FragColor=vec4(0.); return; }
    vec2 e=1.5/tex; vec2 gr=vec2(cub(A,st+vec2(e.x,0)).r-cub(A,st-vec2(e.x,0)).r, cub(A,st+vec2(0,e.y)).r-cub(A,st-vec2(0,e.y)).r);
    vec2 n=-gr/(length(gr)+.02); float under=a.b*240.; vec2 vel=(b.rg-.5)*2.; float sp=length(vel);
    float f1=fract(t*.7),f2=fract(t*.7+.5),mx=abs(f1*2.-1.); vec2 s1=P-vel*crest*3.*(f1-.5), s2=P-vel*crest*3.*(f2-.5)+37.;
    float tall=clamp(P.y/crest,0.,1.3), dz=bayer(cell), wob=fbm(P*.011+vec2(t*.12,0.));
    // flat bands of colour that follow the surface down, brighter toward the crest
    float tone=.80+3.3*smoothstep(.12,1.,tall)*exp(-under/95.)+1.5*exp(-under/16.)+(wob-.5)*1.3;
    float k=clamp(floor(tone+dz*.55+.5),0.,4.);
    // woodblock lines: thin contours sweeping along the wave, parallel to its surface
    float con=(under+wob*30.)/(15.+under*.10), line=fract(con), wide=.20+.16*tall;
    if(under>9. && line<wide && fbm(vec2(P.x*.012-t*.25,floor(con)*3.7))>.40) k=min(k+1.,4.);
    // a bright cap along anything facing up, dark underneath the lip
    float up=n.y; if(under<7. && up>-.1) k=5.; if(d<.80 && up<-.35) k=0.;
    vec3 c=ink(k);
    // foam in two flat shades, breaking up into round bubbles
    float fo=clamp(a.g,0.,1.), bub=mix(lace(s1*.045),lace(s2*.045),mx), nz=mix(fbm(s1*.05),fbm(s2*.05),mx);
    float f=fo*1.25+(nz-.5)*.85+(bub-.3)*.55-under/(70.+230.*fo);
    if(fo>.05 && f>.30) c=(f>.52+dz*.10 || under<8.)?vec3(.98,1.,.97):(f>.38?vec3(.729,.898,.910):vec3(.455,.749,.800));
    gl_FragColor=vec4(c,1.)*.95; }`;
  const PV = `attribute vec4 q; uniform vec2 span, res; uniform float flipx, off, dpr; varying float a; void main(){ float x=(q.x-off)/span.x; if(flipx>.5)x=1.-x; gl_Position=vec4(x*2.-1.,q.y/span.y*2.-1.,0.,1.); gl_Position.xy=(floor((gl_Position.xy*.5+.5)*res)+.5)/res*2.-1.; gl_PointSize=max(1.,floor(q.z*3.*dpr+.5)); a=q.w; }`;
  const PF = `precision mediump float; varying float a; void main(){ gl_FragColor=vec4(a>.45?vec3(.98,1.,.97):vec3(.55,.85,.86),1.)*.95; }`;   // droplets are square pixels

  function create(layer) {
    const cv = document.createElement('canvas'); cv.className = 'crab-sea'; cv.setAttribute('aria-hidden', 'true'); cv.hidden = true; layer.appendChild(cv);
    const gl = cv.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: false });
    if (!gl) { cv.remove(); return null; }
    const prog = (v, f) => { const p = gl.createProgram(); for (const [k, src] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(k); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); } gl.linkProgram(p); const u = {}; for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const a = gl.getActiveUniform(p, i).name; u[a] = gl.getUniformLocation(p, a); } return { p, u }; };
    const sea = prog(VS, FS), pts = prog(PV, PF), quad = gl.createBuffer(), pbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const mkTex = () => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; };
    const tA = mkTex(), tB = mkTex(), pd = new Float32Array(4 * 11000);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    let w = null, dir = 1, queue = [], W = 0, H = 0, span = [1, 1], dpr = 1, R = null, clock = 0, bank = 0; const STEP = 1 / 60;

    const begin = (d) => {
      W = innerWidth; H = innerHeight; dir = d; w = new Water(W, H, W > 700); dpr = 1 / (W > 700 ? 4 : 3);   // drawn small and scaled up, so its pixels match the crabs'
      span = [W, (w.ny - 2) * w.h]; cv.style.height = span[1] + 'px'; cv.width = Math.round(W * dpr); cv.height = Math.round(span[1] * dpr); cv.hidden = false;
      const rs = w.h / 2, rx = w.nx * 2, ry = w.ny * 2;
      R = { rs, rx, ry, d: new Float32Array(rx * ry), f: new Float32Array(rx * ry), u: new Float32Array(rx * ry), v: new Float32Array(rx * ry), a: new Uint8Array(rx * ry * 4), b: new Uint8Array(rx * ry * 4), dep: new Float32Array(rx * ry) };
    };
    // splat particles into small images the shader can read: density, foam, depth below the surface, velocity
    const raster = () => {
      const { rs, rx, ry, d, f, u, v, a, b, dep } = R, rad = w.h * 1.15, ir2 = 1 / (rad * rad), m = Math.ceil(rad / rs), vs = 1 / (w.A * 3);
      d.fill(0); f.fill(0); u.fill(0); v.fill(0);
      for (let i = 0; i < w.count; i++) {
        if (w.x[i] < w.off - 30) continue;
        const gx = w.x[i] / rs - 0.5, gy = (w.y[i] - w.h) / rs - 0.5, cx = Math.round(gx), cy = Math.round(gy), fo = w.foam[i], vx = w.vx[i], vy = w.vy[i];
        const ya = Math.max(0, cy - m), yb = Math.min(ry - 1, cy + m), xa = Math.max(0, cx - m), xb = Math.min(rx - 1, cx + m), q2 = rs * rs * ir2;
        for (let yy = ya; yy <= yb; yy++) { const ay = yy - gy, r0 = 1 - ay * ay * q2; if (r0 <= 0) continue; for (let xx = xa, c = yy * rx + xa; xx <= xb; xx++, c++) {
          const ax = xx - gx; let k = r0 - ax * ax * q2; if (k <= 0) continue; k *= k;
          d[c] += k; f[c] += k * fo; u[c] += k * vx; v[c] += k * vy;
        } }
      }
      const norm = 1 / 2.9;
      const xs = Math.max(0, ((w.off / rs) | 0) - 4);
      for (let xx = xs; xx < rx; xx++) { let acc = 0; for (let yy = ry - 1; yy >= 0; yy--) { const c = yy * rx + xx, den = d[c] * norm; acc = den > 0.45 ? acc + rs : den > 0.2 ? acc : acc * 0.6; dep[c] = acc; } }
      for (let yy = 0; yy < ry; yy++) for (let xx = xs; xx < rx; xx++) {
        const c = yy * rx + xx, k = c * 4, den = d[c], l = xx > 1 ? 2 : 0, r = xx < rx - 2 ? 2 : 0;
        a[k] = clamp(den * norm * 127.5, 0, 255); a[k + 1] = den > 0 ? clamp(f[c] / den * 255, 0, 255) : 0; a[k + 2] = clamp((dep[c] * 2 + dep[c - l] + dep[c + r]) / 4 / 240 * 255, 0, 255); a[k + 3] = 255;
        b[k] = den > 0 ? clamp(127.5 + u[c] / den * vs * 127.5, 0, 255) : 128; b[k + 1] = den > 0 ? clamp(127.5 + v[c] / den * vs * 127.5, 0, 255) : 128; b[k + 3] = 255;
      }
    };
    const draw = () => {
      if (!w) return;
      raster(); gl.viewport(0, 0, cv.width, cv.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      [[gl.TEXTURE0, tA, R.a], [gl.TEXTURE1, tB, R.b]].forEach(([s, t, data]) => { gl.activeTexture(s); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, R.rx, R.ry, 0, gl.RGBA, gl.UNSIGNED_BYTE, data); });
      const fl = dir > 0 ? 0 : 1; let u = sea.u; gl.useProgram(sea.p);
      gl.uniform1i(u.A, 0); gl.uniform1i(u.B, 1); gl.uniform2f(u.tex, R.rx, R.ry); gl.uniform2f(u.px, R.rx * R.rs, R.ry * R.rs); gl.uniform2f(u.span, span[0], span[1]); gl.uniform1f(u.t, clock); gl.uniform1f(u.crest, w.A); gl.uniform1f(u.flipx, fl); gl.uniform1f(u.off, w.off);
      gl.bindBuffer(gl.ARRAY_BUFFER, quad); let loc = gl.getAttribLocation(sea.p, 'p'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disableVertexAttribArray(loc);
      let k = 0;
      for (let i = 0; i < w.count; i++) if (w.lone[i] && w.x[i] > w.off - 20) { pd[k++] = w.x[i]; pd[k++] = w.y[i] - w.h; pd[k++] = w.h * 0.26; pd[k++] = 0.55; }
      for (const q of w.drops) { pd[k++] = q.x; pd[k++] = q.y - w.h; pd[k++] = q.r; pd[k++] = Math.min(1, q.a * 1.4) * 0.85; }
      if (k) { u = pts.u; gl.useProgram(pts.p); gl.uniform2f(u.span, span[0], span[1]); gl.uniform1f(u.flipx, fl); gl.uniform1f(u.off, w.off); gl.uniform1f(u.dpr, dpr); gl.uniform2f(u.res, cv.width, cv.height); gl.bindBuffer(gl.ARRAY_BUFFER, pbuf); gl.bufferData(gl.ARRAY_BUFFER, pd.subarray(0, k), gl.DYNAMIC_DRAW); loc = gl.getAttribLocation(pts.p, 'q'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.POINTS, 0, k / 4); gl.disableVertexAttribArray(loc); }
    };
    return {
      get active() { return !!w; }, get water() { return w; }, draw,
      send(d) { if (w) { if (queue.length < 3) queue.push(d); } else begin(d); },
      step(dt) {
        if (!w) return; clock += dt;
        // always the same small step, run as many times as the screen's frame rate needs, so the wave breaks the same everywhere
        bank = Math.min(bank + dt, 2.5 * STEP); while (bank >= STEP - 1e-4) { bank -= STEP; w.step(STEP); }
        const over = w.t > w.tBreak + 8 || w.count < 60 || (queue.length && w.t > w.tBreak + 4.2);
        if (over) { w = null; if (queue.length) begin(queue.shift()); else { cv.hidden = true; gl.clear(gl.COLOR_BUFFER_BIT); } }
      },
      // the water at a point on screen: how full (0..1) and its velocity in px per second
      at(sx, sy) {
        const x = (dir > 0 ? sx : W - sx) + w.off, y = H - sy + w.h, i = (x / w.h) | 0, j = (y / w.h) | 0;
        if (i < 1 || j < 1 || i >= w.nx - 1 || j >= w.ny - 1) return null;
        const c = i * w.ny + j, full = w.rho[c] / w.rest; if (full < 0.25) return null;
        return { full: Math.min(1, full), vx: dir * 0.5 * (w.u[c] + w.u[c + w.ny]), vy: -0.5 * (w.v[c] + w.v[c + 1]) };
      },
      clear() { queue.length = 0; },
    };
  }
  window.CrabWave = { create };
})();
