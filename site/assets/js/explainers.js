// Explainer scenes: codebook / vector quantization (2-D), the linear probe on two rings, clustering
// algorithms on a double helix, and kernels from random cells and random waves. Data come from
// site/data/*.json (written by `cbc report`); the codebook and random-feature demos compute live in the
// browser from those same data, with seeded random numbers.
import * as THREE from "three";
import { $, css, esc, pct, getJSON, pressed, reduce, nice, visibleLoop, makeRenderer, fit, orbit, lights, cellColor, ramp, PINK, TEAL, GLASS } from "./common.js";

// ------------------------------------------------------------------ small numerics
export function rng(seed) { // mulberry32: deterministic, so "New codebook" is reproducible per click count
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const gauss = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const d2 = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) { const t = a[j] - b[j]; s += t * t; } return s; };
export function nearest(C, x) { let b = 0, bd = Infinity; for (let j = 0; j < C.length; j++) { const d = d2(C[j], x); if (d < bd) { bd = d; b = j; } } return b; }
export function kmeans(X, k, r, iters = 30) { // k-means++ start, then Lloyd's iterations
  const C = [X[(r() * X.length) | 0].slice()], D = new Float64Array(X.length).fill(Infinity);
  while (C.length < k) {
    let tot = 0; for (let i = 0; i < X.length; i++) { D[i] = Math.min(D[i], d2(X[i], C[C.length - 1])); tot += D[i]; }
    let u = r() * tot, i = 0; while (i < X.length - 1 && (u -= D[i]) > 0) i++;
    C.push(X[i].slice());
  }
  const lab = new Int32Array(X.length);
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < X.length; i++) lab[i] = nearest(C, X[i]);
    const S = C.map((c) => c.map(() => 0)), n = new Int32Array(k);
    for (let i = 0; i < X.length; i++) { n[lab[i]]++; X[i].forEach((v, j) => (S[lab[i]][j] += v)); }
    let moved = 0;
    for (let j = 0; j < k; j++) if (n[j]) { const c = S[j].map((v) => v / n[j]); moved += d2(c, C[j]); C[j] = c; }
    if (moved < 1e-10) break;
  }
  for (let i = 0; i < X.length; i++) lab[i] = nearest(C, X[i]);
  return { C, lab };
}
const purity = (lab, y) => { const m = new Map(); lab.forEach((c, i) => { const v = m.get(c) || [0, 0]; v[y[i]]++; m.set(c, v); }); let s = 0; m.forEach((v) => (s += Math.max(...v))); return s / lab.length; };

// --------------------------------------------------------------- syntax highlighting
export function highlight(el) { // tiny Python highlighter for the code samples (no dependency)
  const src = el.textContent, re = /(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|\b(from|import|for|in|lambda|def|return|as|if|else|True|False|None)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g;
  let out = "", last = 0, m;
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index));
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "n";
    out += `<span class="tk-${cls}">${esc(m[0])}</span>`; last = re.lastIndex;
  }
  el.innerHTML = out + esc(src.slice(last));
}

// ================================================================= 2 · codebook
export async function codebook() {
  const K = await getJSON("site/data/kernel.json");
  const X = K.data, cv = $("vq"), ctx = cv.getContext("2d"), read = $("vqread");
  const ex = [Math.min(...X.map((p) => p[0])), Math.max(...X.map((p) => p[0])), Math.min(...X.map((p) => p[1])), Math.max(...X.map((p) => p[1]))];
  const pad = 0.35; ex[0] -= pad; ex[1] += pad; ex[2] -= pad; ex[3] += pad;
  const INK = "#06222e", PK = "#ff2e7e"; // the canvas is always drawn as light "paper", in both themes
  let k = 8, seed = 1, A, B, two = false, quant = false, qt = 0, probe = X[40].slice(), W = 0, H = 0, raster = null;
  const toPx = (p) => [((p[0] - ex[0]) / (ex[1] - ex[0])) * W, (1 - (p[1] - ex[2]) / (ex[3] - ex[2])) * H];
  const fromPx = (x, y) => [ex[0] + (x / W) * (ex[1] - ex[0]), ex[2] + (1 - y / H) * (ex[3] - ex[2])];
  const kB = () => Math.max(3, Math.round(k * 0.6));
  const err = (Cb) => Math.sqrt(X.reduce((s, x) => s + d2(x, Cb.C[nearest(Cb.C, x)]), 0) / X.length);
  function build() {
    A = kmeans(X, k, rng(seed)); B = kmeans(X, kB(), rng(seed + 7919));
    A.err = err(A); B.err = err(B); raster = null; draw();
  }
  function rasterize() { // label of every 3x3-pixel block, for cells and their edges
    const s = 3, nx = Math.ceil(W / s), ny = Math.ceil(H / s), la = new Int16Array(nx * ny), lb = new Int16Array(nx * ny);
    for (let gy = 0; gy < ny; gy++) for (let gx = 0; gx < nx; gx++) { const p = fromPx(gx * s + 1, gy * s + 1); la[gy * nx + gx] = nearest(A.C, p); lb[gy * nx + gx] = nearest(B.C, p); }
    raster = { s, nx, ny, la, lb };
  }
  function draw() {
    const dpr = Math.min(devicePixelRatio, 2), r = cv.getBoundingClientRect();
    if (Math.abs(r.width - W) > 1 || !raster) { W = r.width; H = r.width * 0.72; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px"; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); rasterize(); }
    const { s, nx, ny, la, lb } = raster, ca = nearest(A.C, probe), cb = nearest(B.C, probe);
    ctx.fillStyle = "#f7fbfd"; ctx.fillRect(0, 0, W, H);
    for (let gy = 0; gy < ny; gy++) for (let gx = 0; gx < nx; gx++) {
      const a = la[gy * nx + gx], inA = a === ca, inB = two && lb[gy * nx + gx] === cb;
      ctx.fillStyle = cellColor(a); ctx.globalAlpha = inA && inB ? 0.95 : inA ? 0.8 : inB ? 0.5 : 0.3;
      ctx.fillRect(gx * s, gy * s, s, s);
    }
    ctx.globalAlpha = 1;
    const edges = (L, color, dash) => {
      ctx.fillStyle = color;
      for (let gy = 0; gy < ny; gy++) for (let gx = 0; gx < nx; gx++) {
        const v = L[gy * nx + gx];
        if ((gx + 1 < nx && L[gy * nx + gx + 1] !== v) || (gy + 1 < ny && L[(gy + 1) * nx + gx] !== v)) if (!dash || (gx + gy) % 3) ctx.fillRect(gx * s + 1, gy * s + 1, 1.6, 1.6);
      }
    };
    edges(la, "rgba(6,34,46,.55)", false);
    if (two) edges(lb, PK, true);
    // data points: in quantize mode they slide to their codeword
    const e = reduce ? (quant ? 1 : 0) : 1 - (1 - qt) ** 3;
    ctx.fillStyle = "rgba(6,34,46,.55)";
    for (let i = 0; i < X.length; i += 2) {
      const c = A.C[A.lab[i]], p = [X[i][0] + (c[0] - X[i][0]) * e, X[i][1] + (c[1] - X[i][1]) * e], [px, py] = toPx(p);
      ctx.fillRect(px - 1, py - 1, 2.2, 2.2);
    }
    // codewords
    A.C.forEach((c, j) => {
      const [px, py] = toPx(c); ctx.beginPath(); ctx.arc(px, py, j === ca ? 10 : 8, 0, 2 * Math.PI);
      ctx.fillStyle = j === ca ? INK : "#fff"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = INK; ctx.stroke();
      ctx.fillStyle = j === ca ? "#fff" : INK; ctx.font = "600 10px Inter, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(String(j), px, py + 0.5);
    });
    if (two) B.C.forEach((c, j) => { const [px, py] = toPx(c); ctx.save(); ctx.translate(px, py); ctx.rotate(Math.PI / 4); ctx.fillStyle = j === cb ? PK : "#fff"; ctx.strokeStyle = PK; ctx.lineWidth = 2; ctx.fillRect(-6, -6, 12, 12); ctx.strokeRect(-6, -6, 12, 12); ctx.restore(); });
    // the probe location and its quantization error
    const [qx, qy] = toPx(probe), [cx, cy] = toPx(A.C[ca]);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = INK; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(cx, cy); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(qx, qy, 6, 0, 2 * Math.PI); ctx.fillStyle = PK; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
    readout(ca, cb);
  }
  const boxes = (n, on, color) => `<span class="onehot">${Array.from({ length: n }, (_, j) => `<i class="${j === on ? "on" : ""}" style="${j === on ? `background:${color}` : ""}">${j === on ? 1 : 0}</i>`).join("")}</span>`;
  function readout(ca, cb) {
    const c = A.C[ca], e = Math.sqrt(d2(probe, c));
    read.innerHTML =
      `<div><span class="tag">Location x</span> (${probe[0].toFixed(2)}, ${probe[1].toFixed(2)})</div>` +
      `<div><span class="tag">Nearest codeword</span> #${ca} at (${c[0].toFixed(2)}, ${c[1].toFixed(2)}): x is in Voronoi cell ${ca} of ${k}</div>` +
      `<div><span class="tag">Code${two ? " A" : ""}</span> ${ca} &nbsp;→ one-hot ${boxes(k, ca, "var(--ink)")}</div>` +
      (two ? `<div><span class="tag">Code B</span> ${cb} &nbsp;→ one-hot ${boxes(kB(), cb, "var(--pink)")}</div><div><span class="tag">Stacked code</span> [A | B]: ${k + kB()} entries, two of them 1. The point sits where cell ${ca} of A overlaps cell ${cb} of B.</div>` : "") +
      `<div><span class="tag">Quantization error</span> ‖x − codeword‖ = ${e.toFixed(2)}; average over the data ${A.err.toFixed(2)}${two ? ` (B, with ${kB()} codewords: ${B.err.toFixed(2)})` : ""}</div>`;
  }
  const move = (ev) => { const r = cv.getBoundingClientRect(); probe = fromPx(ev.clientX - r.left, ev.clientY - r.top); draw(); };
  cv.addEventListener("pointermove", move); cv.addEventListener("pointerdown", move);
  cv.tabIndex = 0;
  cv.addEventListener("keydown", (ev) => { const st = 0.08, m = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, st], ArrowDown: [0, -st] }[ev.key]; if (!m) return; ev.preventDefault(); probe = [probe[0] + m[0], probe[1] + m[1]]; draw(); });
  $("vqk").addEventListener("input", (ev) => { k = +ev.target.value; $("vqkv").textContent = k; ev.target.style.setProperty("--fill", ((k - 2) / 22) * 100 + "%"); build(); });
  $("vqk").style.setProperty("--fill", ((k - 2) / 22) * 100 + "%");
  $("vqnew").addEventListener("click", () => { seed++; build(); });
  $("vq2").addEventListener("click", (ev) => { two = !two; ev.currentTarget.setAttribute("aria-pressed", String(two)); draw(); });
  $("vqq").addEventListener("click", (ev) => {
    quant = !quant; ev.currentTarget.setAttribute("aria-pressed", String(quant));
    const t0 = performance.now(), from = qt, to = quant ? 1 : 0;
    const step = (t) => { const u = Math.min(1, (t - t0) / 700); qt = from + (to - from) * u; draw(); if (u < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  });
  new ResizeObserver(() => { raster = null; draw(); }).observe(cv.parentElement);
  build();
}

// ============================================================ 2b · four ways to code one point (1-D)
// One-hot, triangle, Gaussian bump and softmax codes of a point on a line with five fixed codewords. Each row
// draws the selected codeword's score as a function of position, plus all five scores at the current point.
export function softcodes() {
  const cv = $("sc"), ctx = cv.getContext("2d"), read = $("scread"), wIn = $("scw");
  const C = [0.1, 0.27, 0.43, 0.7, 0.88], X0 = -0.05;
  let X1 = 1.0;
  const INK = "#06222e", PK = "#ff2e7e", MUT = "#9aa9b0";
  const ROWS = [["onehot", "one-hot", INK], ["tri", "triangle code", PK], ["gauss", "Gaussian bump", "#e8710a"], ["softmax", "softmax", "#c0587e"]];
  let x = 0.33, sel = 2, W = 0, H = 0, far = false, keep = 0.33;
  const width = () => 0.02 * Math.pow(10, (+wIn.value / 100) * 1.4); // 0.02 .. 0.5
  function codes(p) {
    const d = C.map((c) => Math.abs(p - c)), mean = d.reduce((a, b) => a + b, 0) / d.length, w = width();
    const near = d.indexOf(Math.min(...d)), g = d.map((v) => Math.exp(-(v * v) / (2 * w * w)));
    const lg = d.map((v) => -(v * v) / (2 * w * w)), mx = Math.max(...lg), e = lg.map((v) => Math.exp(v - mx)), se = e.reduce((a, b) => a + b, 0);
    return { onehot: d.map((_, j) => +(j === near)), tri: d.map((v) => Math.max(0, mean - v)), gauss: g, softmax: e.map((v) => v / se), near };
  }
  const px = (v) => 16 + ((v - X0) / (X1 - X0)) * (W - 16 - 150);
  function draw() {
    const dpr = Math.min(devicePixelRatio, 2), r = cv.getBoundingClientRect();
    if (Math.abs(r.width - W) > 1) { W = r.width; H = 330; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px"; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    ctx.fillStyle = "#f7fbfd"; ctx.fillRect(0, 0, W, H);
    // axis with codewords and the point
    const ay = 34;
    ctx.strokeStyle = MUT; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(px(X0), ay); ctx.lineTo(px(X1), ay); ctx.stroke();
    ctx.font = "600 10px Inter, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    C.forEach((c, j) => { ctx.beginPath(); ctx.arc(px(c), ay, j === sel ? 10 : 8, 0, 2 * Math.PI); ctx.fillStyle = j === sel ? INK : "#fff"; ctx.fill(); ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.stroke(); ctx.fillStyle = j === sel ? "#fff" : INK; ctx.fillText(String(j + 1), px(c), ay + 0.5); });
    ctx.beginPath(); ctx.arc(px(x), ay, 7, 0, 2 * Math.PI); ctx.fillStyle = PK; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = INK; ctx.textAlign = "left"; ctx.font = "500 10px Inter, sans-serif"; ctx.fillText("drag the pink point; click a codeword to plot its score", px(X0), 10);
    // one row per code: the selected codeword's score along the line, and all five scores at the point
    const top = 62, rh = 66, cur = codes(x);
    ROWS.forEach(([key, label, col], i) => {
      const y0 = top + i * rh, y1 = y0 + rh - 18, xs = [], N = 240;
      for (let t = 0; t <= N; t++) { const p = X0 + ((X1 - X0) * t) / N; xs.push([p, codes(p)[key][sel]]); }
      const vmax = key === "tri" ? Math.max(...xs.map((q) => q[1]), 1e-9) : 1, Y = (v) => y1 - (v / vmax) * (y1 - y0 - 4);
      ctx.strokeStyle = "#dde6ea"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(X0), y1); ctx.lineTo(px(X1), y1); ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); xs.forEach(([p, v], t) => (t ? ctx.lineTo(px(p), Y(v)) : ctx.moveTo(px(p), Y(v)))); ctx.stroke();
      ctx.setLineDash([3, 3]); ctx.strokeStyle = PK; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(x), y0); ctx.lineTo(px(x), y1); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = INK; ctx.font = "600 11px Inter, sans-serif"; ctx.fillText(label + `: codeword ${sel + 1}'s score`, px(X0), y0 + 2);
      // bars for all five codewords at the current point
      const bx = W - 140, bw = 20, vm = key === "tri" ? Math.max(...cur.tri, 1e-9) : 1;
      cur[key].forEach((v, j) => { const h = (v / vm) * (y1 - y0 - 8); ctx.fillStyle = j === sel ? col : "#b9c7cd"; ctx.fillRect(bx + j * (bw + 6), y1 - h, bw, Math.max(h, 1)); ctx.fillStyle = INK; ctx.font = "500 9px Inter, sans-serif"; ctx.textAlign = "center"; ctx.fillText(String(j + 1), bx + j * (bw + 6) + bw / 2, y1 + 8); ctx.textAlign = "left"; });
    });
    const f = (a) => "(" + a.map((v) => v.toFixed(2)).join(", ") + ")";
    read.innerHTML = `<div><span class="tag">Point</span> x = ${x.toFixed(2)}; nearest codeword ${cur.near + 1}; width w = ${width().toFixed(2)}</div>` +
      `<div><span class="tag">One-hot</span> ${f(cur.onehot)}</div><div><span class="tag">Triangle</span> ${f(cur.tri)}</div>` +
      `<div><span class="tag">Gaussian bump</span> ${f(cur.gauss)}</div><div><span class="tag">Softmax</span> ${f(cur.softmax)} (sums to 1)</div>`;
    $("scwv").textContent = width().toFixed(2);
  }
  const pos = (ev) => { const r = cv.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  let drag = false;
  cv.addEventListener("pointerdown", (ev) => {
    const [mx, my] = pos(ev), hit = C.findIndex((c) => Math.abs(px(c) - mx) < 12 && Math.abs(my - 34) < 14);
    if (hit >= 0) { sel = hit; draw(); return; }
    drag = true; cv.setPointerCapture(ev.pointerId); x = Math.min(X1, Math.max(X0, X0 + ((mx - 16) / (W - 166)) * (X1 - X0))); draw();
  });
  cv.addEventListener("pointermove", (ev) => { if (!drag) return; const [mx] = pos(ev); x = Math.min(X1, Math.max(X0, X0 + ((mx - 16) / (W - 166)) * (X1 - X0))); draw(); });
  cv.addEventListener("pointerup", () => (drag = false));
  cv.tabIndex = 0;
  cv.addEventListener("keydown", (ev) => { const m = { ArrowLeft: -0.01, ArrowRight: 0.01 }[ev.key]; if (!m) return; ev.preventDefault(); x = Math.min(X1, Math.max(X0, x + m)); draw(); });
  wIn.addEventListener("input", () => { wIn.style.setProperty("--fill", wIn.value + "%"); draw(); });
  wIn.style.setProperty("--fill", wIn.value + "%");
  $("scfar").addEventListener("click", (ev) => { far = !far; if (far) { keep = x; X1 = 1.55; x = 1.5; } else { X1 = 1.0; x = keep; } ev.currentTarget.setAttribute("aria-pressed", String(far)); draw(); });
  new ResizeObserver(() => { W = 0; draw(); }).observe(cv.parentElement);
  draw();
}

// ============================================================ 4 · linear probe
export async function probe() {
  const P = await getJSON("site/data/probe.json");
  const canvas = $("pr"), el = canvas.parentElement;
  const renderer = makeRenderer(canvas), scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100); camera.position.set(9, 6.5, 9);
  const controls = orbit(camera, canvas, 0.7); fit(renderer, camera, el); lights(scene);
  canvas.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown Shift+ArrowLeft Shift+ArrowRight");
  const S = 7, H = 2.2, G = P.grid;
  const X = (x) => ((x - P.extent[0]) / (P.extent[1] - P.extent[0]) - 0.5) * S;
  const Z = (y) => -((y - P.extent[2]) / (P.extent[3] - P.extent[2]) - 0.5) * S;
  const squash = (s) => Math.tanh(s / 2.5) * H;
  const n = P.points.length, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  P.points.forEach(([x, y], i) => { pos[3 * i] = X(x); pos[3 * i + 2] = Z(y); (P.y[i] ? PINK : TEAL).toArray(col, 3 * i); });
  const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pos, 3)); pg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.11, vertexColors: true })));
  const sg = new THREE.PlaneGeometry(S, S, G - 1, G - 1); sg.rotateX(-Math.PI / 2);
  const surf = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: 0x9fd8ea, transparent: true, opacity: 0.28, side: THREE.DoubleSide, roughness: 0.8, depthWrite: false }));
  const wire = new THREE.LineSegments(new THREE.WireframeGeometry(sg), new THREE.LineBasicMaterial({ color: 0x9fd8ea, transparent: true, opacity: 0.15 }));
  scene.add(surf, wire);
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(S * 1.05, S * 1.05), new THREE.MeshBasicMaterial({ color: 0xbfcfd6, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }));
  plane.rotation.x = -Math.PI / 2; scene.add(plane);
  // floor texture: the single clustering's cells (shown in "one clustering" mode)
  const has1 = !!P.one_cells, cvT = document.createElement("canvas"); cvT.width = cvT.height = G * 4;
  if (has1) { const c2 = cvT.getContext("2d"); for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) { c2.fillStyle = cellColor(P.one_cells[g * G + k]); c2.fillRect(k * 4, (G - 1 - g) * 4, 4, 4); } }
  const tex = new THREE.CanvasTexture(cvT); tex.colorSpace = THREE.SRGBColorSpace;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(S, S), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthWrite: false }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -H - 0.05; scene.add(floor);
  const pick = new THREE.Mesh(new THREE.PlaneGeometry(S * 2, S * 2), new THREE.MeshBasicMaterial({ visible: false })); pick.rotation.x = -Math.PI / 2; scene.add(pick);
  const marker = new THREE.Mesh(new THREE.SphereGeometry(0.13, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffffff })); marker.visible = false; scene.add(marker);
  const modes = has1 ? ["raw", "one", "code"] : ["raw", "code"];
  if (!has1) document.querySelector('#prmode [data-m="one"]')?.remove();
  document.querySelectorAll('[data-n="probeblocks"]').forEach((e) => (e.textContent = P.tags ? P.tags.length : "many"));
  const heights = (m) => ({ pts: P[m + "_pts"].map(squash), grid: P[m + "_grid"].map(squash) });
  const H0 = Object.fromEntries(modes.map((m) => [m, heights(m)]));
  let mode = "raw", lift = 1, cur = 1, from = null, shown = { pts: H0.raw.pts.slice(), grid: H0.raw.grid.slice() }, sel = -1;
  const pcx = (P.extent[0] + P.extent[1]) / 2, pcy = (P.extent[2] + P.extent[3]) / 2; // points in angle order, for Shift + arrows
  const ringOrder = Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => Math.atan2(P.points[a][1] - pcy, P.points[a][0] - pcx) - Math.atan2(P.points[b][1] - pcy, P.points[b][0] - pcx));
  let ringAt = -1;
  function apply() {
    for (let i = 0; i < n; i++) pos[3 * i + 1] = shown.pts[i] * lift;
    pg.attributes.position.needsUpdate = true;
    const p = sg.attributes.position;
    for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) p.setY(g * G + k, shown.grid[(G - 1 - g) * G + k] * lift);
    p.needsUpdate = true; wire.geometry.dispose(); wire.geometry = new THREE.WireframeGeometry(sg);
    if (sel >= 0) marker.position.set(pos[3 * sel], pos[3 * sel + 1] + 0.05, pos[3 * sel + 2]);
  }
  const TXT = {
    raw: () => `Linear model on the raw inputs (2 columns): test accuracy ${pct(P.acc_raw)}, no better than guessing.`,
    one: () => `Linear model on one clustering (${nice(P.one_tag)}): one weight per cell, so the surface is ${P.one_cells ? new Set(P.one_cells).size : 8} flat steps. Test accuracy ${pct(P.acc_one)}: cells that hold both rings get an in-between score.`,
    code: () => `Linear model on all ${P.tags ? P.tags.length : ""} clusterings (${P.n_cols.toLocaleString()} columns): test accuracy ${pct(P.acc_code)} on points it never saw.`,
  };
  function setMode(m) {
    from = { pts: shown.pts.slice(), grid: shown.grid.slice() }; mode = m; cur = reduce ? 1 : 0;
    $("pracc").textContent = TXT[m]();
    floor.material.opacity = m === "one" ? 0.9 : 0;
    if (sel >= 0) explain(sel);
  }
  function explain(i) {
    sel = i; ringAt = ringOrder.indexOf(i); marker.visible = true; marker.position.set(pos[3 * i], pos[3 * i + 1] + 0.05, pos[3 * i + 2]);
    const ring = P.y[i] ? "inner ring" : "outer ring";
    if (mode === "raw") { $("prsum").innerHTML = `<b>This point (${ring})</b>: score = w₁·x + w₂·y + b = <b>${P.raw_pts[i].toFixed(2)}</b>. Every point gets a score from the same tilted plane.`; return; }
    if (mode === "one") { $("prsum").innerHTML = `<b>This point (${ring})</b> is in cell ${P.cell[i][P.tags.indexOf(P.one_tag)]} of ${esc(nice(P.one_tag))}: score = b + weight of that cell = <b>${P.one_pts[i].toFixed(2)}</b>. Every point in the cell gets this same score.`; return; }
    const terms = P.contrib[i].map((v, j) => [v, j]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
    const top = terms.slice(0, 6), rest = terms.slice(6).reduce((s, t) => s + t[0], 0), lim = Math.max(...terms.map((t) => Math.abs(t[0])), Math.abs(rest), 0.01);
    const bar = (v, label) => `<div class="term-row"><span class="lbl">${label}</span><span class="track"><i style="left:${v < 0 ? 50 - (50 * -v) / lim : 50}%;width:${(50 * Math.abs(v)) / lim}%;background:${v > 0 ? "var(--pink)" : "var(--teal)"}"></i></span><span class="val">${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}</span></div>`;
    const total = P.code_pts ? P.code_pts[i] : P.intercept + P.contrib[i].reduce((a, b) => a + b, 0); // the model's own score; the terms are rounded
    $("prsum").innerHTML = `<b>This point (${ring})</b>: score = b + one term per clustering = <b>${total.toFixed(2)}</b> (${total > 0 ? "inner" : "outer"}).` +
      top.map(([v, j]) => bar(v, esc(nice(P.tags[j])) + (P.soft[j] ? " (graded)" : `, cell ${P.cell[i][j]}`))).join("") +
      bar(rest, `${terms.length - 6} other clusterings`) + bar(P.intercept, "intercept b") +
      `<p class="tag">Pink terms push up, towards "inner"; teal terms push down, towards "outer". Graded codes add a weighted mix of cell weights rather than one cell's weight. No single clustering decides; their weights add up.</p>`;
  }
  $("prmode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; pressed($("prmode"), b); setMode(b.dataset.m); });
  $("prlift").addEventListener("input", (e) => { lift = +e.target.value; e.target.style.setProperty("--fill", lift * 100 + "%"); apply(); });
  $("prlift").style.setProperty("--fill", "100%");
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  // Keyboard alternative to hovering: walk the points around the rings, in angle order (ringOrder, declared above).
  canvas.addEventListener("keydown", (e) => {
    if (!e.shiftKey || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
    e.preventDefault();
    const dir = e.key === "ArrowRight" ? 1 : -1;
    ringAt = ringAt < 0 ? (dir > 0 ? 0 : n - 1) : (ringAt + dir + n) % n;
    explain(ringOrder[ringAt]);
  });
  const hover = (e) => {
    const r = canvas.getBoundingClientRect(); mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    let best = -1, bd = 0.1; // nearest point to the ray, in screen-independent world units
    for (let i = 0; i < n; i++) { const v = new THREE.Vector3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]), d = ray.ray.distanceSqToPoint(v); if (d < bd) { bd = d; best = i; } }
    if (best >= 0) explain(best);
  };
  canvas.addEventListener("pointermove", (e) => { if (e.buttons === 0) hover(e); });
  canvas.addEventListener("pointerup", hover);
  setMode("raw"); cur = 1; apply();
  visibleLoop(el, () => {
    if (from && cur < 1) {
      cur = Math.min(1, cur + 0.04); const e = 1 - (1 - cur) ** 3, tgt = H0[mode];
      for (let i = 0; i < n; i++) shown.pts[i] = from.pts[i] + (tgt.pts[i] - from.pts[i]) * e;
      for (let i = 0; i < shown.grid.length; i++) shown.grid[i] = from.grid[i] + (tgt.grid[i] - from.grid[i]) * e;
      apply();
    }
    controls.update(); renderer.render(scene, camera);
  });
}

// ======================================================= 5 · algorithms + helix
const CARDS = [
  ["kmeans", "kmeans:k=8:s=0", "k-means", "centroid", "Cells are the Voronoi cells of k centres: compact, roughly round and of similar size. It also gives a graded code, the triangle code (section 10).", "k = 8, 32, 128, 512"],
  ["bisecting", "bisecting:k=16", "Bisecting k-means", "divisive", "Split the biggest cell in two with 2-means, and repeat. Cells nest like the leaves of a tree and vary in size.", "k = 16, 64, 256"],
  ["gmm", "gmm:k=8", "Gaussian mixture", "soft", "Each cluster is a Gaussian bump with its own spread along each axis. A point gets a probability for every cluster (a soft code).", "k = 8, 32"],
  ["ward", "ward:k=16", "Ward (agglomerative)", "bottom-up", "Start with every point alone. Repeatedly merge the two clusters whose merge adds the least within-cluster variance. Cut the tree at k.", "k = 16, 64, 256"],
  ["birch", "birch:k=32", "BIRCH", "hierarchical", "Summarise the data in one pass into many tiny sub-clusters (a CF-tree), then merge those. Built for large data.", "k = 32, 128"],
  ["spectral", "spectral:k=16", "Spectral", "graph", "Link each point to its nearest neighbours and cut the graph where links are sparse. Cells follow curved, connected shapes.", "k = 16, 64"],
  ["hdbscan", "hdbscan:mcs=15", "HDBSCAN", "density", "Clusters are regions denser than their surroundings. It picks its own number of cells, and sparse points share a 'noise' cell.", "min. cluster size 10, 40"],
  ["rp-kmeans", "rp-kmeans:k=16:m=0", "Random-projection k-means", "random views", "k-means on a random low-dimensional 'shadow' of the data (see below). Cells are slabs along the directions the shadow drops.", "4 shadows of 6 dims, k = 64"],
  ["marginal", null, "Per-feature bins", "axis-aware (new)", "1-D k-means on each original feature alone, cutting it into a few intervals. A linear read-out on these is an additive model (a GAM).", "extended bank only"],
  ["subspace", null, "Feature-triple k-means", "axis-aware (new)", "k-means on random sets of 3 original features, so its cells can capture interactions among a few features, as a shallow tree does.", "extended bank only"],
];

function thumb(T, tag, fam) { // a clustering's cells on the spirals plane, from tower.json (or a schematic)
  const cv = document.createElement("canvas"), N = 120; cv.width = cv.height = N; const c = cv.getContext("2d");
  const i = tag ? T.tags.indexOf(tag) : -1, G = T.grid;
  if (i >= 0) {
    const L = T.labels[i], s = N / G;
    for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) { c.fillStyle = cellColor(L[(G - 1 - g) * G + k]); c.fillRect(k * s, (G - 1 - g) * s, s + 0.5, s + 0.5); }
  } else if (fam === "marginal") { // bins of one feature: stripes; of the other: a second set of stripes
    const xs = T.points.map((p) => p[0]).sort((a, b) => a - b), q = (u) => xs[Math.floor(u * (xs.length - 1))];
    const cut = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875].map(q), X = (x) => ((x - T.extent[0]) / (T.extent[1] - T.extent[0])) * N;
    let x0 = 0; [...cut, T.extent[1]].forEach((x, j) => { c.fillStyle = GLASS[j % GLASS.length]; c.fillRect(x0, 0, X(x) - x0 + 0.5, N / 2); c.fillRect(0, N / 2 + j * (N / 16), N, N / 16 + 0.5); x0 = X(x); });
    c.fillStyle = "#06222e"; c.font = "600 10px Inter"; c.fillText("feature 1", 4, 12); c.fillText("feature 2", 4, N / 2 + 12);
  } else { // three of many features: slabs that ignore the rest
    for (let j = 0; j < 6; j++) { c.fillStyle = GLASS[(j * 5) % GLASS.length]; c.beginPath(); c.moveTo(j * 24 - 30, N); c.lineTo(j * 24 + 30, 0); c.lineTo(j * 24 + 54, 0); c.lineTo(j * 24 - 6, N); c.fill(); }
    c.fillStyle = "#06222e"; c.font = "600 10px Inter"; c.fillText("uses x₂, x₅, x₉ only", 4, 12);
  }
  return cv;
}

export async function families(R, sceneReady = Promise.resolve()) {
  const [D, T] = await Promise.all([getJSON("site/data/helix.json"), getJSON("site/data/tower.json").catch(() => null)]);
  // ---- cards
  const abl = R.ablation || {}, ext = R.extensions;
  const extNote = (fam) => {
    if (!ext) return "";
    const c = fam === "marginal" ? "scf+marginal" : "scf+subspace", rows = Object.values(ext.rows).filter((r) => r[c] != null && r.scf != null), d = rows.map((r) => r[c] - r.scf);
    const m = (100 * d.reduce((a, b) => a + b, 0)) / d.length;
    return rows.length ? `Add it to the bank: better on ${d.filter((v) => v > 0.001).length} of ${rows.length} datasets, mean ${m >= 0 ? "+" : "−"}${Math.abs(m).toFixed(1)} points.` : "";
  };
  const B = R.bank || {}, ks = (v) => (Array.isArray(v) ? v : [v]).join(", ");
  const cfgText = (fam, dflt) => { // the settings shown on each card come from the bank itself (site/data/results.json)
    const b = B[fam]; if (!b) return dflt;
    if (fam === "rp-kmeans") return `${b.n_members} shadows of ${b.dim} dims, k = ${b.k}`;
    if (fam === "marginal") return `${b.k} intervals per feature · extended bank only`;
    if (fam === "subspace") return `${b.n_members} random sets of ${b.dim} features, k = ${b.k} · extended bank only`;
    if (b.min_cluster_sizes) return `min. cluster size ${ks(b.min_cluster_sizes)}`;
    return b.ks ? `k = ${ks(b.ks)}` : dflt;
  };
  $("fams").innerHTML = "";
  CARDS.forEach(([fam, tag, name, kind, what, cfg0]) => {
    const cfg = cfgText(fam, cfg0);
    const a = abl["drop:" + fam], el = document.createElement("article");
    el.className = "fam" + (kind.includes("new") ? " new" : "");
    const pts = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(1)}`, at = abl["drop:kmeans-tri"];
    const note = fam === "marginal" || fam === "subspace" ? extNote(fam) : a !== undefined ? (fam === "kmeans" && at !== undefined ? `Leave out its one-hot cells: mean score ${pts(a)} points; leave out its graded code: ${pts(at)}` : `Leave it out of the bank: mean score ${pts(a)} points`) + `${R.ablation_n ? ` (${R.ablation_n} datasets)` : ""}.` : "";
    el.innerHTML = `<div class="th"></div><div><h4>${esc(name)} <span class="chip">${esc(kind)}</span></h4><p>${esc(what)}</p><p class="tag">${esc(cfg)}${note ? " · " + esc(note) : ""}</p></div>`;
    if (T) el.querySelector(".th").appendChild(thumb(T, tag, fam));
    $("fams").appendChild(el);
  });
  // ---- helix scene
  const canvas = $("hx"), el = canvas.parentElement, scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100); camera.position.set(5.2, 2.6, 5.2);
  const n = D.points.length, base = new Float32Array(n * 3), pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  D.points.forEach(([x, y, z], i) => { base[3 * i] = x; base[3 * i + 1] = z; base[3 * i + 2] = y; });
  pos.set(base);
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.075, vertexColors: true })));
  const planeMesh = new THREE.Mesh(new THREE.PlaneGeometry(5, 5), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
  scene.add(planeMesh);
  const c = new THREE.Color(), acc = D.layer_acc || {}, pur = D.layer_purity || {}, cells = D.layer_cells || {};
  const tags = Object.keys(D.layers).sort((a, b) => ((cells[a] || 0) > 8) - ((cells[b] || 0) > 8)); // the 4-cell budget first, the fine k-means last
  const PROB = `<span><i class="sw" style="background:var(--teal)"></i>teal coil</span><span><i class="sw" style="background:#d9e4e8"></i>unsure</span><span><i class="sw" style="background:var(--pink)"></i>pink coil</span><span>colour = predicted probability</span>`;
  const CELLS = `<span>colours = cells (not classes)</span>`;
  let target = base, anim = 0, rp = null;
  function project() { // a random plane through the origin; k-means with 4 cells on the 2-D shadow
    const r = rng((Math.random() * 1e9) | 0), a = [gauss(r), gauss(r), gauss(r)], b = [gauss(r), gauss(r), gauss(r)];
    const nrm = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); }, u = nrm(a), dot = b.reduce((s, x, j) => s + x * u[j], 0), v = nrm(b.map((x, j) => x - dot * u[j]));
    const Z = D.points.map(([x, y, z]) => [x * u[0] + z * u[1] + y * u[2], x * v[0] + z * v[1] + y * v[2]]);
    const km = kmeans(Z, 4, r), P = new Float32Array(n * 3);
    Z.forEach(([s, t], i) => { for (let j = 0; j < 3; j++) P[3 * i + j] = s * u[j] + t * v[j]; });
    planeMesh.lookAt(new THREE.Vector3(...u).cross(new THREE.Vector3(...v)));
    rp = { P, lab: km.lab, purity: purity(km.lab, D.y) };
  }
  const mass = D.stack_mass || {}, top2 = Object.entries(mass).sort((a, b) => b[1] - a[1]).slice(0, 2);
  const modes = [
    ["True coils", () => (i) => (D.y[i] ? PINK : TEAL), () => "Colours: the two coils (the classes).", `<span><i class="sw" style="background:var(--teal)"></i>teal coil</span><span><i class="sw" style="background:var(--pink)"></i>pink coil</span>`],
    ["Logistic regression", () => (i) => ramp(D.p_linear[i], c), () => `Logistic regression on (x, y, z): test accuracy ${pct(D.acc_linear)}. A flat cut can't follow a coil.`, PROB],
    ...tags.map((t) => [nice(t), () => (i) => c.set(cellColor(D.layers[t][i])),
      () => `${nice(t)}: ${cells[t] || ""} cells, ${pur[t] !== undefined ? pct(pur[t]) : "–"} of points sit in a cell whose majority is their own coil. A read-out on this clustering alone: test accuracy ${acc[t] !== undefined ? pct(acc[t]) : "–"}.`, CELLS]),
    ["Random projection", () => { project(); target = rp.P; return (i) => c.set(cellColor(rp.lab[i])); },
      () => `The points flattened onto a random plane, then k-means with 4 cells on that 2-D shadow: purity ${pct(rp.purity)}. Click again for another random plane. Each shadow gives different cells.`, CELLS],
    ["Stacked read-out", () => (i) => ramp(D.p_scf[i], c),
      () => `One linear read-out on all the 4-cell clusterings together: test accuracy ${pct(D.acc_scf)}. ${top2.length ? `It puts ${pct(top2.reduce((s, x) => s + x[1], 0))} of its weight on ${top2.map((x) => nice(x[0])).join(" and ")}.` : ""}`, PROB],
  ];
  const box = $("hxmodes");
  box.innerHTML = modes.map(([name], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${esc(name)}</button>`).join("");
  const paint = (k) => {
    target = base; const f = modes[k][1]();
    for (let i = 0; i < n; i++) f(i).toArray(col, 3 * i);
    g.attributes.color.needsUpdate = true; anim = reduce ? 1 : 0; planeMesh.material.opacity = target === base ? 0 : 0.06;
    box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === k)));
    $("hxacc").textContent = modes[k][2](); $("hxleg").innerHTML = modes[k][3] + "<span>drag or arrow keys to orbit</span>";
  };
  box.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; paint(+b.dataset.i); if (+b.dataset.i > 1) $("hxbars").hidden = false; });
  $("hxbars").hidden = true; // revealed after the first clustering is clicked: predict first
  // purity bars, ordered, and the take-away, all computed from the data
  const order = tags.slice().sort((a, b) => (pur[b] ?? 0) - (pur[a] ?? 0));
  $("hxbars").innerHTML = `<p class="tag">Purity: share of points in a cell whose majority is their own coil (50% = cells ignore the coils).</p>` + order.map((t) => `<div class="bar"><span>${esc(nice(t))}</span><i style="width:${Math.max(0, (pur[t] - 0.5) * 200)}%;background:${pur[t] > 0.99 ? "var(--pink)" : "#9fbfca"}"></i><b>${pct(pur[t])}</b></div>`).join("");
  // coarse = the small 4-cell budget; HDBSCAN picks its own number of cells, so it always counts as coarse (as in _helix)
  const isCoarse = (t) => t.startsWith("hdbscan") || (cells[t] || 99) <= 8;
  const coarse = tags.filter(isCoarse), good = coarse.filter((t) => pur[t] > 0.99), bad = coarse.filter((t) => pur[t] <= 0.99);
  const fine = tags.find((t) => !isCoarse(t));
  const HOW = { spectral: "spectral clustering links points through chains of near neighbours", hdbscan: "HDBSCAN follows dense regions",
    ward: "Ward merges nearby points bottom-up", birch: "BIRCH merges small sub-clusters", gmm: "the Gaussian mixture fits elongated bumps", kmeans: "k-means finds round blobs" };
  const name = (t) => esc(nice(t).split(",")[0]), fam = (t) => t.split(":")[0];
  const list = (xs) => xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];
  const lo = bad.length ? Math.min(...bad.map((t) => pur[t])) : null, hi = bad.length ? Math.max(...bad.map((t) => pur[t])) : null;
  const drops = Object.entries(R.ablation || {}).filter(([k]) => k.startsWith("drop:") && k !== "drop:kmeans-tri").map(([, v]) => Math.abs(v));
  $("hxtake").innerHTML = `<b>What this shows.</b> ` +
    (bad.length ? `With so few cells, ${list(bad.map(name))} reach only ${lo === hi ? pct(lo) : `${pct(lo)}–${pct(hi)}`} purity: their cells cut across both coils. ` : "") +
    (good.length ? `${(([h, ...t]) => h.toUpperCase() + t.join(""))(list(good.map(name)))} follow${good.length > 1 ? "" : "s"} the coils (purity above 99%): ${list(good.map((t) => HOW[fam(t)]).filter(Boolean))}, so their cells run along each coil. The stacked read-out finds and uses them. ` : "") +
    (fine ? `A centroid method can catch up only by using many more cells (${esc(nice(fine))}: ${pct(pur[fine])}). ` : "") +
    (drops.length ? `<br><b>On real tables it is different.</b> On these coils the shape of the cells matters. On the benchmark datasets, leaving out any one algorithm changed the mean score by at most ${(100 * Math.max(...drops)).toFixed(1)} points: the algorithms all cluster the same rotated space, so they largely agree. Section 10 takes the bank apart and finds what does matter.` : "");
  paint(0);
  // The cards, buttons and text above are filled at once so the section keeps its height; only the WebGL context waits
  // until the scene comes near, so nav jumps past this section don't shift what is under the reader.
  await sceneReady;
  const renderer = makeRenderer(canvas), controls = orbit(camera, canvas, 1.1); fit(renderer, camera, el);
  visibleLoop(el, () => {
    if (anim < 1) { anim = Math.min(1, anim + 0.025); const e = 1 - (1 - anim) ** 3; for (let i = 0; i < pos.length; i++) pos[i] += (target[i] - pos[i]) * e; g.attributes.position.needsUpdate = true; }
    controls.update(); renderer.render(scene, camera);
  });
}

// ===================================================== 6 · kernels from random features
export async function kernel() {
  const [K, R] = await Promise.all([getJSON("site/data/kernel.json"), getJSON("site/data/results.json").catch(() => ({}))]);
  const kc = R.kernel_check;
  if (kc) $("kcheck").innerHTML = `<b>We checked it numerically.</b> On the two rings, with ${kc.n_partitions} hard clusterings (${kc.n_cols} code columns) and ${kc.n_train} training points, ridge on the code and kernel ridge with the shared-cell count give test predictions that differ by at most ${kc.max_abs_diff.toExponential(1)}, which is rounding error (predictions are of size ${kc.pred_scale.toFixed(1)}). The kernel matrix really is a table of counts. For the first test point against five training points: ${kc.K_example[0].join(", ")} shared cells.`;
  const canvas = $("kr"), el = canvas.parentElement;
  const renderer = makeRenderer(canvas), scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100); camera.position.set(8.5, 7.5, 8.5);
  const controls = orbit(camera, canvas, 0.45); fit(renderer, camera, el); lights(scene);
  canvas.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown Shift+ArrowLeft Shift+ArrowRight Shift+ArrowUp Shift+ArrowDown");
  const S = 7, H = 3, G = K.grid, ex = K.extent;
  const gx = (k) => ex[0] + (k / (G - 1)) * (ex[1] - ex[0]), gy = (g) => ex[3] - (g / (G - 1)) * (ex[3] - ex[2]);
  const toX = (x) => ((x - ex[0]) / (ex[1] - ex[0]) - 0.5) * S, toZ = (y) => -((y - ex[2]) / (ex[3] - ex[2]) - 0.5) * S;
  const geo = new THREE.PlaneGeometry(S, S, G - 1, G - 1); geo.rotateX(-Math.PI / 2);
  const colors = new Float32Array(G * G * 3); geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  scene.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide, transparent: true, opacity: 0.92 })));
  const eg = new THREE.PlaneGeometry(S, S, G - 1, G - 1); eg.rotateX(-Math.PI / 2);
  const exact = new THREE.LineSegments(new THREE.WireframeGeometry(eg), new THREE.LineBasicMaterial({ color: 0x06222e, transparent: true, opacity: 0.35 }));
  scene.add(exact);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(S, S), new THREE.MeshBasicMaterial({ visible: false })); floor.rotation.x = -Math.PI / 2; scene.add(floor);
  const np_ = K.points.length, pp = new Float32Array(np_ * 3), pc = new Float32Array(np_ * 3);
  K.points.forEach(([x, y], i) => { pp[3 * i] = toX(x); pp[3 * i + 1] = 0.02; pp[3 * i + 2] = toZ(y); new THREE.Color("#9aa9b0").toArray(pc, 3 * i); });
  const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pp, 3)); pg.setAttribute("color", new THREE.BufferAttribute(pc, 3));
  scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.09, vertexColors: true })));
  const pin = new THREE.Mesh(new THREE.SphereGeometry(0.14, 20, 14), new THREE.MeshStandardMaterial({ color: 0xff2e7e, emissive: 0x551030 }));
  const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, H, 8), new THREE.MeshBasicMaterial({ color: 0xff2e7e }));
  scene.add(pin, stick);
  const Ms = [1, 2, 4, 8, 16, 32, 64, 128, 256], SIG = 0.6, GAM = 1 / (2 * 0.45 * 0.45);
  let mode = "grid", anchor = [-0.9, 0.9], M = 1, showExact = true, draws = {}, seed = 11;
  function draw() { // 256 draws of each kind of random feature
    const r = rng(seed++);
    draws.grid = Array.from({ length: 256 }, () => [0, 1].map(() => { const d = -SIG * (Math.log(1 - r()) + Math.log(1 - r())); return [d, r() * d]; })); // Gamma(2, sigma) spacing, uniform offset
    draws.wave = Array.from({ length: 256 }, () => ({ w: [gauss(r) * Math.sqrt(2 * GAM), gauss(r) * Math.sqrt(2 * GAM)], b: r() * 2 * Math.PI }));
    draws.random = Array.from({ length: 256 }, () => { const C = Array.from({ length: K.k }, () => K.data[(r() * K.data.length) | 0]); const L = new Int16Array(G * G); for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) L[g * G + k] = nearest(C, [gx(k), gy(g)]); return { C, L }; });
  }
  const bin = (x, [d, u]) => Math.floor((x - u) / d);
  const exactK = (x, y) => mode === "grid" ? Math.exp(-(Math.abs(x - anchor[0]) + Math.abs(y - anchor[1])) / SIG) : mode === "wave" ? Math.exp(-GAM * ((x - anchor[0]) ** 2 + (y - anchor[1]) ** 2)) : null;
  function update() {
    const kv = new Float32Array(G * G), m = mode === "kmeans" ? Math.min(M, K.km_labels.length) : M;
    for (let t = 0; t < m; t++) {
      if (mode === "grid") { const [a, b] = draws.grid[t], ax = bin(anchor[0], a), ay = bin(anchor[1], b); for (let g = 0; g < G; g++) { const sy = bin(gy(g), b) === ay; if (!sy) continue; for (let k = 0; k < G; k++) if (bin(gx(k), a) === ax) kv[g * G + k] += 1 / m; } }
      else if (mode === "wave") { const { w, b } = draws.wave[t], z0 = Math.SQRT2 * Math.cos(w[0] * anchor[0] + w[1] * anchor[1] + b); for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) kv[g * G + k] += (z0 * Math.SQRT2 * Math.cos(w[0] * gx(k) + w[1] * gy(g) + b)) / m; }
      else if (mode === "random") { const { C, L } = draws.random[t], a = nearest(C, anchor); for (let i = 0; i < G * G; i++) if (L[i] === a) kv[i] += 1 / m; }
      else { const L = K.km_labels[t], a = nearest(K.km_centres[t], anchor); for (let i = 0; i < G * G; i++) if (L[i] === a) kv[i] += 1 / m; }
    }
    const pos = geo.attributes.position, c = new THREE.Color(), ep = eg.attributes.position;
    let gap = 0;
    for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) {
      const i = g * G + k, v = kv[i]; pos.setY(i, v * H); ramp(Math.max(0, Math.min(1, 0.5 + v / 2)), c).toArray(colors, 3 * i);
      const e = exactK(gx(k), gy(g)); if (e !== null) { ep.setY(i, e * H + 0.01); gap = Math.max(gap, Math.abs(e - v)); }
    }
    pos.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals();
    ep.needsUpdate = true; exact.geometry.dispose(); exact.geometry = new THREE.WireframeGeometry(eg);
    exact.visible = showExact && (mode === "grid" || mode === "wave");
    pin.position.set(toX(anchor[0]), H + 0.15, toZ(anchor[1])); stick.position.set(toX(anchor[0]), H / 2, toZ(anchor[1]));
    $("kMv").textContent = m;
    const what = { grid: `${m} random grid${m > 1 ? "s" : ""} (random spacing and offset per axis)`, wave: `${m} random wave${m > 1 ? "s" : ""} cos(w·x + b)`, random: `${m} random Voronoi partition${m > 1 ? "s" : ""}, ${K.k} cells around random data points`, kmeans: `${m} k-means run${m > 1 ? "s" : ""} from different starts, ${K.k} cells each${M > K.km_labels.length ? ` (${K.km_labels.length} is the most we precomputed)` : ""}` }[mode];
    $("khud").textContent = what + (exactK(0, 0) !== null ? ` · largest gap to the exact ${mode === "grid" ? "Laplacian" : "Gaussian"} kernel: ${gap.toFixed(2)}` : " · no closed-form kernel to compare with");
    $("kinfo").textContent = mode === "wave" ? "Height = average of z(x₀)·z(x) over the waves, x₀ the reference point. One wave dips below zero; the average converges to the Gaussian (RBF) bump." : mode === "grid" ? "Height = share of grids in which x falls in the reference point's cell. The average converges to the Laplacian kernel, a pointier bump than the Gaussian." : "Height = share of partitions in which x shares the reference point's cell. These cells follow the data, so the bump is wider where data are sparse. No exact formula exists for these.";
  }
  $("kM").addEventListener("input", (e) => { M = Ms[+e.target.value]; e.target.style.setProperty("--fill", (+e.target.value / 8) * 100 + "%"); update(); });
  $("kmode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; pressed($("kmode"), b); mode = b.dataset.m; $("kroll").disabled = mode === "kmeans"; $("kexact").disabled = exactK(0, 0) === null; update(); });
  $("kroll").addEventListener("click", () => { draw(); update(); });
  $("kexact").addEventListener("click", (e) => { showExact = !showExact; e.currentTarget.setAttribute("aria-pressed", String(showExact)); update(); });
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(); let down = null;
  // Keyboard alternative to clicking: Shift + arrows move the reference point.
  canvas.addEventListener("keydown", (e) => {
    if (!e.shiftKey) return;
    const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!k) return;
    e.preventDefault();
    // screen "up" and "right" laid on the floor; the floor's scene z axis runs against the data's y axis
    const fwd = new THREE.Vector3(); camera.getWorldDirection(fwd); fwd.y = 0; fwd.normalize();
    const st = 0.12, sx = k[0] * -fwd.z + k[1] * fwd.x, sz = k[0] * fwd.x + k[1] * fwd.z;
    anchor = [Math.max(ex[0], Math.min(ex[1], anchor[0] + st * sx)), Math.max(ex[2], Math.min(ex[3], anchor[1] - st * sz))];
    update();
  });
  canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
  canvas.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const r = canvas.getBoundingClientRect(); mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera); const hit = ray.intersectObject(floor)[0]; if (!hit) return;
    anchor = [ex[0] + (hit.point.x / S + 0.5) * (ex[1] - ex[0]), ex[2] + (-hit.point.z / S + 0.5) * (ex[3] - ex[2])]; update();
  });
  draw(); update();
  visibleLoop(el, () => { controls.update(); renderer.render(scene, camera); });
}
