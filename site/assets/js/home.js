// The front page: the live two-spirals demo and the comparison strips. Everything else on it is static text whose
// numbers Quarto fills in from _variables.yml, so the page reads the same without JavaScript.
import { $, chrome, onFirstView, pressed, reduce } from "./core.js";
import { strips } from "./forest.js";
import { gauss, kmeans, pick, ridge, rng, triangle, triangleScore } from "./mini.js";

// sections of the old one-page site, now on pages of their own: keep links that people have saved working
const MOVED = { tour: ["idea", "codes", "tower", "probe", "families", "kernel", "works", "triangle", "twocodes", "nystrom"], evidence: ["results", "who", "realdata", "business", "large", "knobs", "findings"] };
const page = Object.keys(MOVED).find((p) => MOVED[p].includes(location.hash.slice(1)));
if (page) location.replace(page + "/" + location.hash); else if (location.hash === "#read") location.replace("#start"); // was "Read more"

function demo() {
  // centres come in sets of 16, as they come in sets in the paper: a k-means set is a fresh run, a random set a fresh draw
  const SETS = [0, 1, 2, 4, 8, 16], SIZE = 16, TURNS = 2.5 * 2 * Math.PI, PENALTY = 1e-3, NTEST = 2000;
  const spirals = (n, r) => { // the two-spirals set of the benchmark (cbc.data), drawn afresh
    const X = [], y = [];
    for (let i = 0; i < n; i++) { const t = Math.sqrt(r()) * TURNS, s = i % 2 ? -1 : 1; X.push([(s * 3 * t * Math.cos(t)) / TURNS + 0.0833 * gauss(r), (s * 3 * t * Math.sin(t)) / TURNS + 0.0833 * gauss(r)]); y.push(i % 2 ? 1 : -1); }
    return { X, y };
  };
  const train = spirals(500, rng(7)), test = spirals(NTEST, rng(8));
  const cv = $("sp"), ctx = cv.getContext("2d"), slider = $("sp-k");
  const GX = 144, GY = 108, HALF = [4.5, 3.375], off = Object.assign(document.createElement("canvas"), { width: GX, height: GY });
  const at = (i, j) => [((i + 0.5) / GX) * 2 * HALF[0] - HALF[0], HALF[1] - ((j + 0.5) / GY) * 2 * HALF[1]];
  let step = 0, kind = "random", seed = 24, W = 0, H = 0, memo = new Map(); // of draws 1 to 24, number 24 is nearest their mean

  const centres = (s) => (kind === "random" ? pick(train.X, SIZE, rng(1000 * seed + s)) : kmeans(train.X, SIZE, rng(1000 * seed + s)).C); // set number s
  function model(n) { // the same ridge read-out every time; only the description of a point changes
    const key = kind + n; if (memo.has(key)) return memo.get(key);
    const sets = Array.from({ length: n }, (_, s) => centres(s)); let f;
    if (n === 0) { const m = ridge(train.X, train.y, PENALTY); f = (x) => m.w[0] * x[0] + m.w[1] * x[1] + m.b; }
    else {
      const rows = train.X.map((x) => sets.flatMap((C) => triangle(x, C))); let top = 0; for (const q of rows) for (const v of q) if (v > top) top = v;
      const m = ridge(rows.map((q) => q.map((v) => v / top)), train.y, PENALTY), z = new Float64Array(SIZE);
      const w = sets.map((_, s) => m.w.slice(s * SIZE, (s + 1) * SIZE).map((v) => v / top));
      f = (x) => { let t = m.b; for (let s = 0; s < n; s++) t += triangleScore(x, sets[s], w[s], 0, z); return t; };
    }
    const C = sets.flat(), field = new Float32Array(GX * GY); for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) field[j * GX + i] = f(at(i, j));
    const out = { C, field, acc: test.X.filter((x, i) => f(x) > 0 === test.y[i] > 0).length / NTEST };
    memo.set(key, out); return out;
  }
  const PAPER = [244, 250, 252], TEAL = [19, 143, 181], PINK = [255, 46, 126];
  function draw() {
    const dpr = Math.min(devicePixelRatio, 2), w = cv.clientWidth, h = (w * GY) / GX;
    if (Math.abs(w - W) > 0.5) { W = w; H = h; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px"; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = SETS[step], k = n * SIZE, M = model(n), img = off.getContext("2d").createImageData(GX, GY);
    M.field.forEach((v, i) => { const t = Math.tanh(1.6 * v), c = t > 0 ? PINK : TEAL, a = 0.52 * Math.abs(t); for (let q = 0; q < 3; q++) img.data[4 * i + q] = PAPER[q] + (c[q] - PAPER[q]) * a; img.data[4 * i + 3] = 255; });
    off.getContext("2d").putImageData(img, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, W, H);
    const px = (x) => ((x[0] + HALF[0]) / (2 * HALF[0])) * W, py = (x) => ((HALF[1] - x[1]) / (2 * HALF[1])) * H;
    ctx.beginPath(); // where the prediction switches class: marching squares on the same grid
    const sx = W / GX, sy = H / GY, F = M.field;
    for (let j = 0; j + 1 < GY; j++) for (let i = 0; i + 1 < GX; i++) {
      const a = F[j * GX + i], b = F[j * GX + i + 1], c = F[(j + 1) * GX + i + 1], d = F[(j + 1) * GX + i], p = [];
      if (a > 0 !== b > 0) p.push([i + a / (a - b), j]); if (b > 0 !== c > 0) p.push([i + 1, j + b / (b - c)]);
      if (d > 0 !== c > 0) p.push([i + d / (d - c), j + 1]); if (a > 0 !== d > 0) p.push([i, j + a / (a - d)]);
      for (let q = 0; q + 1 < p.length; q += 2) { ctx.moveTo((p[q][0] + 0.5) * sx, (p[q][1] + 0.5) * sy); ctx.lineTo((p[q + 1][0] + 0.5) * sx, (p[q + 1][1] + 0.5) * sy); }
    }
    ctx.strokeStyle = "#06222e"; ctx.lineWidth = 1.6; ctx.stroke();
    train.X.forEach((x, i) => { ctx.beginPath(); ctx.arc(px(x), py(x), 2.6, 0, 7); ctx.fillStyle = train.y[i] > 0 ? "#e01a68" : "#0f7fa2"; ctx.fill(); });
    const few = k <= 32, r = few ? 6.5 : k <= 128 ? 4.6 : 3.6;
    M.C.forEach((c) => { ctx.beginPath(); ctx.arc(px(c), py(c), r, 0, 7); if (few) { ctx.lineWidth = 3.4; ctx.strokeStyle = "#ffffffcc"; ctx.stroke(); } ctx.lineWidth = few ? 1.8 : 1.1; ctx.strokeStyle = "#06222e"; ctx.stroke(); });
    $("sp-acc").textContent = Math.min(Math.round(100 * M.acc), M.acc < 1 ? 99 : 100) + "%"; // 100% only when every point is right
    $("sp-kv").textContent = k; slider.value = step; slider.style.setProperty("--fill", (100 * step) / (SETS.length - 1) + "%"); slider.setAttribute("aria-valuetext", k ? k + " centres" : "no centres, raw coordinates");
    $("sp-say").textContent = k === 0 ? "The model sees only the two coordinates, so it can draw one straight line."
      : `The model sees ${k} closeness scores${n > 1 ? `, from ${n} sets of ${SIZE} centres` : ""}. ` + (M.acc > 0.97 ? "The boundary follows both arms." : M.acc > 0.8 ? "The boundary has found most of the spiral." : M.acc > 0.62 ? "The boundary is starting to wind." : "That's still too few to follow the arms.");
    $("sp-new").disabled = k === 0;
  }
  let timer = 0, touched = false;
  const stop = () => { clearInterval(timer); clearTimeout(timer); touched = true; $("sp-say").setAttribute("aria-live", "polite"); };
  slider.max = SETS.length - 1;
  slider.addEventListener("input", () => { stop(); step = +slider.value; draw(); });
  $("sp-kind").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; stop(); kind = b.dataset.kind; pressed($("sp-kind"), b); $("sp-note").hidden = kind === "random"; if (step === 0) step = 3; draw(); });
  $("sp-new").addEventListener("click", () => { stop(); seed++; memo = new Map(); draw(); });
  new ResizeObserver(() => { if (Math.abs(cv.clientWidth - W) > 0.5) draw(); }).observe(cv);
  if (reduce) step = SETS.length - 1;
  draw();
  // hold the straight line long enough to be read, then add centres one step at a time
  const next = () => { if (step >= SETS.length - 1) stop(); else { step++; draw(); } };
  if (!reduce) onFirstView(cv, () => { if (!touched) timer = setTimeout(() => { next(); timer = setInterval(next, 1100); }, 2400); }); // unless the reader was here first
}

chrome();
try { demo(); } catch (e) { $("demo").classList.add("off"); console.warn(e); }
strips().catch((e) => console.warn("no results file: run `make report`", e));
