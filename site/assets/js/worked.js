// The student guide's worked examples as functions: what its figures (figures.js) compute while the reader drags.
// No DOM, like mini.js, so tests/test_guide_js.py can hold the figures to the numbers that the guide prints.
import { dot, gauss, hodgesLehmann, holm, kmeans, oneHot, pick, r2, ridge, rng, signTest, triangle } from "./mini.js";

// ------------------------------------------------------------------ sitting 1: clusterings of [0, 1], one weight per cell
export const CUTS = [[0.5], [0.33, 0.67], [0.25, 0.5, 0.75]];
export const FOURTH = { none: null, copy: [0.33, 0.67], fresh: [0.1, 0.9] };
export const cell = (x, cuts) => cuts.filter((c) => x >= c).length; // a point on a cut belongs to the cell on its right
export function staircase(cutsets) { // ridge on the stacked one-hot codes; target y = x, inputs spread evenly, a tiny penalty
  const n = 2000, xs = Array.from({ length: n }, (_, i) => (i + 0.5) / n);
  const code = (x) => cutsets.flatMap((cuts) => { const c = cell(x, cuts); return [...cuts, 1].map((_, j) => +(j === c)); });
  const m = ridge(xs.map(code), xs, 1e-5), round = (v, digits = 3) => Math.round(10 ** digits * v) / 10 ** digits;
  const copied = (cuts) => cutsets.filter((c) => String(c) === String(cuts)).length > 1; // half of -0.125 needs a fourth decimal
  let at = 0;
  const weights = cutsets.map((cuts) => m.w.slice(at, (at += cuts.length + 1)).map((v) => round(v, copied(cuts) ? 4 : 3))), b = round(m.b);
  const walls = [...new Set(cutsets.flat())].sort((p, q) => p - q);
  // add up the rounded weights, so that the sum the reader sees is the sum that is drawn
  return { weights, b, walls, score: (x) => round(cutsets.reduce((s, cuts, i) => s + weights[i][cell(x, cuts)], b)) };
}

// ------------------------------------------------------------------ sittings 2 and 3: four centres on a line
export const LINE = [0, 3, 6, 9], WALLS = [1.5, 4.5, 7.5];
const points = (xs) => xs.map((v) => [v]);
export const row = (x, code = "triangle") => (code === "triangle" ? triangle : oneHot)([x], points(LINE));
export function twoRoutes(x, labels, lambda, train = [3, 4]) { // one ridge fit, and one prediction worked out both ways
  const rows = train.map((v) => row(v)), m = ridge(rows, labels, lambda), t = row(x);
  const a = rows.map((r, i) => (labels[i] - m.predict(r)) / lambda), sim = rows.map((r) => dot(r, t));
  return { t, w: m.w, b: m.b, a, sim, one: dot(t, m.w) + m.b, two: dot(sim, a) + m.b, predict: (v) => m.predict(row(v)) };
}

// ------------------------------------------------------------------ sitting 3: a poll of walls on the line from 0 to 10
export const wallAt = (u, near) => (near ? 4.9 + 0.2 * u : 10 * u); // one wall from one uniform number
export function poll([p, q], walls) { // a wall says "apart" if it lands between the two points, and "together" if it does not
  const lo = Math.min(p, q), hi = Math.max(p, q), exact = 1 - (hi - lo) / 10, apart = (v) => v > lo && v < hi;
  let together = 0;
  const share = walls.map((v, i) => (together += !apart(v)) / (i + 1)); // of the walls so far
  return { lo, hi, exact, apart, together, share, usual: (n) => Math.sqrt((exact * (1 - exact)) / n) }; // usual: the typical miss after n walls
}

// ------------------------------------------------------------------ sitting 2: noisy samples of a wave, fitted from either code
export const wave = (x) => Math.sin(3 * Math.PI * x);
export function samples(n, seed, noise = 0.3) {
  const r = rng(seed), x = Array.from({ length: n }, () => r()).sort((p, q) => p - q);
  return { x, y: x.map((v) => wave(v) + noise * gauss(r)) };
}
export function centresFor(kind, k, x, seed) {
  if (kind === "even") return Array.from({ length: k }, (_, i) => (i + 0.5) / k);
  const X = points(x), C = kind === "random" ? pick(X, k, rng(seed)) : kmeans(X, k, rng(seed)).C;
  return C.map((c) => c[0]).sort((p, q) => p - q);
}
export function fitWave(train, centres, code, lambda) { // the block is divided by its largest training entry, as in the method
  const C = points(centres), raw = (v) => (code === "triangle" ? triangle : oneHot)([v], C), rows = train.x.map(raw);
  const top = Math.max(...rows.flat(), 1e-12), m = ridge(rows.map((q) => q.map((v) => v / top)), train.y, lambda);
  const predict = (v) => m.predict(raw(v).map((t) => t / top));
  return { predict, score: (d) => r2(d.y, d.x.map(predict)) };
}

// ------------------------------------------------------------------ sitting 4: one weight, a weak penalty, a long flat valley
const WEAK = 1e-4; // logistic loss when every label is 1, plus WEAK/2 times the squared weight
export const height = (w) => Math.log1p(Math.exp(-w)) + (WEAK / 2) * w * w;
export const slope = (w) => WEAK * w - 1 / (1 + Math.exp(w));
export const VALLEY = (() => { let w = 5; for (let i = 0; i < 50; i++) { const s = 1 / (1 + Math.exp(w)); w -= slope(w) / (s * (1 - s) + WEAK); } return w; })();
export function hike(decimals, tolerance, limit = 200000) { // gradient steps of size 1, with an altimeter that shows so many decimals
  const read = (w) => Math.round(height(w) * 10 ** decimals), path = [0];
  for (let w = 0; ; ) {
    const s = slope(w), next = w - s, steps = path.length - 1, end = (why) => ({ w, steps, slope: Math.abs(s), why, path });
    if (Math.abs(s) < tolerance) return end("slope");
    if (steps >= limit) return end("limit");
    if (read(next) === read(w)) return end("altimeter");
    path.push((w = next));
  }
}

// ------------------------------------------------------------------ sitting 5: the planned comparisons, with datasets left out
export function judge(planned, dropped = new Set()) { // the rule of the analysis plan, except for its equivalence verdict
  const kept = planned.map((c) => Object.entries(c.diff).filter(([name]) => !dropped.has(name)).map(([, v]) => v));
  const signs = kept.map((d) => signTest(d)), corrected = holm(signs.map((s) => s.p));
  return kept.map((d, i) => {
    const s = signs[i], hl = d.length ? hodgesLehmann(d) : { est: 0, lo: 0, hi: 0 }, p = corrected[i];
    const better = p < 0.05 && hl.est * (s.wins - s.losses) > 0 ? (hl.est > 0 ? "a" : "b") : null;
    return { ...s, corrected: p, ...hl, better };
  });
}
