// The method in miniature, in plain JavaScript: codes around centres, a ridge read-out, and the tests that judge a
// comparison. The front page's demo computes with these functions as the reader drags, so nothing it shows is drawn by
// hand; the tests are for the student guide's interactive figures, which are being built. No dependency and no DOM:
// tests/test_mini_js.py runs this file under node and checks it against NumPy, scikit-learn and cbc.stats.

// ------------------------------------------------------------------ random numbers and distances
export function rng(seed) { // mulberry32: deterministic, so a "new draw" is reproducible per click count
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export const gauss = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
export const d2 = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) { const t = a[j] - b[j]; s += t * t; } return s; };
export function nearest(C, x) { let b = 0, bd = Infinity; for (let j = 0; j < C.length; j++) { const d = d2(C[j], x); if (d < bd) { bd = d; b = j; } } return b; }

// ------------------------------------------------------------------ centres
export function pick(X, k, r) { // k different rows, each equally likely
  const idx = X.map((_, i) => i);
  for (let i = 0; i < k; i++) { const j = i + ((r() * (idx.length - i)) | 0); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx.slice(0, k).map((i) => X[i].slice());
}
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

// ------------------------------------------------------------------ codes: one row per point, one entry per centre
export const distances = (x, C) => C.map((c) => Math.sqrt(d2(x, c)));
export function triangle(x, C) { // max(0, average distance - distance)
  const z = distances(x, C), avg = z.reduce((a, b) => a + b, 0) / z.length;
  return z.map((v) => Math.max(0, avg - v));
}
export function triangleScore(x, C, w, b, z) { // the same code times the weights, without building the row; z is scratch space
  const k = C.length; let avg = 0; for (let j = 0; j < k; j++) avg += z[j] = Math.sqrt(d2(x, C[j])); avg /= k;
  let s = b; for (let j = 0; j < k; j++) if (z[j] < avg) s += w[j] * (avg - z[j]);
  return s;
}
export function oneHot(x, C) { const c = nearest(C, x); return C.map((_, j) => (j === c ? 1 : 0)); }

// ------------------------------------------------------------------ ridge with an unpenalised intercept
export function cholesky(A, n) { // in place, lower triangle of a flat row-major matrix; false when it is not positive definite
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j]; for (let k = 0; k < j; k++) s -= A[j * n + k] ** 2;
    if (!(s > 0)) return false;
    const d = (A[j * n + j] = Math.sqrt(s));
    for (let i = j + 1; i < n; i++) { let t = A[i * n + j]; const a = i * n, b = j * n; for (let k = 0; k < j; k++) t -= A[a + k] * A[b + k]; A[a + j] = t / d; }
  }
  return true;
}
export function ridge(rows, y, lambda) { // minimises sum (y - w.row - b)^2 + lambda |w|^2; rows: array of arrays
  const n = rows.length, k = rows[0].length, mean = new Float64Array(k), A = new Float64Array(k * k), v = new Float64Array(k);
  for (const r of rows) for (let j = 0; j < k; j++) mean[j] += r[j] / n;
  const ybar = y.reduce((a, b) => a + b, 0) / n, c = new Float64Array(k);
  rows.forEach((r, i) => {
    for (let j = 0; j < k; j++) c[j] = r[j] - mean[j];
    const e = y[i] - ybar;
    for (let j = 0; j < k; j++) { const cj = c[j]; if (cj === 0) continue; v[j] += cj * e; const a = j * k; for (let l = 0; l <= j; l++) A[a + l] += cj * c[l]; }
  });
  for (let j = 0; j < k; j++) A[j * k + j] += lambda;
  if (!cholesky(A, k)) throw new Error("ridge: the penalty is too small");
  const w = Array.from(v);
  for (let i = 0; i < k; i++) { let t = w[i]; for (let j = 0; j < i; j++) t -= A[i * k + j] * w[j]; w[i] = t / A[i * k + i]; }
  for (let i = k - 1; i >= 0; i--) { let t = w[i]; for (let j = i + 1; j < k; j++) t -= A[j * k + i] * w[j]; w[i] = t / A[i * k + i]; }
  let b = ybar; for (let j = 0; j < k; j++) b -= w[j] * mean[j];
  return { w, b, predict: (r) => { let s = b; for (let j = 0; j < k; j++) s += w[j] * r[j]; return s; } };
}
export const dot = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; };
export function r2(y, f) { const m = y.reduce((a, b) => a + b, 0) / y.length; let e = 0, t = 0; y.forEach((v, i) => { e += (v - f[i]) ** 2; t += (v - m) ** 2; }); return 1 - e / t; }

// ------------------------------------------------------------------ judging a comparison (cbc.stats, for the figures)
export function signTest(d, tol = 1e-9) { // two-sided and exact, ties set aside
  const w = d.filter((v) => v > tol).length, l = d.filter((v) => v < -tol).length, n = w + l;
  let c = 1, tail = 0; // c = n choose i
  for (let i = 0; i <= Math.min(w, l); i++) { tail += c; c = (c * (n - i)) / (i + 1); }
  return { wins: w, ties: d.length - n, losses: l, p: n ? Math.min(1, (2 * tail) / 2 ** n) : 1 };
}
export function holm(ps) { // adjusted p-values, in the order given
  const order = ps.map((p, i) => [p, i]).sort((a, b) => a[0] - b[0]), out = new Array(ps.length); let run = 0;
  order.forEach(([p, i], r) => { run = Math.max(run, Math.min(1, (ps.length - r) * p)); out[i] = run; });
  return out;
}
export function hodgesLehmann(d, alpha = 0.05) { // median of the pairwise averages, with its exact interval
  const n = d.length, walsh = [];
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) walsh.push((d[i] + d[j]) / 2);
  walsh.sort((a, b) => a - b);
  const m = walsh.length, est = m % 2 ? walsh[(m - 1) / 2] : (walsh[m / 2 - 1] + walsh[m / 2]) / 2;
  const ways = new Float64Array((n * (n + 1)) / 2 + 1); ways[0] = 1; // sign patterns that give each signed-rank sum
  for (let r = 1; r <= n; r++) for (let t = ways.length - 1; t >= r; t--) ways[t] += ways[t - r];
  let c = 0, cdf = 0; while (c < ways.length && (cdf += ways[c] / 2 ** n) <= alpha / 2) c++;
  c = Math.max(c, 1);
  return { est, lo: walsh[c - 1], hi: walsh[m - c] };
}
