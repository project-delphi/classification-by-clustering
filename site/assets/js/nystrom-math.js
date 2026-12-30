// Small, one-dimensional teaching example. No benchmark rows are loaded or fitted.
import { cholesky, distances, ridge, triangle } from "./mini.js";

export const routes = Array.from({ length: 13 }, (_, i) => i / 2);
export const minutes = routes.map(x => 15 + x + 6 * Math.sin(1.2 * x));
export const mean = v => v.reduce((s, x) => s + x, 0) / v.length;

export function featureMaps(landmarks, width) {
  const centres = landmarks.map(x => [x]);
  const kernel = (x, z) => Math.exp(-((x - z) ** 2) / (2 * width ** 2));
  const gaussian = x => landmarks.map(l => kernel(x, l));

  // Dropping identical columns before factorisation gives the same Nyström
  // kernel as the pseudoinverse, including when the copy switch is on.
  const unique = [...new Set(landmarks)];
  const k = unique.length;
  const L = unique.flatMap(a => unique.map(b => kernel(a, b)));
  if (!cholesky(L, k)) throw new Error("Could not factor the landmark similarities");

  // W = L Lᵀ. Solve L z = cᵀ. This is a rotation of the symmetric whitening
  // in the article, so dot products and ridge predictions are unchanged.
  const nystrom = x => {
    const z = unique.map(l => kernel(x, l));
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < i; j++) z[i] -= L[i * k + j] * z[j];
      z[i] /= L[i * k + i];
    }
    return z;
  };
  return {
    distances: x => distances([x], centres),
    triangle: x => triangle([x], centres),
    gaussian, nystrom, kernel
  };
}

export function fitCurves(maps, penalty) {
  const scale = Math.max(...routes.flatMap(maps.triangle)) || 1;
  const rtc = x => maps.triangle(x).map(v => v / scale);
  return [rtc, maps.gaussian, maps.nystrom].map(features => {
    const model = ridge(routes.map(features), minutes, penalty);
    return { features, weights: model.w, intercept: model.b, predict: x => model.predict(features(x)) };
  });
}
