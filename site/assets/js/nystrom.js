import { dot, pick, rng } from "./mini.js";
import { featureMaps, fitCurves, mean, minutes, routes } from "./nystrom-math.js";

const $ = id => document.getElementById("ny-" + id);
const defaults = { x: 1, z: 0, width: 1.5, landmarks: [0, 3, 5, 6] };
const state = { ...defaults };
const names = ["A", "B", "C", "D"];
const colours = ["triangle", "gaussian", "corrected"];
const methods = ["RTC", "Plain Gaussian", "Nyström"];
const controls = document.querySelectorAll(".ny [data-param]");
let maps, fits;

const axis = t => 42 + 96 * t;
const fmt = v => v.toFixed(1);
const text = (x, y, s, cls = "") => `<text x="${x}" y="${y}" class="${cls}">${s}</text>`;
const ticks = y => routes.filter(Number.isInteger).map(t => text(axis(t), y, t)).join("");
const closest = x => state.landmarks.reduce((a, b) => Math.abs(x - a) <= Math.abs(x - b) ? a : b);
const decimal = n => n > 0 && n < 0.005 ? "&lt;0.01" : n.toFixed(2);

function showFeatures() {
  const { x, landmarks } = state;
  const X = axis(x);
  $("line").innerHTML = `
    <path d="M42 48H618" class="axis"/>
    ${routes.map(t => `<circle cx="${axis(t)}" cy="48" r="4" class="sample"/>`).join("")}
    ${landmarks.map((l, i) => `<rect x="${axis(l)-6}" y="42" width="12" height="12" rx="2"/>
      ${text(axis(l), 77, names[i], "strong")}`).join("")}
    <path d="M${X-7} 27h14l-7 11Z" class="probe"/>
    ${text(X, 18, "x = " + fmt(x), "strong probe")}
    ${ticks(104)}`;
  const distances = maps.distances(x);
  const row = (label, values, cls, max) => `<tr class="${cls}"><th scope="row">${label}</th>${values.map(v =>
    `<td>${decimal(v)}<span class="ny-bar"><i style="width:${100*v/max}%"></i></span></td>`).join("")}</tr>`;
  $("rows").innerHTML = `
    <table aria-label="Distance and feature scores per landmark">
      <thead><tr><th scope="col">Landmark</th>${landmarks.map((l, i) =>
        `<th scope="col">${names[i]} · ${l} km</th>`).join("")}</tr></thead>
      <tbody>${row("Distance (km)", distances, "distance", 6)}
        ${row("Triangle", maps.triangle(x), "triangle", 4.5)}
        ${row("Gaussian", maps.gaussian(x), "gaussian", 1)}</tbody>
    </table>`;
  $("mean").textContent = `Mean distance ${mean(distances).toFixed(2)} km`;
}

function showOverlap() {
  const { x, z, landmarks, width } = state;
  const near = closest(x);
  const letter = names[landmarks.indexOf(near)];
  const copy = $("copy").checked;
  const basis = copy ? [...landmarks, near] : landmarks;
  const labels = copy ? [...names, letter + "′"] : names;
  const f = copy ? featureMaps(basis, width) : maps;
  $("copy").nextElementSibling.textContent = `Copy ${letter} at ${near} km`;
  $("matrix").innerHTML = `
    <table aria-label="Gaussian similarities between landmarks">
      <thead><tr><td></td>${labels.map(l => `<th scope="col">${l}</th>`).join("")}</tr></thead>
      <tbody>${basis.map((a, i) => `<tr><th scope="row">${labels[i]}</th>${f.gaussian(a).map(v =>
        `<td style="--shade:${100*v}%">${decimal(v)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>`;
  $("pair-title").textContent = `Similarity of x = ${fmt(x)} and z = ${fmt(z)}`;
  const raw = dot(f.gaussian(x), f.gaussian(z));
  const corrected = dot(f.nystrom(x), f.nystrom(z));
  const exact = f.kernel(x, z);
  // Reserve the copy's space so toggling it never rescales the bars.
  const max = 1 + dot(maps.gaussian(x), maps.gaussian(z));
  const min = corrected < -1e-10 ? Math.min(-0.2, corrected) : 0;
  const pct = value => 100 * value / (max - min);
  const bar = (label, value, cls) => {
    const amount = Math.abs(value) < 1e-10 ? 0 : value;
    const number = amount && Math.abs(amount) < 0.0005 ? amount.toExponential(1) : amount.toFixed(3);
    return `<div class="${cls}">${label}<b>${number}</b>
      <span class="ny-bar" style="--origin:${pct(-min)}%">
        <i style="margin-left:${pct(Math.min(0, amount)-min)}%;width:${pct(Math.abs(amount))}%"></i>
      </span></div>`;
  };
  $("comparison").innerHTML = bar("Plain dot product", raw, "gaussian") +
    bar("Nyström", corrected, "corrected") + bar("Exact Gaussian", exact, "distance");
  $("match").textContent = landmarks.includes(z) || landmarks.includes(x)
    ? "A route is a landmark. Nyström is exact here."
    : min < 0 ? "Between landmarks the estimate can dip below zero."
    : `Absolute error of Nyström ${Math.abs(exact - corrected).toFixed(4)}`;
}

function showSum() {
  const index = Number($("model").value);
  const { features, weights, intercept, predict } = fits[index];
  const scores = features(state.x);
  const sum = dot(scores, weights);
  $("products").innerHTML = `<table aria-label="Contributions to predicted delivery time">
    <thead><tr><th>Column</th><th>Score</th><th>Weight</th><th>Product</th></tr></thead>
    <tbody>${scores.map((v, i) => `<tr><th scope="row">${index === 2 ? i + 1 : names[i]}</th>
      <td>${v.toFixed(3)}</td><td>${weights[i].toFixed(3)}</td><td>${(v*weights[i]).toFixed(3)}</td></tr>`).join("")}</tbody>
    </table>`;
  $("total").textContent = `Intercept ${intercept.toFixed(3)} ${sum < 0 ? "−" : "+"} ${Math.abs(sum).toFixed(3)} = ${predict(state.x).toFixed(2)} min (rounded)`;
  $("transform").textContent = [
    "Each triangle score is divided by the same training maximum before the fit.",
    "Each column is the original Gaussian score for a single landmark.",
    "The correction mixes landmarks, so columns can be negative. This example uses a triangular factor of W, which gives the same dot products and ridge predictions as the symmetric correction above."
  ][index];
}

function showFit() {
  const { x, landmarks } = state;
  const samples = Array.from({ length: 181 }, (_, i) => i / 30);
  const values = fits.map(fit => samples.map(fit.predict));
  const all = minutes.concat(...values);
  const low = Math.min(10, 5 * Math.floor(Math.min(...all) / 5));
  const high = Math.max(30, 5 * Math.ceil(Math.max(...all) / 5));
  const y = value => 244 - 210 * (value - low) / (high - low);
  const lines = [];
  for (let t = low; t <= high; t += 5) {
    lines.push(text(20, y(t)+5, t) + `<path class="grid" d="M42 ${y(t)}H618"/>`);
  }
  const predictions = fits.map(fit => fit.predict(x));
  $("curves").innerHTML = `
    ${text(54, 16, "Minutes")}${lines.join("")}${ticks(266)}${text(330, 287, "Route length (km)")}
    <path class="cursor" d="M${axis(x)} 30V244"/>
    ${values.map((v, i) => `<polyline class="${colours[i]}" points="${v.map((t, j) =>
      axis(samples[j]).toFixed(1) + "," + y(t).toFixed(2)).join(" ")}"/>`).join("")}
    ${routes.map((t, i) => landmarks.includes(t)
      ? `<rect class="training" x="${axis(t)-5}" y="${y(minutes[i])-5}" width="10" height="10" rx="1"/>`
      : `<circle class="training" cx="${axis(t)}" cy="${y(minutes[i])}" r="4"/>`).join("")}
    ${predictions.map((p, i) => `<circle class="mark ${colours[i]}" cx="${axis(x)}" cy="${y(p)}" r="4"/>`).join("")}`;
  $("predictions").innerHTML = predictions.map((p, i) =>
    `<span class="${colours[i]}">${methods[i]} <b>${p.toFixed(2)} min</b></span>`).join("");
  if ($("sum").open) showSum();
}

function render(refit = false) {
  for (const slider of controls) {
    const key = slider.dataset.param;
    slider.value = state[key];
    slider.previousElementSibling.textContent = fmt(state[key]) + " km";
  }
  if (refit) {
    maps = featureMaps(state.landmarks, state.width);
    fits = fitCurves(maps, Number($("penalty").value));
  }
  showFeatures();
  showOverlap();
  showFit();
}

for (const slider of controls) {
  slider.addEventListener("input", () => {
    const key = slider.dataset.param;
    state[key] = slider.valueAsNumber;
    render(key === "width");
  });
}
$("copy").addEventListener("change", showOverlap);
$("snap").addEventListener("click", () => { state.z = closest(state.x); render(); });
$("penalty").addEventListener("change", () => render(true));
$("sum").addEventListener("toggle", showSum);
$("model").addEventListener("change", showSum);

// A fixed seed makes the sequence of examples repeatable after Reset.
let random;
function draw() {
  state.landmarks = pick(routes.map(x => [x]), names.length, random).flat().sort((a, b) => a - b);
  render(true);
}
function reset() {
  Object.assign(state, defaults);
  $("copy").checked = false;
  $("model").value = "2";
  $("penalty").value = "0.5";
  random = rng(42);
  render(true);
}
document.querySelectorAll(".ny [data-draw]").forEach(btn => btn.addEventListener("click", draw));
document.querySelectorAll(".ny [data-reset]").forEach(btn => btn.addEventListener("click", reset));
reset();
for (const panel of ["features", "overlap", "fit"]) $(panel).hidden = false;
