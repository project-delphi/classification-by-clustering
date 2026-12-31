// A site-only profile. Never compare costs across different (n, d) settings on the same frontier.
import { $, pressed } from "./core.js";

const METHODS = {
  rtc: ["RTC", "pink", '<circle r="5.5"/>'],
  nystrom: ["Nyström", "orange", '<rect x="-5" y="-5" width="10" height="10"/>'],
  rff: ["RFF", "teal", '<path d="M0 -7L6 5H-6Z"/>'],
  anchor: ["Anchor-kNN", "violet", '<path d="M0 -7L7 0L0 7L-7 0Z"/>'],
};
const mark = (method) => `<g fill="var(--${METHODS[method][1]})" stroke="var(--panel)" stroke-width="1.4">${METHODS[method][2]}</g>`;
const key = (method) => `<svg width="18" height="18" viewBox="-9 -9 18 18" aria-hidden="true">${mark(method)}</svg>${METHODS[method][0]}`;
const values = (rows, field) => [...new Set(rows.map((r) => r[field]))].sort((a, b) => a - b);
const number = (v) => v.toLocaleString("en");
const pct = (r) => (100 * r.accuracy).toFixed(2) + "%";
const label = (r) => `${METHODS[r.method][0]} with ${r.m} features`;
const cost = (r, axis) => axis === "seconds" ? r.seconds.toFixed(3) + " s" : r.mib.toFixed(1) + " MiB";
const unit = (axis) => axis === "seconds" ? "Training time (s)" : "Peak RAM (MiB)";

// Keep identical points, but at equal cost only the best score survives. Compare before rounding.
export function frontier(rows, axis) {
  return rows.filter((r) => !rows.some((p) =>
    p[axis] <= r[axis] && p.accuracy >= r.accuracy && (p[axis] < r[axis] || p.accuracy > r.accuracy)
  )).sort((a, b) => a[axis] - b[axis]);
}

// Read a point against the best option at its budget, or the next step if it's already on the frontier.
export function comparison(row, best, axis) {
  const describe = (p) => `${label(p)} reached ${pct(p)} at ${cost(p, axis)}.`;
  const affordable = best.findLast((p) => p[axis] <= row[axis]);
  if (!best.includes(row)) return `${describe(row)} Within that budget, ${describe(affordable)}`;
  const next = best.find((p) => p[axis] > row[axis]);
  return `${describe(row)} ` + (next ? `On the next step, ${describe(next)}` : "This is the highest accuracy measured here.");
}

function scale(values, start, end, log = false) {
  const lo = Math.min(...values), hi = Math.max(...values);
  const f = log ? Math.log : (v) => v;
  const span = f(hi) - f(lo) || 1;
  const pos = (v) => start + (end - start) * ((f(v) - f(lo)) / span);
  const ticks = [];
  if (log) {
    for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++)
      for (const k of [1, 2, 5]) ticks.push(k * 10 ** p);
  } else {
    const base = 10 ** Math.floor(Math.log10(span / 4));
    const step = base * [1, 2, 2.5, 5, 10].find((s) => s * base >= span / 5);
    for (let i = Math.ceil(lo / step); i * step <= hi; i++) ticks.push(i * step);
  }
  return { pos, ticks: ticks.filter((v) => v >= lo && v <= hi) };
}

function axes(svg, xs, ys, xlabel, ylabel, { growth = false, log = false } = {}) {
  const W = svg.clientWidth, H = svg.clientHeight, left = 55, right = W - 28, top = 36, bottom = H - 52;
  const x = scale(xs, left, right, log), y = scale(ys, bottom, top);
  let s = `<text x="6" y="15" class="axis-title">${ylabel}</text>`;
  for (const v of y.ticks) {
    s += `<path class="gridline" d="M${left - 10} ${y.pos(v)}H${right + 10}"/><text x="${left - 15}" y="${y.pos(v) + 4}" text-anchor="end">${number(v)}</text>`;
  }
  for (const v of growth ? xs : x.ticks) {
    s += `<path class="gridline" d="M${x.pos(v)} ${top - 8}V${bottom + 8}"/><text x="${x.pos(v)}" y="${bottom + 25}" text-anchor="middle">${number(v)}</text>`;
  }
  s += `<text class="axis-title" x="${(left + right) / 2}" y="${H - 3}" text-anchor="middle">${xlabel}${log ? " · log scale" : ""}</text>`;
  return { grid: s, X: x.pos, Y: y.pos, right };
}

function plot(rows, best, axis) {
  const svg = $("cost-plot");
  const { grid, X, Y, right } = axes(svg, rows.map((r) => r[axis]), rows.map((r) => 100 * r.accuracy), unit(axis), "Test accuracy (%)", { log: axis === "seconds" });
  const steps = best.map((r, i) => i ? `H${X(r[axis])}V${Y(100 * r.accuracy)}` : `M${X(r[axis])} ${Y(100 * r.accuracy)}`).join("");
  svg.setAttribute("aria-label", `Test accuracy against ${unit(axis)}. The table gives every value and marks the Pareto frontier.`);
  svg.innerHTML = grid + `<path d="${steps}H${right + 10}" fill="none" stroke="var(--ink)" stroke-width="2"/>` +
    rows.map((r, i) => `<g data-fit="${i}" transform="translate(${X(r[axis])} ${Y(100 * r.accuracy)})">
      <title>${label(r)} · ${pct(r)} · ${cost(r, axis)}</title><circle r="10" fill="transparent"/>${mark(r.method)}</g>`).join("");
}

function growthPlot(rows, field, axis, fixed) {
  const svg = $("growth-" + field);
  if (!svg.clientWidth) return;
  const title = field === "n" ? `More rows at d = ${fixed}` : `More columns at n = ${number(fixed)}`;
  $("growth-" + field + "-title").textContent = title;
  const xs = values(rows, field);
  const { grid, X, Y } = axes(svg, xs, rows.map((r) => r[axis]), field === "n" ? "Training rows" : "Input columns", unit(axis), { growth: true });
  const descriptions = [];
  svg.innerHTML = grid + Object.entries(METHODS).map(([id, [name, color]]) => {
    const points = rows.filter((r) => r.method === id).sort((a, b) => a[field] - b[field]);
    descriptions.push(name + " " + points.map((r) => `${cost(r, axis)} at ${number(r[field])}`).join(", "));
    return `<polyline fill="none" stroke="var(--${color})" stroke-width="2" points="${points.map((r) => X(r[field]) + "," + Y(r[axis])).join(" ")}"/>` +
      points.map((r) => `<g transform="translate(${X(r[field])} ${Y(r[axis])})"><title>${name} · ${cost(r, axis)}</title>${mark(id)}</g>`).join("");
  }).join("");
  svg.setAttribute("aria-label", title + ". " + descriptions.join(". "));
}

export function costs(profile) {
  const { rows, seeds, n_test, original_d, neighbours, grid, cpu } = profile;
  const sizes = { n: values(rows, "n"), d: values(rows, "d"), m: values(rows, "m") };
  const current = { n: sizes.n[1], d: original_d, m: sizes.m[1] };
  let axis = "seconds", subset, best;
  const demo = $("cost-demo"), table = $("cost-table"), growth = demo.querySelector(".cost-growth");
  const drawGrowth = () => {
    if (!growth.open) return;
    growthPlot(rows.filter((r) => r.m === current.m && r.d === current.d), "n", axis, current.d);
    growthPlot(rows.filter((r) => r.m === current.m && r.n === current.n), "d", axis, current.n);
  };
  const drawPlots = () => {
    plot(subset, best, axis);
    drawGrowth();
  };
  const highlight = (index) => {
    demo.querySelectorAll("[data-fit]").forEach((el) => el.classList.toggle("on", el.dataset.fit === index));
    const row = subset[index] || subset.find((r) => r.method === "rtc" && r.m === sizes.m.at(-1));
    const text = comparison(row, best, axis);
    if ($("cost-example").textContent !== text) $("cost-example").textContent = text;
  };
  const draw = () => {
    const { n, d } = current;
    subset = rows.filter((r) => r.n === n && r.d === d).sort((a, b) => a[axis] - b[axis]);
    best = frontier(subset, axis);
    $("cost-context").textContent = `${original_d} original columns + ${d - original_d} noise columns · Mean accuracy and median costs over ${seeds.length} splits on ${cpu}. Peak RAM includes Python, libraries and training data.`;
    table.dataset.axis = axis;
    table.tBodies[0].innerHTML = subset.map((r, i) => `<tr tabindex="0" data-fit="${i}" class="${best.includes(r) ? "best" : ""}">
      <th scope="row">${key(r.method)}</th><td>${r.m}</td><td>${pct(r)}</td><td>${r.seconds.toFixed(3)}</td><td>${r.mib.toFixed(1)}</td>
      <td aria-label="${best.includes(r) ? "On frontier" : "Off frontier"}">${best.includes(r) ? "✓" : ""}</td></tr>`).join("");
    drawPlots();
    highlight();
  };
  for (const [field, options] of Object.entries(sizes)) {
    const box = $("cost-" + field);
    box.innerHTML = options.map((v) => `<button type="button" data-value="${v}" aria-pressed="${v === current[field]}">${number(v)}</button>`).join("");
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      pressed(box, b);
      current[field] = +b.dataset.value;
      if (field === "m") drawGrowth(); else draw();
    });
  }
  $("cost-axis").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    pressed($("cost-axis"), b);
    axis = b.dataset.axis;
    draw();
  });
  for (const event of ["pointerover", "focusin", "click"]) {
    demo.addEventListener(event, (e) => highlight(e.target.closest("[data-fit]")?.dataset.fit));
  }
  for (const event of ["pointerleave", "focusout"]) demo.addEventListener(event, () => highlight());
  $("growth-key").innerHTML = Object.keys(METHODS).map((id) => `<span>${key(id)}</span>`).join("");
  growth.addEventListener("toggle", drawGrowth);
  $("cost-protocol").textContent = `Each split kept the same ${number(n_test)} test rows across settings. We fitted the scaler and feature map on training rows only. Anchor-kNN marked the nearest ${neighbours} of m random centres. Nyström and RFF used a Gaussian kernel with γ = 1/d. Each method chose among the same ${grid.length} L2 penalties by validation accuracy and refitted logistic regression on all n rows.`;
  $("cost-machine").textContent = `Each fit ran in a fresh process on ${cpu} with one thread requested. Wall time includes scaling, feature construction, penalty selection and refitting. Peak RAM is the process’s highest resident memory through refitting, including the training data, Python and libraries. Both measurements stop before test prediction.`;
  demo.hidden = false;
  $("cost-fallback").hidden = true;
  draw();
  new ResizeObserver(drawPlots).observe($("cost-plot"));
}
