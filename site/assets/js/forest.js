// The planned comparisons as dot strips: one dot per held-out dataset, its position the difference in score. The same
// drawing serves the front page (three rows) and the evidence page (all five).
import { $, esc, signed, getJSON } from "./core.js";

const LIM = 10; // points either side of zero; the largest difference in the results is inside it
export async function strips() {
  const R = await getJSON("results.json"), name = Object.fromEntries(R.benchmark.datasets.map((d) => [d.id, d.name]));
  const rows = [...document.querySelectorAll("[data-pair]")].map((el) => {
    const [a, b] = el.dataset.pair.split(","), rec = (R.planned || []).find((p) => p.a === a && p.b === b);
    return rec && { el, rec, first: el.dataset.first, second: el.dataset.second };
  }).filter(Boolean);
  const draw = ({ el, rec, first, second }) => {
    const W = el.clientWidth || 420, pad = 12, X = (v) => pad + ((Math.max(-LIM, Math.min(LIM, v)) + LIM) / (2 * LIM)) * (W - 2 * pad), r = 4.5;
    const pts = Object.entries(rec.diff).sort((p, q) => p[1] - q[1]).map(([d, v]) => ({ d, v, x: X(v) })), cols = [];
    pts.forEach((p) => { let k = 0; while (cols[k] !== undefined && p.x - cols[k] < 2 * r + 1) k++; cols[k] = p.x; p.k = k; }); // stack dots that would overlap
    const top = 8 + r + (cols.length - 1) * (2 * r + 1), y0 = top, H = y0 + 40;
    const dot = (p) => `<circle cx="${p.x.toFixed(1)}" cy="${(y0 - p.k * (2 * r + 1)).toFixed(1)}" r="${r}" class="${p.v > 1e-9 ? "up" : p.v < -1e-9 ? "down" : "tie"}" data-d="${p.d}"/>`;
    const iy = y0 + 17, roomy = Math.max(first.length, second.length) * 6.6 + 40 < X(5) - X(0); // else the words run into the ±5
    el.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(first)} against ${esc(second)}: ahead on ${rec.win} datasets, tied on ${rec.tie}, behind on ${rec.loss}; typical difference ${signed(rec.hl, 2)} points, 95% interval ${signed(rec.lo, 2)} to ${signed(rec.hi, 2)}">` +
      [-5, 5].map((v) => `<line class="tick" x1="${X(v)}" x2="${X(v)}" y1="0" y2="${H - 14}"/>${roomy ? `<text x="${X(v)}" y="${H - 2}" text-anchor="middle">${signed(v, 0)}</text>` : ""}`).join("") +
      `<line class="zero" x1="${X(0)}" x2="${X(0)}" y1="0" y2="${H - 14}"/>` + pts.map(dot).join("") +
      `<line class="iv" x1="${X(rec.lo)}" x2="${X(rec.hi)}" y1="${iy}" y2="${iy}"/><path class="mid" d="M${X(rec.hl)} ${iy - 6}l5 6l-5 6l-5 -6z"/>` +
      `<text x="${X(0) - 8}" y="${H - 2}" text-anchor="end">← ${esc(second)}</text><text x="${X(0) + 8}" y="${H - 2}">${esc(first)} →</text></svg>`;
  };
  rows.forEach((r) => { draw(r); let w = r.el.clientWidth; new ResizeObserver(() => { if (r.el.clientWidth !== w) { w = r.el.clientWidth; draw(r); } }).observe(r.el); });
  // hover or tap a dot: its dataset lights up in every row, so a reader can follow one dataset through the comparisons
  const tip = $("termtip");
  const show = (e) => {
    const c = e.target.closest?.("circle[data-d]");
    rows.forEach(({ el }) => el.querySelectorAll("circle").forEach((x) => x.classList.toggle("on", !!c && x.dataset.d === c.dataset.d)));
    if (!c) { tip.classList.remove("on"); return; }
    const { rec, first } = rows.find(({ el }) => el.contains(c)), v = rec.diff[c.dataset.d], b = c.getBoundingClientRect();
    tip.textContent = `${name[c.dataset.d] || c.dataset.d}: ${first} ${Math.abs(v) < 1e-9 ? "tied" : `${v > 0 ? "ahead" : "behind"} by ${Math.abs(v).toFixed(2)} points`}`;
    tip.style.left = Math.max(8, Math.min(innerWidth - 328, b.left - 20)) + "px"; tip.style.top = b.bottom + scrollY + 8 + "px"; tip.classList.add("on");
  };
  rows.forEach(({ el }) => { el.addEventListener("pointermove", show); el.addEventListener("click", show); el.addEventListener("pointerleave", () => show({ target: document })); });
  return R;
}
