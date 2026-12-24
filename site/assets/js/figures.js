// The student guide's figures that the reader can move. The guide's source holds each figure's title, its "try this" list
// and what the reader should see; this file draws the stage between them. All the numbers come from worked.js and mini.js.
import { getJSON, pressed } from "./core.js";
import { rng } from "./mini.js";
import * as W from "./worked.js";

// ------------------------------------------------------------------ drawing
const PINK = "#d4145a", TEAL = "#0f7fa2", INK = "#06222e", MUTE = "#5b7480", LINE = "#b9d9e4", ICE = "#e3f1f6";
const NS = "http://www.w3.org/2000/svg", HALO = { stroke: "#fff", "stroke-width": 5, "stroke-linejoin": "round", "paint-order": "stroke" }; // keeps a word readable where a line crosses it
const put = (node, attrs, kids) => {
  for (const [k, v] of Object.entries(attrs)) if (k.startsWith("on")) node.addEventListener(k.slice(2), v); else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v === true ? "" : v);
  node.append(...kids.flat().filter((c) => c !== null && c !== undefined && c !== false)); return node;
};
const s = (tag, attrs = {}, ...kids) => put(document.createElementNS(NS, tag), attrs, kids);
const h = (tag, attrs = {}, ...kids) => put(document.createElement(tag), attrs, kids);
const text = (x, y, words, attrs = {}) => s("text", { x, y, fill: INK, "font-size": 15, ...attrs }, String(words));
const line = (x1, y1, x2, y2, attrs = {}) => s("line", { x1, y1, x2, y2, stroke: LINE, "stroke-width": 1, ...attrs });
const poly = (pts, attrs = {}) => s("polyline", { points: pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" "), fill: "none", stroke: PINK, "stroke-width": 2.5, "stroke-linejoin": "round", ...attrs });
const scale = (a, b, A, B) => (v) => A + ((v - a) / (b - a)) * (B - A);
const range = (a, b, n) => Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);

// ------------------------------------------------------------------ words and numbers, with a real minus sign
const num = (v, d = 2) => { const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v; return (r < 0 ? "−" : "") + Math.abs(r).toFixed(d); };
const short = (v, d = 2) => num(v, d).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, ""); // 2.50 -> 2.5, 3.00 -> 3
const plus = (v, d = 2) => (v < 0 && Math.abs(v) >= 0.5 * 10 ** -d ? " − " : " + ") + num(Math.abs(v), d); // the next term of a sum
const many = (n, one, more = one + "s") => `${n.toLocaleString("en")} ${n === 1 ? one : more}`;

// ------------------------------------------------------------------ controls
function slider(label, { min, max, step, value, show = (v) => short(v), wide = false }, on) {
  const out = h("output"), input = h("input", { type: "range", min, max, step, value });
  const say = () => { out.textContent = show(+input.value); input.setAttribute("aria-valuetext", show(+input.value)); };
  input.addEventListener("input", () => { say(); on(+input.value); }); say();
  const box = h("label", { class: "ctl" + (wide ? " wide" : "") }, h("span", {}, label, " ", out), input);
  box.set = (v) => { input.value = v; say(); on(+input.value); };
  box.quiet = (v) => { input.value = v; say(); };
  return box;
}
function choice(label, options, value, on) { // a row of buttons, one of them pressed
  const row = h("span", { class: "seg" + (options.length > 4 ? " many" : ""), role: "group", "aria-label": label });
  for (const [key, name] of options) row.append(h("button", { type: "button", "aria-pressed": String(key === value), "data-key": key }, name));
  row.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { pressed(row, b); on(b.dataset.key); } });
  return h("span", { class: "ctl" }, h("span", {}, label), row);
}
const button = (name, on, attrs = {}) => h("button", { type: "button", class: "act", onclick: on, ...attrs }, name);
const bar = (...kids) => h("div", { class: "live-bar" }, ...kids);
const jumps = (label, values, go) => h("span", { class: "ctl" }, h("span", {}, label), h("span", { class: "seg" }, ...values.map((v) => h("button", { type: "button", onclick: () => go(v) }, short(v)))));
function stage(box, W0, H0, label) { // the picture, and the line of words under it that a screen reader hears
  const pic = s("svg", { viewBox: `0 0 ${W0} ${H0}`, role: "img", "aria-label": label }), read = h("p", { class: "live-read", "aria-live": "polite" });
  return { pic, read, draw: (...kids) => pic.replaceChildren(...kids.flat(2).filter(Boolean)), say: (...kids) => read.replaceChildren(...kids.flat(3)) };
}
const b = (words) => h("b", {}, String(words));
const dragX = (pic, invert, go) => { // press or drag anywhere on the picture to move the point
  const at = (e) => { const r = pic.getBoundingClientRect(), v = pic.viewBox.baseVal; go(invert(((e.clientX - r.left) / r.width) * v.width)); };
  pic.style.cursor = "ew-resize"; pic.style.touchAction = "pan-y";
  pic.addEventListener("pointerdown", (e) => { pic.setPointerCapture(e.pointerId); at(e); });
  pic.addEventListener("pointermove", (e) => { if (pic.hasPointerCapture(e.pointerId)) at(e); });
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ------------------------------------------------------------------ sitting 1: three weights add up
function stairs(box) {
  let x = 0.2, fourth = "none", M, sets;
  const X = scale(0, 1, 52, 744), pi = (i) => "π" + "₁₂₃₄"[i], S = stage(box, 760, 10, "Number lines cut into cells, with a weight in each cell, above the staircase that the sum of the weights makes");
  const fit = () => { sets = W.FOURTH[fourth] ? [...W.CUTS, W.FOURTH[fourth]] : W.CUTS; M = W.staircase(sets); };
  const draw = () => {
    const top = 44 * sets.length + 26, Y = scale(0, 1, top + 170, top), out = [], front = [];
    S.pic.setAttribute("viewBox", `0 0 760 ${top + 200}`);
    sets.forEach((cuts, i) => {
      const y = 8 + 44 * i, edge = [0, ...cuts, 1], on = W.cell(x, cuts);
      out.push(text(8, y + 23, pi(i), { "font-size": 19 }));
      M.weights[i].forEach((w, c) => {
        const x0 = X(edge[c]) + 1.5, x1 = X(edge[c + 1]) - 1.5, hot = c === on, tint = hot ? PINK : ICE;
        out.push(s("rect", { x: x0, y, width: x1 - x0, height: 36, rx: 4, fill: tint }));
        front.push(text((x0 + x1) / 2, y + 23, short(w, 4), { ...HALO, stroke: tint, "text-anchor": "middle", "font-size": 16, "font-weight": hot ? 700 : 400, fill: hot ? "#fff" : INK }));
      });
    });
    for (const v of [0, 0.5, 1]) out.push(line(X(0), Y(v), X(1), Y(v)), text(X(0) - 8, Y(v) + 4, v, { "text-anchor": "end", fill: MUTE }));
    out.push(line(X(0), Y(0), X(1), Y(1), { stroke: MUTE, "stroke-dasharray": "5 5" }), text(X(1), Y(1) + 50, "dashed: the target, y = x", { ...HALO, "text-anchor": "end", fill: MUTE }));
    const edge = [0, ...M.walls, 1];
    M.walls.forEach((v) => out.push(text(X(v), Y(0) + 18, short(v), { "text-anchor": "middle", fill: MUTE, "font-size": 14 })));
    for (let j = 0; j + 1 < edge.length; j++) { const v = M.score((edge[j] + edge[j + 1]) / 2); out.push(line(X(edge[j]), Y(v), X(edge[j + 1]), Y(v), { stroke: PINK, "stroke-width": 4, "stroke-linecap": "round" })); }
    out.push(line(X(x), 0, X(x), Y(0), { stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "3 4" }), s("circle", { cx: X(x), cy: Y(M.score(x)), r: 7, fill: INK, stroke: "#fff", "stroke-width": 2 }));
    S.draw(out, front);
    const terms = sets.map((cuts, i) => [M.weights[i][W.cell(x, cuts)], `${pi(i)}, cell ${W.cell(x, cuts) + 1}`]);
    S.say(`Score at x = ${x.toFixed(2)}: `, terms.map(([w, name], i) => [i ? plus(w, 4).replace(/(\.\d{3})0$/, "$1") : short(w, 4), h("small", {}, ` (${name})`)]), ` + ${M.b.toFixed(1)} = `, b(M.score(x).toFixed(3)),
      h("br"), `${many(terms.length, "weight")} at a time, ${M.weights.flat().length} in all, and ${many(M.walls.length + 1, "different prediction")}.`);
  };
  const at = slider("x =", { min: 0, max: 0.99, step: 0.01, value: x, show: (v) => v.toFixed(2), wide: true }, (v) => { x = v; draw(); });
  box.append(bar(at, jumps("Go to", [0.3, 0.34, 0.5], at.set), choice("Fourth clustering", [["none", "none"], ["copy", "copy of π₂"], ["fresh", "cuts at 0.1 and 0.9"]], fourth, (k) => { fourth = k; fit(); draw(); })), S.pic, S.read);
  dragX(S.pic, scale(52, 744, 0, 1), (v) => at.set(clamp(Math.round(v * 100) / 100, 0, 0.99)));
  fit(); draw();
}

// ------------------------------------------------------------------ sitting 2: distances, their average, and what is missing up to it
function code(box) {
  let x = 4;
  const S = stage(box, 760, 330, "The point on a line with four centres, a bar for its distance to each centre, and the average distance"), X = scale(-3, 13, 24, 736), D = scale(0, 13, 118, 508);
  const draw = () => {
    const z = W.LINE.map((c) => Math.abs(x - c)), avg = z.reduce((p, q) => p + q) / 4, t = W.row(x), hot = W.row(x, "one-hot"), near = hot.indexOf(1), out = [];
    const edge = [-3, ...W.WALLS, 13];
    out.push(s("rect", { x: X(edge[near]), y: 14, width: X(edge[near + 1]) - X(edge[near]), height: 42, fill: ICE }), line(X(-3), 42, X(13), 42, { stroke: INK, "stroke-width": 1.4 }));
    W.WALLS.forEach((v) => out.push(line(X(v), 14, X(v), 56, { stroke: MUTE, "stroke-dasharray": "4 4" })));
    W.LINE.forEach((c) => out.push(s("path", { d: `M${X(c) - 5},37l10,10m0,-10l-10,10`, stroke: INK, "stroke-width": 2.2 }), text(X(c), 66, c, { "text-anchor": "middle", "font-size": 14 })));
    out.push(s("circle", { cx: X(x), cy: 42, r: 8, fill: PINK, stroke: "#fff", "stroke-width": 2 }), text(X(x), 24, "x", { "text-anchor": "middle", fill: PINK, "font-weight": 700 }));
    out.push(text(D(0), 94, "distance", { fill: MUTE }), text(588, 94, "one-hot", { "text-anchor": "middle", fill: MUTE }), text(684, 94, "triangle", { "text-anchor": "middle", fill: MUTE }));
    z.forEach((d, j) => {
      const y = 104 + 48 * j, wide = D(avg) - D(d);
      out.push(text(106, y + 22, "centre at " + W.LINE[j], { "text-anchor": "end" }), s("rect", { x: D(0), y: y + 2, width: Math.max(0, D(d) - D(0)), height: 30, fill: d < avg ? "#9ccbdb" : "#d5e2e7" }));
      out.push(text(d > 0.9 ? D(d) - 8 : D(0) + 6, y + 22, short(d, 1), { "text-anchor": d > 0.9 ? "end" : "start", fill: INK, opacity: d > 0.9 || wide < 30 ? 1 : 0 }));
      if (wide > 0) out.push(s("rect", { x: D(d), y: y + 2, width: wide, height: 30, fill: PINK }), wide > 8 + 8 * short(t[j]).length && text((D(d) + D(avg)) / 2, y + 22, short(t[j]), { "text-anchor": "middle", fill: "#fff", "font-weight": 700 }));
      out.push(text(588, y + 23, hot[j], { "text-anchor": "middle", "font-size": 19, "font-weight": hot[j] ? 700 : 400, fill: hot[j] ? INK : MUTE }), text(684, y + 23, short(t[j]), { "text-anchor": "middle", "font-size": 19, "font-weight": t[j] ? 700 : 400, fill: t[j] ? PINK : MUTE }));
    });
    out.push(line(D(avg), 98, D(avg), 290, { stroke: INK, "stroke-width": 1.8, "stroke-dasharray": "6 4" }), text(D(avg), 308, `average ${short(avg)}`, { "text-anchor": "middle", "font-weight": 700 }));
    S.draw(out);
    S.say(`At x = ${short(x, 1)} the triangle code is `, b(`(${t.map((v) => short(v)).join(", ")})`), ` and the one-hot code is (${hot.join(", ")}).`);
  };
  const at = slider("x =", { min: -3, max: 13, step: 0.1, value: x, show: (v) => short(v, 1), wide: true }, (v) => { x = Math.round(v * 10) / 10; draw(); });
  box.append(bar(at, jumps("Go to", [2, 4.4, 4.6, 9, 13], at.set)), S.pic, S.read);
  dragX(S.pic, scale(24, 736, -3, 13), (v) => at.set(clamp(v, -3, 13)));
  draw();
}

// ------------------------------------------------------------------ sitting 2: four weights choose a slope
function bend(box) {
  const start = [0, 2, 1, 0]; let w = [...start], kind = "triangle";
  const S = stage(box, 760, 300, "Four columns times their weights, and their sum"), X = scale(-1, 10, 40, 744), TINT = ["#0f7fa2", "#5a6fc0", "#1f7a55", "#a06a10"];
  const score = (v) => W.row(v, kind).reduce((p, t, j) => p + t * w[j], 0);
  const draw = () => {
    const grid = range(-1, 10, 440), parts = w.map((_, j) => grid.map((v) => W.row(v, kind)[j] * w[j])), sum = grid.map(score);
    const hi = Math.max(kind === "triangle" ? 7 : 3, ...sum, ...parts.flat()) * 1.08, lo = Math.min(kind === "triangle" ? -1 : -0.5, ...sum, ...parts.flat()) * 1.08;
    const Y = scale(lo, hi, 262, 14), out = [], tick = hi - lo > 24 ? 10 : hi - lo > 12 ? 5 : hi - lo > 5 ? 2 : 1;
    out.push(s("rect", { x: X(3), y: 14, width: X(4) - X(3), height: 248, fill: "#fde6ee" }));
    for (let v = Math.ceil(lo / tick) * tick; v <= hi; v += tick) out.push(line(X(-1), Y(v), X(10), Y(v), { stroke: v ? "#e1edf2" : MUTE }), text(X(-1) - 8, Y(v) + 4, short(v), { "text-anchor": "end", fill: MUTE }));
    W.LINE.forEach((c, j) => out.push(s("path", { d: `M${X(c) - 5},257l10,10m0,-10l-10,10`, stroke: TINT[j], "stroke-width": 2.4 })));
    for (let v = 0; v <= 9; v++) out.push(text(X(v), 286, v, { "text-anchor": "middle", fill: MUTE, "font-size": 14 }));
    const path = (f) => { const runs = [[]]; f.forEach((v, i) => { if (kind !== "triangle" && i && Math.abs(v - f[i - 1]) > 1e-9) runs.push([]); runs.at(-1).push([X(grid[i]), Y(v)]); }); return runs; }; // a one-hot column jumps: no line between its steps
    parts.forEach((f, j) => { if (w[j]) path(f).forEach((r) => out.push(poly(r, { stroke: TINT[j], "stroke-width": 1.6, opacity: 0.85 }))); });
    path(sum).forEach((r) => out.push(poly(r, { "stroke-width": 4 })));
    for (const [v, side] of [[3, "end"], [4, "start"]]) out.push(s("circle", { cx: X(v), cy: Y(score(v)), r: 6.5, fill: INK, stroke: "#fff", "stroke-width": 2 }), text(X(v) + (side === "end" ? -11 : 11), Y(score(v)) - 9, short(score(v)), { "text-anchor": side, "font-weight": 700, "font-size": 18 }));
    S.draw(out);
    const change = score(4) - score(3);
    S.say(...(kind === "triangle"
      ? [`From 3 to 4 the second entry falls by 1 and the third rises by 1, so the sum changes by −1 × ${short(w[1])} + 1 × ${short(w[2])} = `, b(short(change)), "."]
      : ["3 and 4 are in the same cell, so the same weight counts at both and the sum changes by ", b("0"), "."]));
  };
  const knobs = w.map((v, j) => slider(`Centre at ${W.LINE[j]}:`, { min: -2, max: 3, step: 0.5, value: v }, (n) => { w[j] = n; draw(); }));
  knobs.forEach((k, j) => k.style.setProperty("--tint", TINT[j]));
  box.append(bar(choice("Code", [["triangle", "triangle"], ["one-hot", "one-hot"]], kind, (k) => { kind = k; draw(); }), button("Back to 0, 2, 1, 0", () => { w = [...start]; knobs.forEach((k, j) => k.quiet(w[j])); draw(); })), bar(...knobs), S.pic, S.read);
  draw();
}

// ------------------------------------------------------------------ sitting 2: fit a wave
function fit(box) {
  const SIZES = [2, 3, 4, 6, 8, 12, 16, 24, 32, 40];
  let kind = "triangle", from = "even", k = 8, power = -2, draws = 1, data = 3;
  const S = stage(box, 760, 280, "Noisy dots, the wave they come from, and the fitted curve"), X = scale(0, 1, 30, 744), Y = scale(-1.9, 1.9, 252, 8);
  const redraw = button("New centres", () => { draws++; draw(); });
  const draw = () => {
    const train = W.samples(60, data), fresh = W.samples(1000, 1000 + data), C = W.centresFor(from, k, train.x, draws), m = W.fitWave(train, C, kind, 10 ** power), out = [];
    redraw.disabled = from === "even";
    for (const v of [-1, 0, 1]) out.push(line(X(0), Y(v), X(1), Y(v), { stroke: "#e1edf2" }), text(X(0) - 8, Y(v) + 4, short(v), { "text-anchor": "end", fill: MUTE }));
    out.push(poly(range(0, 1, 200).map((v) => [X(v), Y(W.wave(v))]), { stroke: MUTE, "stroke-width": 1.6, "stroke-dasharray": "5 5" }));
    train.x.forEach((v, i) => out.push(s("circle", { cx: X(v), cy: Y(train.y[i]), r: 3.4, fill: "#7fa3b1" })));
    const grid = range(0, 1, 700), f = grid.map(m.predict); let run = [];
    grid.forEach((v, i) => { if (kind === "one-hot" && i && Math.abs(f[i] - f[i - 1]) > 1e-9) { out.push(poly(run, { "stroke-width": 3 })); run = []; } run.push([X(v), Y(f[i])]); });
    out.push(poly(run, { "stroke-width": 3 }));
    C.forEach((c) => out.push(line(X(c), 258, X(c), 270, { stroke: INK, "stroke-width": 1.8 })));
    S.draw(out);
    const meter = (name, v) => h("span", { class: "meter" }, h("span", {}, name), h("i", { style: `--v:${clamp(v, 0, 1) * 100}%` }), b(num(v)));
    S.say(meter("R² on the 60 fitted dots", m.score(train)), meter("R² on 1,000 new dots", m.score(fresh)));
  };
  box.append(bar(choice("Code", [["triangle", "triangle"], ["one-hot", "one-hot"]], kind, (v) => { kind = v; draw(); }), choice("Centres", [["even", "evenly spaced"], ["random", "random dots"], ["kmeans", "k-means"]], from, (v) => { from = v; draw(); })),
    bar(slider("Number of centres:", { min: 0, max: SIZES.length - 1, step: 1, value: SIZES.indexOf(k), show: (i) => String(SIZES[i]) }, (i) => { k = SIZES[i]; draw(); }), slider("Penalty λ:", { min: -4, max: 3, step: 0.5, value: power, show: (p) => (10 ** p).toLocaleString("en", { maximumSignificantDigits: 1 }) }, (p) => { power = p; draw(); }), h("span", { class: "pair" }, button("New dots", () => { data++; draw(); }), redraw)), S.pic, S.read);
  draw();
}

// ------------------------------------------------------------------ sitting 3: through the weights, and through the training points
function routes(box) {
  let x = 6, y = [2, -2], lambda = 1;
  const S = stage(box, 760, 210, "The prediction at every place on the line, the two training points and the new point"), X = scale(0, 9, 40, 744), cards = h("div", { class: "cards" });
  const table = (title, head, rows, total) => h("table", {}, h("caption", {}, title), h("thead", {}, h("tr", {}, head.map((v) => h("th", { scope: "col" }, v)))), h("tbody", {}, rows.map((r) => h("tr", {}, r.map((v, i) => h(i ? "td" : "th", i ? {} : { scope: "row" }, v))))), h("tfoot", {}, h("tr", {}, h("th", { scope: "row", colspan: head.length - 1 }, "Prediction"), h("td", {}, b(num(total))))));
  const draw = () => {
    const m = W.twoRoutes(x, y, lambda), f = range(0, 9, 180).map((v) => [v, m.predict(v)]), hi = Math.max(3, ...y, ...f.map((p) => p[1])) + 1.6, lo = Math.min(-3, ...y, ...f.map((p) => p[1])) - 1.6, Y = scale(lo, hi, 180, 8), out = [];
    cards.replaceChildren(
      table("Route 1: one term per column", ["Column", "Entry", "Weight", "Product"], [...m.t.map((t, j) => ["centre at " + W.LINE[j], short(t), num(m.w[j]), num(t * m.w[j])]), ["intercept", "", "", num(m.b)]], m.one),
      table("Route 2: one term per training point", ["Point", "Similarity", "Coefficient", "Product"], [...m.a.map((a, i) => ["x = " + [3, 4][i], short(m.sim[i]), num(a), num(a * m.sim[i])]), ["intercept", "", "", num(m.b)]], m.two));
    for (let v = 0; v <= 9; v++) out.push(line(X(v), 8, X(v), 180, { stroke: "#eaf2f5" }), text(X(v), 201, v, { "text-anchor": "middle", fill: MUTE, "font-size": 14 }));
    for (const v of [Math.round(hi - 1.6), 0, Math.round(lo + 1.6)]) out.push(line(X(0), Y(v), X(9), Y(v), { stroke: v ? "#e1edf2" : MUTE }), text(X(0) - 8, Y(v) + 4, short(v), { "text-anchor": "end", fill: MUTE }));
    out.push(poly(f.map(([v, g]) => [X(v), Y(g)])));
    [3, 4].forEach((v, i) => out.push(s("circle", { cx: X(v), cy: Y(y[i]), r: 6, fill: "#fff", stroke: TEAL, "stroke-width": 3 }), text(X(v) + (i ? 4 : -4), Y(y[i]) + (y[i] >= m.predict(v) ? -11 : 22), `label ${short(y[i])}`, { ...HALO, "text-anchor": i ? "start" : "end", fill: TEAL })));
    out.push(line(X(x), 8, X(x), 180, { stroke: INK, "stroke-dasharray": "3 4" }), s("circle", { cx: X(x), cy: Y(m.one), r: 7.5, fill: PINK, stroke: "#fff", "stroke-width": 2 }));
    S.draw(out);
    S.say(`At x = ${short(x)} both routes predict `, b(num(m.one)), ".");
  };
  const at = slider("New point x =", { min: 0, max: 9, step: 0.5, value: x, wide: true }, (v) => { x = v; draw(); });
  box.append(bar(at, jumps("Go to", [5, 9], at.set)), bar(...[3, 4].map((p, i) => slider(`Label at ${p}:`, { min: -6, max: 6, step: 1, value: y[i] }, (v) => { y[i] = v; draw(); })), choice("Penalty λ", [["0.1", "0.1"], ["1", "1"], ["10", "10"], ["100", "100"]], "1", (v) => { lambda = +v; draw(); })), cards, S.pic, S.read);
  dragX(S.pic, scale(40, 744, 0, 9), (v) => at.set(clamp(v, 0, 9)));
  draw();
}

// ------------------------------------------------------------------ sitting 3: a poll of walls
function walls(box) {
  let p = [4, 6], copies = false, landed = [], r = rng(5);
  const LIMIT = 10000, S = stage(box, 760, 320, "Walls landing on a line with two points, and the share of walls that leave the points together"), X = scale(0, 10, 40, 744), N = scale(0, Math.log10(LIMIT), 40, 744), Y = scale(0, 1, 286, 128);
  const drop = (n) => { for (let i = 0; i < n && landed.length < LIMIT; i++) landed.push(copies ? 4.9 + 0.2 * r() : 10 * r()); draw(); };
  const clear = () => { landed = []; draw(); };
  const buttons = [1, 10, 100, 1000].map((n) => h("button", { type: "button", "aria-label": `Drop ${many(n, "wall")}`, onclick: () => drop(n) }, n.toLocaleString("en")));
  const draw = () => {
    const [lo, hi] = [...p].sort((q, t) => q - t), exact = 1 - (hi - lo) / 10, apart = (v) => v > lo && v < hi, out = [];
    out.push(s("rect", { x: X(lo), y: 14, width: X(hi) - X(lo), height: 52, fill: "#fde6ee" }), line(X(0), 40, X(10), 40, { stroke: INK, "stroke-width": 1.4 }));
    for (const v of landed.slice(-200)) out.push(line(X(v), 20, X(v), 60, { stroke: apart(v) ? PINK : "#7fa3b1", "stroke-width": 1.6, opacity: 0.75 }));
    for (const v of [0, 5, 10]) out.push(text(X(v), 86, v, { "text-anchor": "middle", fill: MUTE, "font-size": 14 }));
    p.forEach((v) => out.push(s("circle", { cx: X(v), cy: 40, r: 8, fill: INK, stroke: "#fff", "stroke-width": 2 })));
    // below: the poll as it grows, on a scale where every step to the right is ten times as many walls
    const usual = range(0, Math.log10(LIMIT), 80).map((e) => [N(e), Math.sqrt((exact * (1 - exact)) / 10 ** e)]);
    if (!copies) out.push(s("polygon", { points: [...usual.map(([x, e]) => [x, Y(Math.min(1, exact + e))]), ...usual.reverse().map(([x, e]) => [x, Y(Math.max(0, exact - e))])].map((q) => q.map((v) => v.toFixed(1)).join(",")).join(" "), fill: "#e4e9eb" }));
    for (const v of [0, 0.5, 1]) out.push(line(X(0), Y(v), X(10), Y(v), { stroke: "#e1edf2" }), text(32, Y(v) + 4, short(v), { "text-anchor": "end", fill: MUTE }));
    for (const v of [1, 10, 100, 1000, 10000]) out.push(text(N(Math.log10(v)), 306, v.toLocaleString("en") + (v === 1 ? " wall" : ""), { "text-anchor": v === 1 ? "start" : v === LIMIT ? "end" : "middle", fill: MUTE, "font-size": 14 }));
    out.push(line(X(0), Y(exact), X(10), Y(exact), { stroke: INK, "stroke-width": 1.4, "stroke-dasharray": "6 4" }), text(744, Y(exact) + (exact > 0.85 ? 16 : -7), `random walls, in the long run: ${short(exact)}`, { "text-anchor": "end" }), text(40, 112, "share of walls that say “together”", { fill: MUTE }));
    let together = 0; const path = []; landed.forEach((v, i) => { together += !apart(v); if (i < 200 || i % 25 === 0 || i === landed.length - 1) path.push([N(Math.log10(i + 1)), Y(together / (i + 1))]); });
    if (path.length) out.push(poly(path), s("circle", { cx: path.at(-1)[0], cy: path.at(-1)[1], r: 6, fill: PINK, stroke: "#fff", "stroke-width": 2 }));
    S.draw(out);
    buttons.forEach((q) => (q.disabled = landed.length >= LIMIT));
    S.say(...(landed.length ? [`${many(together, "wall")} of ${landed.length.toLocaleString("en")} left the two points together: `, b(num(together / landed.length)), "."] : ["No walls yet. Drop one."]));
  };
  const place = (i) => (v) => { p[i] = v; draw(); };
  box.append(bar(slider("One point:", { min: 0, max: 10, step: 0.5, value: p[0] }, place(0)), slider("The other:", { min: 0, max: 10, step: 0.5, value: p[1] }, place(1)), choice("The walls", [["any", "land anywhere"], ["near", "nearly agree"]], "any", (v) => { copies = v === "near"; clear(); })), bar(h("span", { class: "ctl" }, h("span", {}, "Drop this many walls"), h("span", { class: "seg" }, ...buttons)), button("Start again", clear)), S.pic, S.read);
  draw();
}

// ------------------------------------------------------------------ sitting 4: the hiker
function hiker(box) {
  let decimals = 4, power = -4;
  const S = stage(box, 760, 270, "A valley that gets flatter towards its lowest point, and where the hiker stopped"), X = scale(0, 8, 40, 744), Y = scale(0, 0.72, 226, 14), sup = (n) => String(n).replace(/./g, (c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
  const draw = () => {
    const t = W.hike(decimals, 10 ** power), out = [], flag = (w, words, tint, up) => [line(X(w), Y(W.height(w)), X(w), Y(W.height(w)) - up, { stroke: tint, "stroke-width": 2 }), text(X(w), Y(W.height(w)) - up - 8, words, { "text-anchor": "middle", fill: tint, "font-weight": 700 })];
    out.push(s("path", { d: `M${X(0)},244` + range(0, 8, 160).map((w) => `L${X(w).toFixed(1)},${Y(W.height(w)).toFixed(1)}`).join("") + `L${X(8)},244Z`, fill: ICE }), poly(range(0, 8, 160).map((w) => [X(w), Y(W.height(w))]), { stroke: TEAL }));
    const every = Math.ceil(t.path.length / 400);
    t.path.forEach((w, i) => { if (i < 60 || i % every === 0) out.push(s("circle", { cx: X(w), cy: Y(W.height(w)), r: 2.6, fill: PINK })); });
    out.push(flag(W.VALLEY, "lowest point", TEAL, 34), flag(t.w, "stopped here", PINK, 78), s("circle", { cx: X(t.w), cy: Y(W.height(t.w)), r: 7, fill: PINK, stroke: "#fff", "stroke-width": 2 }));
    for (let v = 0; v <= 8; v++) out.push(text(X(v), 262, v, { "text-anchor": "middle", fill: MUTE, "font-size": 14 }));
    out.push(text(X(0) + 26, 26, "loss", { fill: MUTE }), text(744, 240, "weight", { "text-anchor": "end", fill: MUTE }));
    S.draw(out);
    const over = t.slope / 10 ** power;
    S.say(`Stopped after ${many(t.steps, "step")}, at a weight of `, b(t.w.toFixed(2)), ` (lowest point: ${W.VALLEY.toFixed(2)}). `, b(t.why === "slope" ? "Reason: the slope is below the tolerance." : "Reason: two altimeter readings in a row were the same."),
      t.why === "slope" ? "" : ` The slope here is still ${over >= 10 ? "about " + Number(over.toPrecision(1)).toLocaleString("en") : over.toPrecision(2)} times the tolerance.`);
  };
  box.append(bar(slider("The altimeter shows", { min: 2, max: 10, step: 1, value: decimals, show: (v) => `${v} decimals` }, (v) => { decimals = v; draw(); }), slider("Tolerance for the slope:", { min: -8, max: -2, step: 1, value: power, show: (v) => "10" + sup(v) }, (v) => { power = v; draw(); })), S.pic, S.read);
  draw();
}

// ------------------------------------------------------------------ sitting 5: leave datasets out, and the verdict moves
const NAME = { rsc_l2: "RTC", kmtri_l2: "LTC", scf_l2: "SCF", rsc_local_l2: "RTC-local", scf_local_l2: "SCF-local", nystrom_l2: "Nyström", linear_pca_l2: "Linear (PCA)", linear_l2: "Linear" };
async function verdict(box) {
  const { planned, benchmark } = await getJSON("results.json");
  let at = 0; const gone = new Set(), full = W.judge(planned), called = Object.fromEntries(benchmark.datasets.map((d) => [d.id, d.name]));
  const list = h("div", { class: "rows" }), out = h("table", { class: "judge" }), read = h("p", { class: "visually-hidden", "aria-live": "polite" });
  const says = (j, c) => (j.better ? `${NAME[j.better === "a" ? c.a : c.b]} better` : "no difference shown"), signed = (v) => (v < 0 ? num(v) : "+" + num(v));
  const draw = () => {
    const c = planned[at], now = W.judge(planned, gone)[at], was = full[at], d = Object.entries(c.diff).sort((p, q) => q[1] - p[1]), top = Math.max(...d.map(([, v]) => Math.abs(v)));
    const focus = list.contains(document.activeElement) ? document.activeElement.dataset.name : null;
    list.replaceChildren(...d.map(([name, v]) => h("button", { type: "button", "data-name": name, "aria-pressed": String(gone.has(name)), title: gone.has(name) ? "Put it back" : "Leave it out", class: v > 0 ? "win" : v < 0 ? "loss" : "tie", onclick: () => { gone.has(name) ? gone.delete(name) : gone.add(name); draw(); } },
      h("span", { class: "who" }, called[name] ?? name), h("span", { class: "track" }, h("i", { style: `--from:${v < 0 ? 50 - (50 * -v) / top : 50}%;--size:${(50 * Math.abs(v)) / top}%` })), h("span", { class: "val" }, v ? signed(v) : "tie"))));
    if (focus) list.querySelector(`[data-name="${focus}"]`)?.focus();
    const row = (name, j) => h("tr", {}, h("th", { scope: "row" }, name), [`${j.wins}/${j.ties}/${j.losses}`, signed(j.est), `${signed(j.lo)} to ${signed(j.hi)}`, j.corrected.toFixed(3), says(j, c)].map((v) => h("td", {}, v)));
    out.replaceChildren(h("thead", {}, h("tr", {}, h("td", {}), ["W/T/L", "HL", "95% interval", "Corrected p", "Verdict"].map((v) => h("th", { scope: "col" }, v)))), h("tbody", {}, row(`All ${d.length} datasets`, was), row(gone.size ? `Without ${gone.size}` : "Your choice", now)));
    out.classList.toggle("moved", says(now, c) !== says(was, c));
    read.textContent = `${gone.size ? many(gone.size, "dataset") + " left out" : "Every dataset is in"}. Verdict: ${says(now, c)}.`;
  };
  box.append(bar(choice("Comparison", planned.map((c, i) => [String(i), `${NAME[c.a]} vs ${NAME[c.b]}`]), "0", (v) => { at = +v; draw(); })), bar(button("Leave out the leader’s largest win", () => {
    const c = planned[at], lead = Math.sign(full[at].wins - full[at].losses), next = Object.entries(c.diff).filter(([n, v]) => !gone.has(n) && v * lead > 0).sort((p, q) => lead * (q[1] - p[1]))[0];
    if (next) { gone.add(next[0]); draw(); }
  }), button("Put them all back", () => { gone.clear(); draw(); })), out, list, read, h("p", { class: "fine" }, "Differences are in points. A bar to the right means that the first method is ahead. A dataset that you leave out is gone from all five comparisons, so the correction changes too. The rule’s “practically equivalent” verdict needs a further test, which this figure does not run."));
  draw();
}

const FIGURES = { "live-stairs": stairs, "live-code": code, "live-slope": bend, "live-fit": fit, "live-routes": routes, "live-walls": walls, "live-hiker": hiker, "live-verdict": verdict };
export function figures() {
  for (const [id, build] of Object.entries(FIGURES)) {
    const box = document.querySelector(`#${id} .live-stage`); if (!box) continue;
    const fallback = [...box.childNodes], sorry = (e) => { console.warn(id, e); box.replaceChildren(h("p", {}, "This figure could not start. The text around it says the same thing without it.")); };
    try { box.replaceChildren(); const wait = build(box); if (wait) { box.append(...fallback); wait.then(() => fallback.forEach((n) => n.remove()), sorry); } } catch (e) { sorry(e); }
  }
}
