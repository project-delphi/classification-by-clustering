// The evidence page uses results.json for the benchmark and costs.json for the separate HIGGS profile.
import { $, chrome, css, esc, getJSON, pressed, reduce } from "./core.js";
import { costs } from "./costs.js";
import { facts, fillBank } from "./facts.js";
import { strips } from "./forest.js";

// ================================================================= charts
// "ours" is the random-centre method: the closeness scores alone (RTC), and with the raw inputs and per-cell slopes (RTC-local)
const CODE = "rsc_l2", OURS = "rsc_local_l2";
const SHOW = [[OURS, "RTC-local (ours)", "--pink", "dot"], [CODE, "RTC (ours)", "--pink", "ring"],
  ["nystrom_l2", "Nyström", "--orange", "sq"], ["svm_rbf", "RBF SVM", "--yellow", "hex"], ["mlp", "Neural net (MLP)", "--violet", "x"], ["hgb", "Gradient boosting", "--ink", "tri"]];
const mark = (shape, x, y, color) => ({
  dot: `<circle cx="${x}" cy="${y}" r="6.5" fill="${color}" stroke="var(--panel)" stroke-width="2"/>`,
  ring: `<circle cx="${x}" cy="${y}" r="5" fill="var(--panel)" stroke="${color}" stroke-width="2.2"/>`,
  sq: `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
  tri: `<path d="M${x} ${y - 6.5}L${x + 6.5} ${y + 5}H${x - 6.5}Z" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
  hex: `<path d="M${x - 6} ${y}L${x - 3} ${y - 5.2}H${x + 3}L${x + 6} ${y}L${x + 3} ${y + 5.2}H${x - 3}Z" fill="${color}" stroke="var(--panel)" stroke-width="1.2"/>`,
  x: `<path d="M${x - 5} ${y - 5}L${x + 5} ${y + 5}M${x - 5} ${y + 5}L${x + 5} ${y - 5}" stroke="${color}" stroke-width="2.6"/>`,
})[shape];
const METRIC = { auc: "AUC", accuracy: "accuracy", r2: "R²" };
const clip = (s, n) => (s.length <= n ? s : s.slice(0, n - 1).replace(/[\s(]+$/, "") + "…");
const fmt = (v) => (v === null || v === undefined ? "–" : v.toFixed(3));

function results(R) {
  const B = R.benchmark, ds = B.datasets, nm = Object.fromEntries(B.methods.map((m) => [m.id, m.name]));
  const bus = ds.filter((d) => d.domain === "business");
  // counts in the text
  const nums = { datasets: ds.length, business: bus.length, svm: (R.svm_max_n || 10000).toLocaleString(), tabpfn: (R.tabpfn_max_n || 10000).toLocaleString(), tabpfncls: R.tabpfn_max_classes || 10, tabpfnfeat: R.tabpfn_max_features || 500, tabiclfeat: R.tabicl_max_features || 200 };
  const have = { business: bus.length > 0, combine: !!R.combine, large: ds.some((d) => d.large), realdata: bus.length > 0 || ds.some((d) => d.large), ablation: !!R.ablation,
    granularity: !!R.granularity, extensions: !!R.extensions,
    knobs: !!(R.granularity || R.extensions || R.combine || R.label_eff) };
  fillBank(R);
  document.querySelectorAll("[data-needs]").forEach((e) => {
    if (have[e.dataset.needs]) return;
    e.hidden = true;
    if (e.id) document.querySelectorAll(`#secnav a[href="#${e.id}"]`).forEach((a) => (a.hidden = true));
  });
  document.querySelectorAll("[data-n]").forEach((e) => { const v = nums[e.dataset.n]; if (v !== undefined) e.textContent = e.textContent.match(/^[A-Z]/) && e.dataset.n === "business" ? ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"][v] || v : v; });

  // ---- gap chart
  const filters = [["All", () => true], ["Science: classification", (d) => d.domain !== "business" && d.task === "classification"], ["Science: regression", (d) => d.domain !== "business" && d.task === "regression"], ["Business", (d) => d.domain === "business"], ["Large real-world", (d) => d.large]]
    .filter(([n]) => (n !== "Business" || bus.length) && (!n.startsWith("Large") || ds.some((d) => d.large)));
  let fi = 0;
  $("gapf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
  $("gaplegend").innerHTML = SHOW.map(([, n, c, s]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(s, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ") +
    `&nbsp;&nbsp; <svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="${css("--pink")}" stroke-opacity=".35" stroke-width="4"/></svg> from RTC to RTC-local &nbsp;&nbsp; ‹ › value beyond the edge of the scale. ` +
    `${SHOW.length} of ${B.methods.length} methods shown; the table in section 4 has most of the rest. Hover or tap a row for the scores.`;
  const excluded = ds.filter((d) => !(R.gap[d.id] && R.gap[d.id][OURS] !== null)).map((d) => d.name);
  $("gapnote").textContent = (excluded.length ? `Not shown: ${excluded.join(", ")}. A linear model already matches the trees there, so there is no gap to close. ` : "") +
    "On small, easy datasets (such as Wine) the gap is only a few test points, so this scale exaggerates noise.";
  const closed = ds.map((d) => R.gap[d.id]?.[CODE]).filter((v) => v != null).sort((a, b) => a - b), n = closed.length;
  $("gapsee").innerHTML = `<b>What to see.</b> RTC lies to the right of 0 on ${closed.filter((v) => v > 0).length} of these ${n} datasets, so it usually beats the linear model. It reaches 1 on only ${closed.filter((v) => v >= 1).length}. On the median dataset it closes ${((closed[(n - 1) >> 1] + closed[n >> 1]) / 2).toFixed(2)} of the gap to the best trees.`;
  const svg = $("gap"), fig = $("gapfig"), tip = $("tip");
  const lo = -0.6, hi = 1.3;
  const draw = () => {
    const rows = ds.filter(filters[fi][1]).filter((d) => R.gap[d.id] && R.gap[d.id][OURS] !== null);
    const W = svg.clientWidth, rowH = 30, top = 34, H = top + rows.length * rowH + 16;
    fig.style.minHeight = H + "px";
    const L = W < 520 ? 126 : 186, Rm = 26; // room for the names and, beside them, the ‹ of a value off the scale
    const X = (v) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - Rm);
    let s = "";
    for (const v of [-0.5, 0, 0.5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top - 8}" y2="${H - 10}" stroke="var(--rule)" stroke-width="${v === 0 || v === 1 ? 1.5 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
    s += `<text x="${X(0)}" y="${top - 14}" text-anchor="middle">linear = 0</text><text x="${X(1)}" y="${top - 14}" text-anchor="middle">best trees = 1</text>`;
    rows.forEach((d, r) => {
      const y = top + r * rowH + rowH / 2, gp = R.gap[d.id];
      s += `<text x="${L - 26}" y="${y + 4}" text-anchor="end" style="fill:var(--ink)">${esc(W < 520 ? clip(d.name, 15) : d.name)}</text>`;
      s += `<line x1="${X(gp[CODE])}" x2="${X(gp[OURS])}" y1="${y}" y2="${y}" stroke="var(--pink)" stroke-opacity=".35" stroke-width="4"/>`;
      for (const [m, , c, sh] of [...SHOW].reverse()) if (gp[m] !== null && gp[m] !== undefined) {
        s += `<g data-d="${d.id}">${mark(sh, X(gp[m]), y, `var(${c})`)}</g>`;
        if (gp[m] < lo) s += `<text x="${X(lo) - 9}" y="${y + 4}" text-anchor="end" style="fill:var(${c});font-weight:700">‹</text>`;
        if (gp[m] > hi) s += `<text x="${X(hi) + 9}" y="${y + 4}" style="fill:var(${c});font-weight:700">›</text>`;
      }
      s += `<rect x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-d="${d.id}"/>`;
    });
    svg.innerHTML = s;
  };
  const showTip = (e) => {
    const t = e.target.closest("[data-d]");
    if (!t) { tip.style.opacity = 0; return; }
    const d = ds.find((x) => x.id === t.dataset.d), m = B.mean[d.id];
    tip.textContent = `${d.name} (${METRIC[d.metric]}): linear ${fmt(m.linear_l2)} · RTC ${fmt(m[CODE])} · RTC-local ${fmt(m[OURS])} · Nyström ${fmt(m.nystrom_l2)} · SVM ${fmt(m.svm_rbf)} · MLP ${fmt(m.mlp)} · boosting ${fmt(m.hgb)}`;
    const r = fig.getBoundingClientRect();
    tip.style.left = Math.max(4, Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4)) + "px"; tip.style.top = e.clientY - r.top + 14 + "px"; tip.style.opacity = 1;
  };
  svg.addEventListener("mousemove", showTip); svg.addEventListener("click", showTip);
  svg.addEventListener("mouseleave", () => (tip.style.opacity = 0));
  $("gapf").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; fi = +b.dataset.i; pressed($("gapf"), b); draw(); });
  new ResizeObserver(draw).observe(fig);

  // ---- who wins where: rank matrix + per-dataset scoreboard
  const order = [OURS, CODE, "kmtri_l2", "scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "scf_svm", "linear_l2", "linear_l1", "kmeans_l2", "rff_l2", "nystrom_l2", "svm_rbf", "knn", "mlp", "realmlp", "tabm", "rf", "hgb", "catboost", "tabpfn", "tabicl"].filter((m) => nm[m]);
  const rank = (d) => { // rank only the methods that ran; ties share a rank
    const row = B.mean[d.id], v = order.map((m) => row[m]).filter((x) => x !== null && x !== undefined);
    return Object.fromEntries(order.map((m) => [m, row[m] === null || row[m] === undefined ? null : 1 + v.filter((x) => x > row[m] + 1e-9).length]));
  };
  const CORE = [OURS, CODE, "scf_l2", "linear_l2", "nystrom_l2", "mlp", "hgb", "tabicl"].filter((m) => nm[m]);
  const mine = (m) => m === OURS || m === CODE;
  let wf = 0, all = false;
  $("whoall").addEventListener("click", () => { all = !all; $("whoall").setAttribute("aria-pressed", String(all)); drawWho(); });
  $("whof").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
  const shortName = (m) => nm[m].replace(" + L2", "").replace(" + L1", " L1").replace("Grad. boosting", "Boosting").replace("Random forest", "Forest");
  const drawWho = () => {
    const rows = ds.filter(filters[wf][1]);
    const cols = all ? order : CORE;
    $("whotbl").innerHTML = `<thead><tr><th>Dataset</th>${cols.map((m) => `<th><span>${esc(shortName(m))}</span></th>`).join("")}<th>Winner (of all ${order.length})</th></tr></thead><tbody>` +
      rows.map((d) => { const r = rank(d); return `<tr data-d="${d.id}" tabindex="0"><td>${esc(d.name)}</td>${cols.map((m) => r[m] === null ? `<td class="na" title="${esc(nm[m])}: not run">–</td>` : `<td class="r${Math.min(r[m], 9)}${mine(m) ? " ours" : ""}" title="${esc(nm[m])}: rank ${r[m]} of ${order.length}">${r[m]}</td>`).join("")}<td class="w">${esc(nm[R.winners[d.id]] || "")}</td></tr>`; }).join("") + "</tbody>";
    $("whoall").textContent = all ? `Show the ${CORE.length} main methods` : `Show all ${order.length} methods`;
  };
  const board = (id) => {
    const d = ds.find((x) => x.id === id), row = B.mean[id];
    $("whotbl").querySelectorAll("tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.d === id));
    $("bdh").textContent = d.name;
    $("bdm").textContent = `Score: ${METRIC[d.metric]} on held-out test data, mean over repeated splits. ${d.metric === "auc" ? "0.5 = guessing." : d.metric === "r2" ? "0 = predicting the mean." : ""}`;
    const items = order.filter((m) => row[m] !== null).map((m) => [m, row[m]]).sort((a, b) => b[1] - a[1]);
    const W = $("bd").clientWidth || 360, rh = 22, H = items.length * rh + 8, L = 130;
    const lo = Math.min(...items.map((x) => x[1])), hi = Math.max(...items.map((x) => x[1]));
    const base = lo - (hi - lo) * 0.25, Xs = (v) => L + ((v - base) / (hi - base || 1)) * (W - L - 52);
    $("bd").setAttribute("height", H); $("bd").style.height = H + "px";
    $("bd").innerHTML = items.map(([m, v], i) => `<text x="${L - 8}" y="${i * rh + 15}" text-anchor="end" style="fill:var(--ink)">${esc(nm[m])}</text><rect x="${L}" y="${i * rh + 4}" width="${Math.max(2, Xs(v) - L)}" height="${rh - 8}" rx="3" fill="var(${mine(m) ? "--pink" : m === "hgb" || m === "rf" ? "--ink" : m === "mlp" ? "--violet" : m === "rff_l2" || m === "nystrom_l2" || m === "svm_rbf" ? "--orange" : "--gray"})"/><text x="${Xs(v) + 6}" y="${i * rh + 15}">${v.toFixed(3)}</text>`).join("");
  };
  $("whof").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; wf = +b.dataset.i; pressed($("whof"), b); drawWho(); });
  $("whotbl").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-d]"); if (tr) board(tr.dataset.d); });
  $("whotbl").addEventListener("keydown", (e) => { const tr = e.target.closest("tr[data-d]"); if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); board(tr.dataset.d); } });
  drawWho(); board((bus[0] || ds[0]).id);
  // plain-language guide, counted from the winners
  const kinds = R.kinds || {}, wins = {};
  Object.entries(R.winners || {}).forEach(([d, m]) => { const k = kinds[m] || m; (wins[k] = wins[k] || []).push(ds.find((x) => x.id === d)?.name || d); });
  const blurb = { trees: "Tree ensembles (random forest, gradient boosting, CatBoost): tables of mixed or skewed features, such as most business data.", kernel: "Kernel methods (RBF SVM, random cosine features, Nyström): smooth numeric data.", "stacked clusters": "Stacked clusterings: small or low-dimensional data with a clear shape.", "neural network": "Neural networks (RealMLP, TabM, MLP): image-like and physics data, most large sets, and smooth numeric targets.", linear: "Linear models: small datasets, or targets that really are close to a straight-line function of the inputs.", neighbours: "Nearest neighbours: low-dimensional data with plenty of examples.", "single clustering": "One big clustering: rarely enough on its own.", "foundation model": "Tabular foundation models (TabPFN v2, TabICL): small and medium-sized tables of many kinds.", "random triangle codes": "Random centres (ours)." };
  $("guide").innerHTML = `<h3>Rules of thumb</h3><p class="tag">Wins counted from the table; the descriptions are our reading of ${Object.keys(R.winners || {}).length} datasets, not a statistical test.</p><ul>${Object.entries(wins).sort((a, b) => b[1].length - a[1].length).map(([k, v]) => `<li><b>${v.length}</b> ${esc(blurb[k] || k)} <span class="tag">${esc(v.join(", "))}</span></li>`).join("")}</ul>`;

  // ---- business cards
  // blurbs for the large sets; airlines and black_friday are also business sets, so both card grids use them
  const aboutL = { miniboone: "Particle physics: is a detector event an electron neutrino (signal) or a muon neutrino? Reconstructed-event variables from the MiniBooNE experiment.", diabetes130: "Hospital records from 130 US hospitals (1999–2008): will a diabetic patient be readmitted within 30 days? One visit per patient, so no patient is in both train and test.", airlines: "US domestic flights: will this flight arrive late? Airline, airports, day, departure time and scheduled length, all known before take-off.", black_friday: "Retail: how much will a customer spend on a product? Customer age, occupation and city, and the product's category codes.", sgemm: "GPU engineering: how long does a matrix-multiply kernel run under its tuning settings (log run time)? Strong interactions between settings." };
  const about = { bank_marketing: "Will a customer sign up for a term deposit after a phone campaign? (Portuguese bank)", fremtpl: "Will a French motor insurance policy report a claim this year? (Used to set insurance prices.)", cas_reserving: "Insurers pay claims over many years. From the first 3 years of payments, predict the share of premiums paid out in claims after 10 years. (Used to set aside reserves; real US filings.)", polish_bankruptcy: "Will a Polish company go bankrupt within 1 to 5 years? From 64 balance-sheet and profit-and-loss ratios.", taiwan_bankruptcy: "Will a Taiwanese listed company go bankrupt? From 95 financial ratios.", credit_default: "Will a credit-card client default next month? (Taiwan)", audit_risk: "Is a firm flagged high-risk in an external audit? (India) The flag is the auditors' own rule: high-risk unless every finding is in its lowest band. So this tests how well a method recovers a scoring rule, not fraud prediction.", dow_jones: "Will a Dow Jones stock go up next week? A buy signal from this week's prices and volumes. (2011)" };
  $("cards").innerHTML = bus.map((d) => {
    const row = B.mean[d.id], win = R.winners[d.id], lin = row.linear_l2;
    const pr = d.pos_rate ? ` Only ${(100 * d.pos_rate).toFixed(1)}% are positive: always answering "no" would be ${(100 * (1 - d.pos_rate)).toFixed(1)}% accurate, but its AUC is 0.5.` : "";
    return `<article class="card"><h3>${esc(d.name)}</h3><p>${esc((about[d.id] || aboutL[d.id] || "") + pr)}</p><dl>${d.n ? `<dt>Size</dt><dd>${d.n.toLocaleString()} rows × ${d.d} features</dd>` : ""}<dt>Score</dt><dd>${METRIC[d.metric]}</dd><dt>Best</dt><dd>${esc(nm[win])} ${fmt(row[win])}</dd><dt>Ours</dt><dd>RTC ${fmt(row[CODE])}, RTC-local ${fmt(row[OURS])}</dd><dt>Linear</dt><dd>${fmt(lin)}</dd></dl><button class="link" data-d="${d.id}">Scoreboard ↑</button></article>`;
  }).join("");
  $("cards").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (!b) return; board(b.dataset.d); $("who").scrollIntoView({ behavior: reduce ? "auto" : "smooth" }); });

  // ---- large real-world datasets
  const large = ds.filter((d) => d.large);
  if (large.length) {
    document.querySelectorAll('[data-n="largemin"]').forEach((e) => (e.textContent = (large.some((d) => d.n) ? Math.min(...large.filter((d) => d.n).map((d) => d.n)).toLocaleString() : "–")));
    $("lcards").innerHTML = large.map((d) => {
      const row = B.mean[d.id] || {}, win = (R.winners || {})[d.id];
      const pr = d.pos_rate ? ` ${(100 * d.pos_rate).toFixed(1)}% positive, so scored by AUC.` : "";
      return `<article class="card"><h3>${esc(d.name)}</h3><p>${esc((aboutL[d.id] || "") + pr)}</p><dl>${d.n ? `<dt>Size</dt><dd>${d.n.toLocaleString()} rows × ${d.d} features</dd>` : ""}<dt>Score</dt><dd>${METRIC[d.metric]}</dd><dt>Best</dt><dd>${esc(nm[win] || "–")} ${fmt(row[win])}</dd><dt>Ours</dt><dd>RTC ${fmt(row[CODE])}, RTC-local ${fmt(row[OURS])}</dd><dt>Linear</dt><dd>${fmt(row.linear_l2)}</dd></dl><button class="link" data-d="${d.id}">Scoreboard ↑</button></article>`;
    }).join("");
    $("lcards").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (!b) return; board(b.dataset.d); $("who").scrollIntoView({ behavior: reduce ? "auto" : "smooth" }); });
    document.querySelectorAll('[data-n="svmmax"]').forEach((e) => R.svm_max_n && (e.textContent = R.svm_max_n.toLocaleString()));
    const rows = large.map((d) => B.mean[d.id] || {}).filter((m) => m[OURS] != null);
    const beatLin = rows.filter((m) => m[OURS] > m.linear_l2 + 0.001).length;
    const tree = rows.filter((m) => Math.max(m.rf ?? -Infinity, m.hgb ?? -Infinity) > m[OURS] + 0.001).length;
    if (rows.length) $("largetake").textContent = `Across these ${rows.length} sets, RTC-local beats the linear model on ${beatLin} and trails the best tree ensemble on ${tree}. Click a card's "Scoreboard" for every method.`;
  }

  // ---- knobs a: granularity
  if (R.granularity) {
    const KMAX = R.granularity_kmax || 512, G = R.granularity, keys = Object.keys(G), dn = Object.fromEntries(ds.map((d) => [d.id, d]));
    let gk = keys.includes("kin8nm") ? "kin8nm" : keys[0];
    const GC = R.granularity_cols || {};
    if (GC["1"]) document.querySelectorAll('[data-n="grcols"]').forEach((e) => (e.textContent = (Math.round(GC["1"] / 100) * 100).toLocaleString()));
    $("grdata").innerHTML = keys.map((d) => `<button aria-pressed="${d === gk}" data-d="${d}">${esc(dn[d]?.name || d)}</button>`).join("");
    const s4 = $("gr");
    const drawGR = () => {
      const g = G[gk], W = s4.clientWidth, H = s4.clientHeight, ml = 52, mr = 16, mt = 14, mb = 42;
      const pts = [...g.kmeans, ...g.scale.map(([s, v]) => [KMAX * s, v])], ys = pts.map((p) => p[1]).filter((v) => v != null);
      let y0 = Math.min(...ys), y1 = Math.max(...ys); const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad;
      const x0 = Math.log2(2), x1 = Math.log2(Math.max(2048, ...pts.map((p) => p[0])));
      const X = (k) => ml + ((Math.log2(k) - x0) / (x1 - x0)) * (W - ml - mr), Y = (v) => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
      let s = "";
      for (let i = 0; i <= 4; i++) { const v = y0 + ((y1 - y0) * i) / 4; s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${ml - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
      [2, 8, 32, 128, 512, 2048].forEach((k) => (s += `<text x="${X(k)}" y="${H - mb + 18}" text-anchor="middle">${k}</text>`));
      s += `<text x="${(ml + W - mr) / 2}" y="${H - 6}" text-anchor="middle">number of cells k (log scale)</text>`;
      s += `<polyline fill="none" stroke="var(--gray)" stroke-width="2" points="${g.kmeans.map(([k, v]) => X(k) + "," + Y(v)).join(" ")}"/>` + g.kmeans.map(([k, v]) => `<circle cx="${X(k)}" cy="${Y(v)}" r="${k === g.kmeans_pick ? 6 : 3.5}" fill="${k === g.kmeans_pick ? "var(--panel)" : "var(--gray)"}" stroke="var(--gray)" stroke-width="2"><title>one k-means, k = ${k}: ${v.toFixed(3)}${k === g.kmeans_pick ? " (chosen on validation)" : ""}</title></circle>`).join("");
      if (g.scale.length) {
        s += `<polyline fill="none" stroke="var(--pink)" stroke-width="3" points="${g.scale.map(([sc, v]) => X(KMAX * sc) + "," + Y(v)).join(" ")}"/>` + g.scale.map(([sc, v]) => `<circle cx="${X(KMAX * sc)}" cy="${Y(v)}" r="${sc === 1 ? 7 : 4.5}" fill="${sc === 1 ? "var(--panel)" : "var(--pink)"}" stroke="var(--pink)" stroke-width="2.5"><title>bank with every k × ${sc}: ${v.toFixed(3)}</title></circle>`).join("");
        const frac = { 0.25: "×¼", 0.5: "×½", 1: "×1", 2: "×2" };
        s += g.scale.map(([sc, v]) => `<text x="${X(KMAX * sc)}" y="${Y(v) + 20}" text-anchor="middle" style="fill:var(--pink);font-size:11px">${frac[sc] || "×" + sc}</text>`).join("");
        const last = g.scale[g.scale.length - 1]; s += `<text x="${X(KMAX * last[0]) - 8}" y="${Y(last[1]) - 12}" text-anchor="end" style="fill:var(--pink);font-weight:600">stacked bank</text>`;
      }
      const lk = g.kmeans[g.kmeans.length - 1]; s += `<text x="${X(lk[0]) - 6}" y="${Y(lk[1]) + 18}" text-anchor="end" style="fill:var(--ink2);font-weight:600">one k-means</text>`;
      s4.innerHTML = s;
      const best = g.kmeans.reduce((a, b) => (b[1] > a[1] ? b : a)), base = (g.scale.find((x) => x[0] === 1) || [])[1];
      const d = dn[gk], unit = d && d.metric === "r2" ? "R²" : d && d.metric === "auc" ? "AUC" : "accuracy";
      $("grnote").textContent = `${dn[gk]?.name || gk} (${unit}). Best single k-means: k = ${best[0]}, ${best[1].toFixed(3)}. Stacked bank as benchmarked: ${base != null ? base.toFixed(3) : "–"}. Choosing k on validation: one k-means picks k = ${g.kmeans_pick} (${fmt(g.kmeans_sel)}); the bank picks scale ×${g.scale_pick} (${fmt(g.scale_sel)}).`;
    };
    $("grdata").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; gk = b.dataset.d; pressed($("grdata"), b); drawGR(); });
    new ResizeObserver(drawGR).observe($("grfig"));
  } else $("grfig").closest(".knob").hidden = true;

  // ---- knobs b: raw features and axis-aware clusterings, on the gap-closed scale
  if (R.extensions) {
    const Ex = R.extensions.rows, items = [["scf", "SCF (code only)", "ring", "--gray"], ["scf_raw", "SCF + raw inputs", "sq", "--teal"], ["extended+raw", "SCF + bins + triples + raw", "dot", "--pink"]];
    const val = (d, k) => k === "scf_raw" ? B.mean[d]?.scf_raw_l2 : Ex[d]?.[k];
    const gapOf = (d, v) => { const m = B.mean[d]; if (!m || v == null) return null; const t = Math.max(m.rf ?? -Infinity, m.hgb ?? -Infinity), den = t - m.linear_l2; return den > 0.005 ? (v - m.linear_l2) / den : null; };
    let xf = 0;
    $("exf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
    $("exnote").innerHTML = items.map(([, n, sh, c]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(sh, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ");
    const s5 = $("ex"), f5 = $("exfig"), tip5 = $("extip"), lo = -0.6, hi = 1.3;
    const drawEX = () => {
      const rows = ds.filter(filters[xf][1]).filter((d) => Ex[d.id] && gapOf(d.id, val(d.id, "scf")) !== null);
      const W = s5.clientWidth, rowH = 28, top = 30, H = top + rows.length * rowH + 12; f5.style.minHeight = H + "px";
      const L = W < 520 ? 122 : 160, X = (v) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - 24);
      let s = "";
      for (const v of [-0.5, 0, 0.5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top - 8}" y2="${H - 8}" stroke="var(--rule)" stroke-width="${v === 0 || v === 1 ? 1.5 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
      s += `<text x="${X(0)}" y="${top - 12}" text-anchor="middle">linear = 0</text><text x="${X(1)}" y="${top - 12}" text-anchor="middle">best trees = 1</text>`;
      rows.forEach((d, r) => {
        const y = top + r * rowH + rowH / 2, g = items.map(([k]) => gapOf(d.id, val(d.id, k)));
        s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" style="fill:var(--ink)">${esc(W < 520 ? clip(d.name, 15) : d.name)}</text>`;
        if (g[0] !== null && g[2] !== null) s += `<line x1="${X(g[0])}" x2="${X(g[2])}" y1="${y}" y2="${y}" stroke="var(--pink)" stroke-opacity=".3" stroke-width="4"/>`;
        items.forEach(([, , sh, c], j) => { if (g[j] !== null) s += mark(sh, X(g[j]), y, `var(${c})`); });
        s += `<rect x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-d="${d.id}"/>`;
      });
      s5.innerHTML = s;
    };
    s5.addEventListener("mousemove", (e) => {
      const t = e.target.closest("[data-d]"); if (!t) { tip5.style.opacity = 0; return; }
      const d = t.dataset.d, m = B.mean[d], e2 = Ex[d];
      tip5.textContent = `${ds.find((x) => x.id === d).name}: linear ${fmt(m.linear_l2)} · SCF ${fmt(e2.scf)} · +raw ${fmt(m.scf_raw_l2)} · +bins ${fmt(e2["scf+marginal"])} · +triples ${fmt(e2["scf+subspace"])} · +both+raw ${fmt(e2["extended+raw"])} · bins alone ${fmt(e2.marginal)} · boosting ${fmt(m.hgb)}`;
      const r = f5.getBoundingClientRect(); tip5.style.left = Math.max(4, Math.min(e.clientX - r.left + 12, r.width - tip5.offsetWidth - 4)) + "px"; tip5.style.top = e.clientY - r.top + 14 + "px"; tip5.style.opacity = 1;
    });
    s5.addEventListener("mouseleave", () => (tip5.style.opacity = 0));
    $("exf").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; xf = +b.dataset.i; pressed($("exf"), b); drawEX(); });
    new ResizeObserver(drawEX).observe(f5);
  } else $("exfig").closest(".knob").hidden = true;

  // ---- combining clusterings: mean change vs stacked hard partitions
  if (R.combine) {
    const names = { stack: "Stack (all, incl. graded codes)", consensus: "Consensus (1 clustering)", "consensus-ladder": "Consensus at 3 sizes", crossed: "Crossed pairs only", "stack+crossed": "Stack + crossed", "stack+consensus": "Stack + consensus" };
    const cols = R.combine.cols.filter((c) => c !== "stack-hard"), rows = Object.values(R.combine.rows);
    const means = cols.map((c) => { const v = rows.map((r) => r[c]).filter((x) => x != null); return [c, v.reduce((a, b) => a + b, 0) / (v.length || 1), v.filter((x) => x > 0.001).length]; }); // skip datasets where a variant could not be built
    const drawCB = () => {
      const s3 = $("cb"), W = s3.clientWidth, H = s3.clientHeight, narrow = W < 520, L = narrow ? 4 : 12 + 7 * Math.max(...means.map(([c]) => (names[c] || c).length)), rh = (H - 40) / means.length;
      // narrow screens: each row's name goes above its bar (beside it, long names ran off the left edge)
      const barY = (i) => 4 + i * rh + rh * (narrow ? 0.42 : 0.2), barH = rh * (narrow ? 0.45 : 0.6), midY = (i) => barY(i) + barH / 2 + 4;
      // scale spans the data (not symmetric) and leaves room on the right for the value labels; a negative bar's label
      // goes just right of the zero line, so it can never run into the row names on the left
      const vs = means.map((m) => m[1]), lo = Math.min(0, ...vs), hi = Math.max(0, ...vs), pad = 0.04 * (hi - lo || 1);
      // right margin sized from the longest value label (about 7px per character at the site's font size)
      const lab = ([, v, w]) => `${(100 * v).toFixed(1)} (better on ${w} of ${rows.length})`;
      const RT = 14 + 7 * Math.max(...means.map((m) => lab(m).length)), X = (v) => L + ((v - lo + pad) / (hi - lo + 2 * pad)) * Math.max(40, W - L - RT); // clamp: a very narrow container must not flip the axis
      s3.innerHTML = `<line x1="${X(0)}" x2="${X(0)}" y1="4" y2="${H - 28}" stroke="var(--ink2)"/>` + means.map(([c, v, w], i) => `<text x="${narrow ? L : L - 8}" y="${narrow ? barY(i) - 5 : midY(i)}" text-anchor="${narrow ? "start" : "end"}" style="fill:var(--ink)">${esc(names[c] || c)}</text><rect x="${Math.min(X(0), X(v))}" y="${barY(i)}" width="${Math.abs(X(v) - X(0))}" height="${barH}" rx="3" fill="var(${v > 0 ? "--pink" : "--gray"})"/><text x="${Math.max(X(0), X(v)) + 6}" y="${midY(i)}" text-anchor="start">${lab([c, v, w])}</text>`).join("") + `<text x="${W / 2}" y="${H - 8}" text-anchor="middle">${narrow ? "change × 100 vs stacked hard codes" : "mean change in score × 100 (0 = stacked hard clusterings)"}</text>`;
    };
    new ResizeObserver(drawCB).observe($("cbfig"));
  }

  // ---- label efficiency
  if (R.label_eff) {
    const keys = Object.keys(R.label_eff), names = Object.fromEntries(ds.map((d) => [d.id, d.name + (d.task === "regression" ? " (R²)" : "")]));
    let k = keys.includes("covertype") ? "covertype" : keys[0];
    $("ledata").innerHTML = keys.map((d) => `<button aria-pressed="${d === k}" data-d="${d}">${esc(names[d] || d)}</button>`).join("");
    const LS = [["scf_l2", "SCF + L2", "--pink", ""], ["rff_l2", "RFF", "--orange", ""], ["hgb", "Boosting", "--ink", ""], ["knn", "kNN", "--gray", "5 4"], ["linear_l2", "Linear", "--gray", ""]];
    const s2 = $("le"), f2 = $("lefig");
    const drawLE = () => {
      const W = s2.clientWidth, H = s2.clientHeight, ml = 58, mr = W < 520 ? 70 : 118, mt = 12, mb = 40;
      const D = R.label_eff[k], all = LS.flatMap(([m]) => (D[m] || []).map((p) => p[1]));
      let y0 = Math.min(...all), y1 = Math.max(...all); const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
      const fr = [...new Set(LS.flatMap(([m]) => (D[m] || []).map((p) => p[0])))].sort((a, b) => a - b);
      const X = (f) => ml + (Math.log(f / fr[0]) / Math.log(fr[fr.length - 1] / fr[0])) * (W - ml - mr), Y = (v) => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
      let s = "";
      for (let i = 0; i <= 5; i++) { const v = y0 + ((y1 - y0) * i) / 5; s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${ml - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
      fr.forEach((f, i) => { if (W < 520 && i % 2) return; s += `<text x="${X(f)}" y="${H - mb + 18}" text-anchor="middle">${f * 100 < 1 ? (f * 100).toFixed(1) : Math.round(f * 100)}%</text>`; });
      s += `<text x="${(ml + W - mr) / 2}" y="${H - 6}" text-anchor="middle">share of training labels used (log scale)</text>`;
      const task = ds.find((d) => d.id === k)?.task;
      s += `<text transform="translate(12 ${(mt + H - mb) / 2}) rotate(-90)" text-anchor="middle">test ${task === "regression" ? "R²" : "accuracy"}</text>`;
      const ends = [];
      for (const [m, name, c, dash] of [...LS].reverse()) {
        const P = D[m]; if (!P) continue;
        s += `<polyline fill="none" stroke="var(${c})" stroke-width="${m === "scf_l2" ? 3 : 2}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${P.map((p) => X(p[0]) + "," + Y(p[1])).join(" ")}"/>`;
        s += P.map((p) => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${m === "scf_l2" ? 4 : 3}" fill="var(${c})"><title>${esc(name)}: ${p[1].toFixed(3)} at ${(p[0] * 100).toFixed(1)}% labels</title></circle>`).join("");
        ends.push({ y: Y(P[P.length - 1][1]), name, c });
      }
      ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 16);
      s += ends.map((e) => `<text x="${W - mr + 8}" y="${e.y + 4}" style="fill:var(--ink)">${esc(W < 520 ? e.name.split(" ")[0] : e.name)}</text>`).join("");
      s2.innerHTML = s;
    };
    $("ledata").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; k = b.dataset.d; pressed($("ledata"), b); drawLE(); });
    new ResizeObserver(drawLE).observe(f2);
  } else $("lefig").closest(".knob").hidden = true;

  $("find").innerHTML = facts(R).findings.map(([head, text]) => `<li><b>${esc(head)}</b>${text}</li>`.replaceAll("k-means", '<span class="nowrap">k-means</span>')).join("");
}

chrome();
getJSON("costs.json").then(costs).catch((e) => console.warn("Cost profile unavailable", e));
strips().catch((e) => console.warn("no results file: run `make report`", e));
getJSON("results.json").then(results).catch((e) => { $("resh").textContent = "Results not built yet: run make report"; console.warn(e); });
