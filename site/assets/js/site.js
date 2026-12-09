// Microsite for "Partitions all the way down". Every number shown comes from site/data/*.json (written by `cbc report`).
import * as THREE from "three";
import { $, css, esc, pct, getJSON, pressed, reduce, nice, onFirstView, visibleLoop, makeRenderer, fit, orbit, lights, cellColor, ramp, countUp, PINK, TEAL } from "./common.js";
import { codebook, softcodes, probe, families, kernel, highlight } from "./explainers.js";

{
  // ============================================================ page chrome
  addEventListener("scroll", () => { const h = document.documentElement; $("progress").style.width = (100 * h.scrollTop / (h.scrollHeight - h.clientHeight)) + "%"; }, { passive: true });
  // nav: "Contents" menu on narrow screens, and the link of the section being read is marked
  {
    const nav = $("sitenav"), btn = $("navbtn");
    const setOpen = (on) => { nav.classList.toggle("open", on); btn.setAttribute("aria-expanded", String(on)); };
    btn.addEventListener("click", () => setOpen(!nav.classList.contains("open")));
    nav.addEventListener("click", (e) => { if (e.target.closest("a")) setOpen(false); });
    addEventListener("keydown", (e) => { if (e.key === "Escape" && nav.classList.contains("open")) { setOpen(false); btn.focus(); } });
    // capture phase, so a scene control that stops propagation can't keep the menu open; tabbing out closes it too
    document.addEventListener("pointerdown", (e) => { if (!nav.contains(e.target)) setOpen(false); }, { capture: true });
    nav.addEventListener("focusout", (e) => { if (e.relatedTarget && !nav.contains(e.relatedTarget)) setOpen(false); });
    // the button toggles only the section list on tablets, and the whole panel (sections + docs) on phones;
    // breakpoints match site.css. Crossing one closes the menu so it can't reappear open on its own.
    const phone = matchMedia("(max-width:759px)"), folded = matchMedia("(max-width:1359px)");
    const syncMenu = () => { btn.setAttribute("aria-controls", phone.matches ? "navpanel" : "navsec"); setOpen(false); };
    phone.addEventListener("change", syncMenu); folded.addEventListener("change", syncMenu); syncMenu();
    const links = [...$("navsec").querySelectorAll("a")];
    const targets = links.map((a) => document.querySelector(a.getAttribute("href")));
    let ticking = false;
    const spy = () => {
      ticking = false;
      const line = 90; // just under the sticky nav
      let cur = -1;
      targets.forEach((t, i) => { if (t && !t.hidden && t.getBoundingClientRect().top <= line) cur = i; });
      links.forEach((a, i) => { a.classList.toggle("on", i === cur); if (i === cur) a.setAttribute("aria-current", "location"); else a.removeAttribute("aria-current"); });
    };
    const schedule = () => { if (!ticking) { ticking = true; requestAnimationFrame(spy); } };
    addEventListener("scroll", schedule, { passive: true });
    // resizes and late layout shifts (sections hidden once results load, images arriving) move the sections too
    new ResizeObserver(schedule).observe(document.body);
    spy();
  }
  const rio = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); rio.unobserve(e.target); } }), { threshold: 0.15 });
  document.querySelectorAll(".reveal, section h2, .steps > div, .card").forEach((el) => { el.classList.add("reveal"); rio.observe(el); });
  // glossary tooltips (hover, focus or tap)
  const tt = $("termtip");
  document.querySelectorAll(".term").forEach((t) => {
    t.tabIndex = 0;
    const show = () => { tt.textContent = t.dataset.def; const r = t.getBoundingClientRect(); tt.style.left = Math.max(8, Math.min(innerWidth - 328, r.left)) + "px"; tt.style.top = (r.bottom + scrollY + 8) + "px"; tt.classList.add("on"); };
    const hide = () => tt.classList.remove("on");
    t.addEventListener("mouseenter", show); t.addEventListener("focus", show); t.addEventListener("click", show);
    t.addEventListener("mouseleave", hide); t.addEventListener("blur", hide);
  });
  // code tabs + copy buttons
  $("tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("tabs").querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    $("tabs").closest(".codecard").querySelectorAll("pre code").forEach((c) => (c.hidden = c.id !== b.dataset.t));
  });
  document.querySelectorAll("[data-copy]").forEach((btn) => btn.addEventListener("click", async () => {
    const code = [...btn.closest(".codecard, pre").querySelectorAll("code")].find((c) => !c.hidden);
    try { await navigator.clipboard.writeText(code.textContent); btn.textContent = "Copied"; } catch { btn.textContent = "Select and copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  }));

  document.querySelectorAll("code.py").forEach(highlight);

  // ===================================================================== tower
  async function tower() {
    const T = await getJSON("site/data/tower.json");
    const G = T.grid, S = 10, M = T.tags.length, GAP = 0.5, BASE = 2.4;
    const canvas = $("tw"), stage = $("stage");
    const renderer = makeRenderer(canvas), scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200); camera.position.set(18, 17, 19.5);
    const controls = orbit(camera, canvas, 0.55); controls.target.set(0, (BASE + M * GAP) / 2 - 0.4, 0);
    fit(renderer, camera, stage); lights(scene);
    const geo = new THREE.PlaneGeometry(S, S, G - 1, G - 1); geo.rotateX(-Math.PI / 2);
    const colors = new Float32Array(G * G * 3); geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    scene.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, metalness: 0.02, side: THREE.DoubleSide })));
    const val = (arr, g, c) => arr[(G - 1 - g) * G + c];
    const H = 3.0;
    const toXZ = (x, y) => [((x - T.extent[0]) / (T.extent[1] - T.extent[0]) - 0.5) * S, -((y - T.extent[2]) / (T.extent[3] - T.extent[2]) - 0.5) * S];
    const pg = new THREE.BufferGeometry();
    const pp = new Float32Array(T.points.length * 3), pc = new Float32Array(T.points.length * 3);
    T.points.forEach(([x, y], i) => { const [X, Z] = toXZ(x, y); pp[3 * i] = X; pp[3 * i + 2] = Z; (T.y[i] ? PINK : TEAL).toArray(pc, 3 * i); });
    pg.setAttribute("position", new THREE.BufferAttribute(pp, 3)); pg.setAttribute("color", new THREE.BufferAttribute(pc, 3));
    scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.13, vertexColors: true })));
    function setSurface(m) {
      const P = T.cum[m - 1], pos = geo.attributes.position, c = new THREE.Color();
      for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) { const i = g * G + k, p = val(P, g, k); pos.setY(i, (p - 0.5) * H); ramp(p, c).toArray(colors, 3 * i); }
      pos.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals();
      T.points.forEach(([x, y], i) => {
        const col = Math.min(G - 1, Math.max(0, Math.round(((x - T.extent[0]) / (T.extent[1] - T.extent[0])) * (G - 1))));
        const row = Math.min(G - 1, Math.max(0, Math.round(((y - T.extent[2]) / (T.extent[3] - T.extent[2])) * (G - 1))));
        pp[3 * i + 1] = (P[row * G + col] - 0.5) * H + 0.12;
      });
      pg.attributes.position.needsUpdate = true;
    }
    const sheets = T.labels.map((lab, i) => {
      const cv = document.createElement("canvas"), px = 4; cv.width = cv.height = G * px;
      const cx = cv.getContext("2d");
      for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) { cx.fillStyle = cellColor(val(lab, g, k)); cx.fillRect(k * px, g * px, px, px); }
      cx.fillStyle = "rgba(6,34,46,.75)";
      for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) {
        const v = val(lab, g, k);
        if (k + 1 < G && val(lab, g, k + 1) !== v) cx.fillRect((k + 1) * px - 1, g * px, 1.5, px);
        if (g + 1 < G && val(lab, g + 1, k) !== v) cx.fillRect(k * px, (g + 1) * px - 1, px, 1.5);
      }
      const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter;
      const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(S, S), mat); mesh.rotation.x = -Math.PI / 2;
      const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(S, S)), new THREE.LineBasicMaterial({ color: 0x06222e, transparent: true, opacity: 0.25 }));
      frame.rotation.x = -Math.PI / 2;
      const grp = new THREE.Group(); grp.add(mesh, frame); grp.userData = { y: BASE + i * GAP, mat, frame };
      grp.position.y = grp.userData.y; scene.add(grp);
      return grp;
    });
    const slider = $("m"); slider.max = M;
    function setM(m) {
      slider.value = m; slider.style.setProperty("--fill", ((m - 1) / (M - 1)) * 100 + "%");
      sheets.forEach((s, i) => {
        const on = i < m;
        s.userData.mat.opacity = on ? (i === m - 1 ? 0.62 : 0.13) : 0.035;
        s.userData.frame.material.color.set(i === m - 1 ? 0xff2e7e : 0x06222e);
        s.userData.frame.material.opacity = on ? 0.7 : 0.18;
      });
      setSurface(m);
      $("acc").textContent = pct(T.cum_acc[m - 1]);
      $("blk").textContent = `${m} of ${M} clusterings stacked`;
      $("sheet").textContent = "Newest sheet: " + nice(T.tags[m - 1]);
    }
    let anim = null;
    slider.addEventListener("input", () => { anim = null; setM(+slider.value); });
    function replay() {
      if (reduce) { setM(M); return; }
      anim = { t0: performance.now() }; sheets.forEach((s) => (s.position.y = s.userData.y + 9)); setM(1);
    }
    $("play").addEventListener("click", replay);
    visibleLoop(stage, () => {
      if (anim) {
        const t = (performance.now() - anim.t0) / 1000, per = 0.32;
        sheets.forEach((s, i) => { const u = Math.min(1, Math.max(0, (t - i * per) / 0.6)), e = 1 - (1 - u) ** 3; s.position.y = s.userData.y + 9 * (1 - e); });
        const m = Math.min(M, 1 + Math.floor(t / per));
        if (m !== +slider.value) setM(m);
        if (t > M * per + 0.8) anim = null;
      }
      controls.update(); renderer.render(scene, camera);
    });
    // "try this" prompt, computed from the data: where does accuracy jump?
    const a = T.cum_acc; let j = 1;
    for (let i = 1; i < M; i++) if (a[i] - a[i - 1] > a[j] - a[j - 1]) j = i;
    $("twtry").innerHTML = `<b>Try this:</b> at 1 sheet the terrain is a set of flat plateaus, one per cell: with one clustering the model can only give each cell one probability (${pct(a[0])} test accuracy). ` +
      `Drag to sheet ${j + 1}: accuracy jumps from ${pct(a[j - 1])} to ${pct(a[j])} when ${esc(nice(T.tags[j]))} arrives${T.tags[j].startsWith("spectral") ? " (its cells follow the spiral arms)" : ""}. ` +
      `Then drag to ${M}: accuracy barely moves, but the terrain smooths, because overlapping cells let the edge fall between any one clustering's borders.`;
    setM(1); onFirstView(stage, replay);
  }

  // ================================================================= charts
  const SHOW = [["scf_local_l2", "SCF-local (ours)", "--pink", "dot"], ["scf_l2", "SCF + L2 (ours)", "--pink", "ring"],
    ["rff_l2", "Random cosine features (RFF)", "--orange", "sq"], ["svm_rbf", "RBF SVM", "--yellow", "hex"], ["mlp", "Neural net (MLP)", "--violet", "x"], ["hgb", "Gradient boosting", "--ink", "tri"]];
  const mark = (shape, x, y, color) => ({
    dot: `<circle cx="${x}" cy="${y}" r="6.5" fill="${color}" stroke="var(--panel)" stroke-width="2"/>`,
    ring: `<circle cx="${x}" cy="${y}" r="5" fill="var(--panel)" stroke="${color}" stroke-width="2.2"/>`,
    sq: `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
    tri: `<path d="M${x} ${y - 6.5}L${x + 6.5} ${y + 5}H${x - 6.5}Z" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
    hex: `<path d="M${x - 6} ${y}L${x - 3} ${y - 5.2}H${x + 3}L${x + 6} ${y}L${x + 3} ${y + 5.2}H${x - 3}Z" fill="${color}" stroke="var(--panel)" stroke-width="1.2"/>`,
    x: `<path d="M${x - 5} ${y - 5}L${x + 5} ${y + 5}M${x - 5} ${y + 5}L${x + 5} ${y - 5}" stroke="${color}" stroke-width="2.6"/>`,
  })[shape];
  const METRIC = { auc: "AUC", accuracy: "accuracy", r2: "R²" };
  const fmt = (v) => (v === null || v === undefined ? "–" : v.toFixed(3));

  function results(R) {
    const B = R.benchmark, ds = B.datasets, nm = Object.fromEntries(B.methods.map((m) => [m.id, m.name]));
    const bus = ds.filter((d) => d.domain === "business");
    // counts in the text
    const nums = { datasets: ds.length, business: bus.length, svm: (R.svm_max_n || 10000).toLocaleString(), tabpfn: (R.tabpfn_max_n || 10000).toLocaleString(), tabpfncls: R.tabpfn_max_classes || 10 };
    const have = { business: bus.length > 0, combine: !!R.combine, large: ds.some((d) => d.large),
      granularity: !!R.granularity, extensions: !!R.extensions, balance: !!R.balance,
      knobs: !!(R.granularity || R.extensions || R.balance || R.combine || R.label_eff) };
    document.querySelectorAll("[data-bank]").forEach((e) => { const [f, k] = e.dataset.bank.split("."), v = R.bank?.[f]?.[k]; if (v != null) e.textContent = v; });
    document.querySelectorAll("[data-needs]").forEach((e) => { if (!have[e.dataset.needs]) e.hidden = true; });
    if (R.activation && $("scres")) {
      const A = R.activation, sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);
      $("scres").textContent = `Is it the bump shape? On the same random codewords, swapping the triangle code for a Gaussian bump changed the score by ${sg(A.gaussian)} points on average (softmax ${sg(A.softmax)}, a triangle code scaled to add up to 1 ${sg(A["triangle-norm"])}).` +
        (Math.abs(A.gaussian) < 0.3 ? " So the shape alone is not the difference: Nyström's correction and its tuned width are the likely reasons for its edge." : "");
    }
    document.querySelectorAll("[data-n]").forEach((e) => { const v = nums[e.dataset.n]; if (v !== undefined) e.textContent = e.textContent.match(/^[A-Z]/) && e.dataset.n === "business" ? ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"][v] || v : v; });
    countUp(document.querySelector('[data-count="datasets"]'), ds.length);
    countUp(document.querySelector('[data-count="methods"]'), B.methods.length);

    // ---- gap chart
    const filters = [["All", () => true], ["Science: classification", (d) => d.domain !== "business" && d.task === "classification"], ["Science: regression", (d) => d.domain !== "business" && d.task === "regression"], ["Business", (d) => d.domain === "business"], ["Large real-world", (d) => d.large]]
      .filter(([n]) => (n !== "Business" || bus.length) && (!n.startsWith("Large") || ds.some((d) => d.large)));
    let fi = 0;
    $("gapf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
    $("gaplegend").innerHTML = SHOW.map(([, n, c, s]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(s, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ") +
      `&nbsp;&nbsp; <svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="${css("--pink")}" stroke-opacity=".35" stroke-width="4"/></svg> from SCF + L2 to SCF-local &nbsp;&nbsp; ‹ › value beyond the edge of the scale. ` +
      `${SHOW.length} of ${B.methods.length} methods shown; all of them are in the table in section 8. Hover or tap a row for the scores.`;
    const excluded = ds.filter((d) => !(R.gap[d.id] && R.gap[d.id].scf_local_l2 !== null)).map((d) => d.name);
    $("gapnote").textContent = (excluded.length ? `Not shown: ${excluded.join(", ")}. A linear model already matches the trees there, so there is no gap to close. ` : "") +
      "On small, easy datasets (such as Iris) the gap is only a few test points, so this scale exaggerates noise.";
    const svg = $("gap"), fig = $("gapfig"), tip = $("tip");
    const lo = -0.6, hi = 1.3;
    const draw = () => {
      const rows = ds.filter(filters[fi][1]).filter((d) => R.gap[d.id] && R.gap[d.id].scf_local_l2 !== null);
      const W = svg.clientWidth, rowH = 30, top = 34, H = top + rows.length * rowH + 16;
      fig.style.minHeight = H + "px";
      const L = W < 520 ? 110 : 170, Rm = 26;
      const X = (v) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - Rm);
      let s = "";
      for (const v of [-0.5, 0, 0.5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top - 8}" y2="${H - 10}" stroke="var(--rule)" stroke-width="${v === 0 || v === 1 ? 1.5 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
      s += `<text x="${X(0)}" y="${top - 14}" text-anchor="middle">linear = 0</text><text x="${X(1)}" y="${top - 14}" text-anchor="middle">best trees = 1</text>`;
      rows.forEach((d, r) => {
        const y = top + r * rowH + rowH / 2, gp = R.gap[d.id];
        s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" style="fill:var(--ink)">${esc(W < 520 ? d.name.slice(0, 13) : d.name)}</text>`;
        s += `<line x1="${X(gp.scf_l2)}" x2="${X(gp.scf_local_l2)}" y1="${y}" y2="${y}" stroke="var(--pink)" stroke-opacity=".35" stroke-width="4"/>`;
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
      tip.textContent = `${d.name} (${METRIC[d.metric]}): linear ${fmt(m.linear_l2)} · SCF-local ${fmt(m.scf_local_l2)} · RFF ${fmt(m.rff_l2)} · SVM ${fmt(m.svm_rbf)} · MLP ${fmt(m.mlp)} · boosting ${fmt(m.hgb)}`;
      const r = fig.getBoundingClientRect();
      tip.style.left = Math.max(4, Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4)) + "px"; tip.style.top = e.clientY - r.top + 14 + "px"; tip.style.opacity = 1;
    };
    svg.addEventListener("mousemove", showTip); svg.addEventListener("click", showTip);
    svg.addEventListener("mouseleave", () => (tip.style.opacity = 0));
    $("gapf").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; fi = +b.dataset.i; pressed($("gapf"), b); draw(); });
    new ResizeObserver(draw).observe(fig);

    // ---- who wins where: rank matrix + per-dataset scoreboard
    const order = ["scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "scf_svm", "rsc_l2", "linear_l2", "linear_l1", "kmeans_l2", "rff_l2", "nystrom_l2", "svm_rbf", "knn", "mlp", "realmlp", "tabm", "rf", "hgb", "catboost", "tabpfn"].filter((m) => nm[m]);
    const rank = (d) => { // rank only the methods that ran; ties share a rank
      const row = B.mean[d.id], v = order.map((m) => row[m]).filter((x) => x !== null && x !== undefined);
      return Object.fromEntries(order.map((m) => [m, row[m] === null || row[m] === undefined ? null : 1 + v.filter((x) => x > row[m] + 1e-9).length]));
    };
    const CORE = ["scf_local_l2", "scf_l2", "linear_l2", "kmeans_l2", "rff_l2", "mlp", "hgb"].filter((m) => nm[m]);
    let wf = 0, all = false;
    $("whoall").addEventListener("click", () => { all = !all; $("whoall").setAttribute("aria-pressed", String(all)); drawWho(); });
    $("whof").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
    const shortName = (m) => nm[m].replace(" + L2", "").replace(" + L1", " L1").replace("Grad. boosting", "Boosting").replace("Random forest", "Forest");
    const drawWho = () => {
      const rows = ds.filter(filters[wf][1]);
      const cols = all ? order : CORE;
      $("whotbl").innerHTML = `<thead><tr><th>Dataset</th>${cols.map((m) => `<th><span>${esc(shortName(m))}</span></th>`).join("")}<th>Winner (of all ${order.length})</th></tr></thead><tbody>` +
        rows.map((d) => { const r = rank(d); return `<tr data-d="${d.id}" tabindex="0"><td>${esc(d.name)}</td>${cols.map((m) => r[m] === null ? `<td class="na" title="${esc(nm[m])}: not run">–</td>` : `<td class="r${Math.min(r[m], 9)}${m.startsWith("scf") ? " ours" : ""}" title="${esc(nm[m])}: rank ${r[m]} of ${order.length}">${r[m]}</td>`).join("")}<td class="w">${esc(nm[R.winners[d.id]] || "")}</td></tr>`; }).join("") + "</tbody>";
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
      $("bd").innerHTML = items.map(([m, v], i) => `<text x="${L - 8}" y="${i * rh + 15}" text-anchor="end" style="fill:var(--ink)">${esc(nm[m])}</text><rect x="${L}" y="${i * rh + 4}" width="${Math.max(2, Xs(v) - L)}" height="${rh - 8}" rx="3" fill="var(${m.startsWith("scf") ? "--pink" : m === "hgb" || m === "rf" ? "--ink" : m === "mlp" ? "--violet" : m === "rff_l2" || m === "svm_rbf" ? "--orange" : "--gray"})"/><text x="${Xs(v) + 6}" y="${i * rh + 15}">${v.toFixed(3)}</text>`).join("");
    };
    $("whof").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; wf = +b.dataset.i; pressed($("whof"), b); drawWho(); });
    $("whotbl").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-d]"); if (tr) board(tr.dataset.d); });
    $("whotbl").addEventListener("keydown", (e) => { const tr = e.target.closest("tr[data-d]"); if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); board(tr.dataset.d); } });
    drawWho(); board((bus[0] || ds[0]).id);
    // plain-language guide, counted from the winners
    const kinds = R.kinds || {}, wins = {};
    Object.entries(R.winners || {}).forEach(([d, m]) => { const k = kinds[m] || m; (wins[k] = wins[k] || []).push(ds.find((x) => x.id === d)?.name || d); });
    const blurb = { trees: "Tree ensembles (random forest, gradient boosting, CatBoost): tables of mixed or skewed features, such as most business data.", kernel: "Kernel methods (RBF SVM, random cosine features, Nyström from section 10): smooth numeric data.", "stacked clusters": "Stacked clusters (ours): small or low-dimensional data with a clear shape.", "neural network": "Neural networks (RealMLP, TabM, MLP): image-like and physics data, most large sets, and smooth numeric targets.", linear: "Linear models: small datasets, or targets that really are close to a straight-line function of the inputs.", neighbours: "Nearest neighbours: low-dimensional data with plenty of examples.", "single clustering": "One big clustering: rarely enough on its own." };
    $("guide").innerHTML = `<h3>Rules of thumb</h3><p class="tag">Wins counted from the table; the descriptions are our reading of ${Object.keys(R.winners || {}).length} datasets, not a statistical test.</p><ul>${Object.entries(wins).sort((a, b) => b[1].length - a[1].length).map(([k, v]) => `<li><b>${v.length}</b> ${esc(blurb[k] || k)} <span class="tag">${esc(v.join(", "))}</span></li>`).join("")}</ul>`;

    // ---- business cards
    // blurbs for the large sets; airlines and black_friday are also business sets, so both card grids use them
    const aboutL = { miniboone: "Particle physics: is a detector event an electron neutrino (signal) or a muon neutrino? Reconstructed-event variables from the MiniBooNE experiment.", diabetes130: "Hospital records from 130 US hospitals (1999–2008): will a diabetic patient be readmitted within 30 days? One visit per patient, so no patient is in both train and test.", airlines: "US domestic flights: will this flight arrive late? Airline, airports, day, departure time and scheduled length, all known before take-off.", black_friday: "Retail: how much will a customer spend on a product? Customer age, occupation and city, and the product's category codes.", sgemm: "GPU engineering: how long does a matrix-multiply kernel run under its tuning settings (log run time)? Strong interactions between settings." };
    const about = { bank_marketing: "Will a customer sign up for a term deposit after a phone campaign? (Portuguese bank)", fremtpl: "Will a French motor insurance policy report a claim this year? (Used to set insurance prices.)", cas_reserving: "Insurers pay claims over many years. From the first 3 years of payments, predict the share of premiums paid out in claims after 10 years. (Used to set aside reserves; real US filings.)", polish_bankruptcy: "Will a Polish company go bankrupt within 1 to 5 years? From 64 balance-sheet and profit-and-loss ratios.", taiwan_bankruptcy: "Will a Taiwanese listed company go bankrupt? From 95 financial ratios.", credit_default: "Will a credit-card client default next month? (Taiwan)", audit_risk: "Is a firm flagged high-risk in an external audit? (India) The flag is the auditors' own rule: high-risk unless every finding is in its lowest band. So this tests how well a method recovers a scoring rule, not fraud prediction.", dow_jones: "Will a Dow Jones stock go up next week? A buy signal from this week's prices and volumes. (2011)" };
    $("cards").innerHTML = bus.map((d) => {
      const row = B.mean[d.id], win = R.winners[d.id], scf = row.scf_local_l2, lin = row.linear_l2;
      const pr = d.pos_rate ? ` Only ${(100 * d.pos_rate).toFixed(1)}% are positive: always answering "no" would be ${(100 * (1 - d.pos_rate)).toFixed(1)}% accurate, but its AUC is 0.5.` : "";
      return `<article class="card"><h3>${esc(d.name)}</h3><p>${esc((about[d.id] || aboutL[d.id] || "") + pr)}</p><dl>${d.n ? `<dt>Size</dt><dd>${d.n.toLocaleString()} rows × ${d.d} features</dd>` : ""}<dt>Score</dt><dd>${METRIC[d.metric]}</dd><dt>Best</dt><dd>${esc(nm[win])} ${fmt(row[win])}</dd><dt>Ours</dt><dd>SCF-local ${fmt(scf)}</dd><dt>Linear</dt><dd>${fmt(lin)}</dd></dl><button class="link" data-d="${d.id}">Scoreboard ↑</button></article>`;
    }).join("");
    $("cards").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (!b) return; board(b.dataset.d); $("who").scrollIntoView({ behavior: reduce ? "auto" : "smooth" }); });
    document.querySelectorAll(".card").forEach((el) => { el.classList.add("reveal"); rio.observe(el); });

    // ---- large real-world datasets
    const large = ds.filter((d) => d.large);
    if (large.length) {
      document.querySelectorAll('[data-n="largemin"]').forEach((e) => (e.textContent = (large.some((d) => d.n) ? Math.min(...large.filter((d) => d.n).map((d) => d.n)).toLocaleString() : "–")));
      $("lcards").innerHTML = large.map((d) => {
        const row = B.mean[d.id] || {}, win = (R.winners || {})[d.id];
        const pr = d.pos_rate ? ` ${(100 * d.pos_rate).toFixed(1)}% positive, so scored by AUC.` : "";
        return `<article class="card"><h3>${esc(d.name)}</h3><p>${esc((aboutL[d.id] || "") + pr)}</p><dl>${d.n ? `<dt>Size</dt><dd>${d.n.toLocaleString()} rows × ${d.d} features</dd>` : ""}<dt>Score</dt><dd>${METRIC[d.metric]}</dd><dt>Best</dt><dd>${esc(nm[win] || "–")} ${fmt(row[win])}</dd><dt>Ours</dt><dd>SCF-local ${fmt(row.scf_local_l2)}</dd><dt>Linear</dt><dd>${fmt(row.linear_l2)}</dd></dl><button class="link" data-d="${d.id}">Scoreboard ↑</button></article>`;
      }).join("");
      $("lcards").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (!b) return; board(b.dataset.d); $("who").scrollIntoView({ behavior: reduce ? "auto" : "smooth" }); });
      document.querySelectorAll("#lcards .card").forEach((el) => { el.classList.add("reveal"); rio.observe(el); });
      document.querySelectorAll('[data-n="svmmax"]').forEach((e) => R.svm_max_n && (e.textContent = R.svm_max_n.toLocaleString()));
      const rows = large.map((d) => B.mean[d.id] || {}).filter((m) => m.scf_local_l2 != null);
      const beatLin = rows.filter((m) => m.scf_local_l2 > m.linear_l2 + 0.001).length;
      const tree = rows.filter((m) => Math.max(m.rf ?? -Infinity, m.hgb ?? -Infinity) > m.scf_local_l2 + 0.001).length;
      if (rows.length) $("largetake").textContent = `Across these ${rows.length} sets, SCF-local beats the linear model on ${beatLin} and trails the best tree ensemble on ${tree}. Click a card's "Scoreboard" for every method.`;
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
      const gapOf = (d, v) => { const m = B.mean[d]; if (!m || v == null) return null; const t = Math.max(m.rf ?? -Infinity, m.hgb ?? -Infinity), den = t - m.linear_l2; return Math.abs(den) > 0.005 ? (v - m.linear_l2) / den : null; };
      let xf = 0;
      $("exf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
      $("exnote").innerHTML = items.map(([, n, sh, c]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(sh, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ");
      const s5 = $("ex"), f5 = $("exfig"), tip5 = $("extip"), lo = -0.6, hi = 1.3;
      const drawEX = () => {
        const rows = ds.filter(filters[xf][1]).filter((d) => Ex[d.id] && gapOf(d.id, val(d.id, "scf")) !== null);
        const W = s5.clientWidth, rowH = 28, top = 30, H = top + rows.length * rowH + 12; f5.style.minHeight = H + "px";
        const L = W < 520 ? 110 : 160, X = (v) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - 24);
        let s = "";
        for (const v of [-0.5, 0, 0.5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top - 8}" y2="${H - 8}" stroke="var(--rule)" stroke-width="${v === 0 || v === 1 ? 1.5 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
        s += `<text x="${X(0)}" y="${top - 12}" text-anchor="middle">linear = 0</text><text x="${X(1)}" y="${top - 12}" text-anchor="middle">best trees = 1</text>`;
        rows.forEach((d, r) => {
          const y = top + r * rowH + rowH / 2, g = items.map(([k]) => gapOf(d.id, val(d.id, k)));
          s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" style="fill:var(--ink)">${esc(W < 520 ? d.name.slice(0, 13) : d.name)}</text>`;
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

    // ---- knobs c: class weights
    if (R.balance && $("balfig")) {
      const Bl = R.balance, mkind = (id) => ds.find((x) => x.id === id)?.metric;
      const nKind = (k) => new Set(Bl.rows.filter((r) => mkind(r.dataset) === k).map((r) => r.dataset)).size;
      const mets = [["score", `AUC (${nKind("auc")} sets)`, "auc"], ["score", `accuracy (${nKind("accuracy")} sets)`, "accuracy"], ["balanced_accuracy", "balanced accuracy"], ["minority_recall", "recall on the rare class"], ["minority_f1", "F1 on the rare class"]].filter(([, , k]) => !k || nKind(k) > 0);
      const meths = [["scf_l2", "SCF + L2", "--pink"], ["linear_l2", "Linear", "--gray"], ["hgb", "Boosting", "--ink"]];
      const dsets = [...new Set(Bl.rows.map((r) => r.dataset))];
      document.querySelectorAll('[data-n="baln"]').forEach((e) => (e.textContent = dsets.length));
      const delta = (m, met, kind) => { const v = dsets.filter((d) => !kind || mkind(d) === kind).map((d) => { const a = Bl.rows.find((r) => r.dataset === d && r.method === m && r.weight === "balanced"), b = Bl.rows.find((r) => r.dataset === d && r.method === m && r.weight === "none"); return a && b && a[met] != null && b[met] != null ? a[met] - b[met] : null; }).filter((x) => x !== null); return v.length ? v.reduce((x, y) => x + y, 0) / v.length : null; };
      const s6 = $("bal");
      const drawBal = () => {
        const W = s6.clientWidth, H = s6.clientHeight, L = W < 520 ? 120 : 190, gh = (H - 30) / mets.length, bh = Math.min(14, (gh - 10) / meths.length);
        const vals = mets.flatMap(([met, , k]) => meths.map(([m]) => delta(m, met, k))).filter((v) => v !== null), lim = Math.max(0.02, ...vals.map(Math.abs)) * 1.2;
        const X = (v) => L + ((v + lim) / (2 * lim)) * (W - L - 56);
        let s = `<line x1="${X(0)}" x2="${X(0)}" y1="4" y2="${H - 24}" stroke="var(--ink2)"/>`;
        mets.forEach(([met, name, kind], i) => {
          const y0 = 8 + i * gh; s += `<text x="${L - 10}" y="${y0 + (meths.length * bh) / 2 + 4}" text-anchor="end" style="fill:var(--ink)">${name}</text>`;
          meths.forEach(([m, mn, c], j) => { const v = delta(m, met, kind), y = y0 + j * bh; if (v === null) { s += `<text x="${X(0) + 6}" y="${y + bh - 4}" style="fill:var(--gray)">n/a</text>`; return; } s += `<rect x="${Math.min(X(0), X(v))}" y="${y}" width="${Math.max(1, Math.abs(X(v) - X(0)))}" height="${bh - 2}" rx="2" fill="var(${c})"><title>${mn}: ${(100 * v).toFixed(1)}</title></rect><text x="${v >= 0 ? X(v) + 5 : X(v) - 5}" y="${y + bh - 4}" text-anchor="${v >= 0 ? "start" : "end"}" style="font-size:11px">${(100 * v).toFixed(1)}</text>`; });
        });
        s += `<text x="${X(0)}" y="${H - 6}" text-anchor="middle">change from re-weighting (×100); right = higher after re-weighting</text>`;
        s6.innerHTML = s;
        $("balnote").innerHTML = meths.map(([, n, c]) => `<i class="sw" style="background:var(${c})"></i>${n}`).join("&nbsp;&nbsp; ") + `. Datasets: ${dsets.map((d) => esc(ds.find((x) => x.id === d)?.name || d)).join(", ")}. Re-weighting moves the decision threshold towards the rare class: more rare cases are caught, at the cost of more false alarms. AUC, which ignores the threshold, barely moves; accuracy (on the sets scored by accuracy) falls, because each extra false alarm counts as an error.` + ((delta("scf_l2", "log_loss") ?? 0) > 0 ? ` Probabilities also become less calibrated: SCF's log-loss rises by ${delta("scf_l2", "log_loss").toFixed(2)} on average.` : "");
      };
      new ResizeObserver(drawBal).observe($("balfig"));
    } else if ($("balfig")) $("balfig").closest(".knob").hidden = true;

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

    // ---- findings: every number computed from the results file
    const med = (a) => { a = a.filter((v) => v !== null && isFinite(v)).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : NaN; };
    const hard = ds.filter((d) => d.difficulty === "hard").map((d) => d.id);
    const both = (a, b) => ds.filter((d) => B.mean[d.id][a] != null && B.mean[d.id][b] != null);
    const versus = (a, b) => { const D = both(a, b), df = D.map((d) => B.mean[d.id][a] - B.mean[d.id][b]); return { n: D.length, win: df.filter((v) => v > 0.001).length, tie: df.filter((v) => Math.abs(v) <= 0.001).length, mean: df.reduce((x, y) => x + y, 0) / (df.length || 1) }; };
    const codeLin = versus("scf_l2", "linear_l2"), locLin = versus("scf_local_l2", "linear_l2"), stackKm = versus("scf_l2", "kmeans_l2"), rff = versus("scf_local_l2", "rff_l2");
    const winners = Object.values(R.winners || {}), treeWins = winners.filter((m) => (R.kinds || {})[m] === "trees").length, netWins = winners.filter((m) => (R.kinds || {})[m] === "neural network").length;
    const tieTxt = (v) => (v.tie ? `, tied on ${v.tie}` : "");
    const F = [
      [`${codeLin.win} of ${codeLin.n} datasets`, `where SCF + L2, which sees only the cluster code, beats a tuned linear model on the raw inputs${tieTxt(codeLin)}. SCF-local, which also sees the raw inputs, beats it on ${locLin.win}. The clusterings never see the labels; only the read-out does.`],
      [`${stackKm.win} of ${stackKm.n} vs one big clustering`, `datasets where stacking many clusterings beats a single 512-cell k-means with the same read-out, by ${(100 * stackKm.mean).toFixed(1)} percentage points on average. On real data the stack matters, even though one fine clustering is enough on the easy toy shapes above.`],
    ];
    if (R.ablation && R.ablation["only:kmeans-tri"] !== undefined) {
      const x = R.ablation["only:kmeans-tri"], drops = Object.entries(R.ablation).filter(([c]) => c.startsWith("drop:") && c !== "drop:kmeans-tri").map(([, v]) => Math.abs(v));
      const dt = R.ablation["drop:kmeans-tri"], nAbl = R.ablation_n ? ` (${R.ablation_n} datasets)` : "";
      if ($("ablres")) $("ablres").innerHTML = `<b>The result${nAbl}.</b> Leaving out any one of the eight algorithms changed the mean score by at most ${(100 * Math.max(...drops)).toFixed(1)} points. One ingredient was different: k-means' <i>graded</i> code.` +
        (dt !== undefined ? ` Taking it out ${dt < 0 ? "cost" : "added"} ${(100 * Math.abs(dt)).toFixed(1)} points,` : "") +
        ` and used on its own, at four sizes, it scored ${(100 * Math.abs(x)).toFixed(1)} points ${x >= 0 ? "better" : "worse"} than the whole bank. So what is a graded code?`;
      F.push(["A graded code, not many algorithms", `Triangle k-means codes at four sizes, used alone, scored ${(100 * Math.abs(x)).toFixed(1)} points ${x >= 0 ? "better" : "worse"} on average than all eight algorithms together. Dropping any other single algorithm changed the score by ${(100 * Math.max(...drops)).toFixed(1)} points or less. The graded code matters more than the variety of algorithms.`]);
    }
    if (both("rsc_l2", "scf_l2").length) {
      const rs = versus("rsc_l2", "scf_l2");
      if ($("rtcres")) $("rtcres").textContent = `${rs.win > rs.n / 2 ? "Random won." : "Fitted clusterings held their own."} With the same read-out, random triangle codes beat the fitted clustering bank on ${rs.win} of ${rs.n} datasets${tieTxt(rs)}, by ${(100 * rs.mean).toFixed(1)} percentage points on average.` +
        (both("rsc_l2", "kmtri_l2").length ? (() => { const lt = versus("rsc_l2", "kmtri_l2"); return ` The bank also has one-hot columns, so in a fairer test the same number of triangle columns sat around k-means centres instead: random still won on ${lt.win} of ${lt.n}, by ${(100 * lt.mean).toFixed(1)} points.`; })() : "");
      if (R.mechanism && $("mechres")) {
        const M = R.mechanism.mean_delta, sp = Object.keys(M).filter((c) => c.startsWith("random-k=")).map((c) => M[c]);
        $("mechres").innerHTML = `<b>Checking the two predictions${R.mechanism.n ? ` (${R.mechanism.n} datasets)` : ""}.</b> Against one k-means run, 8 random draws gained ${M["random@8"].toFixed(1)} points and 8 k-means restarts ${M["learned@8"].toFixed(1)}. With the total number of random codewords fixed, splitting them into a few large draws or many small ones changed the score by at most ${(Math.max(...sp) - Math.min(...sp)).toFixed(1)} points.`;
      }
      F.push([`${rs.win} of ${rs.n}: random beats fitted`, `datasets where random triangle codes (RTC), which fit no clustering at all, beat the fitted clustering bank with the same read-out${tieTxt(rs)}, by ${(100 * rs.mean).toFixed(1)} percentage points on average.${both("rsc_l2", "kmtri_l2").length ? (() => { const lt = versus("rsc_l2", "kmtri_l2"); return ` In a fairer test, with the same number of triangle columns placed around k-means centres instead, random still won on ${lt.win} of ${lt.n}, by ${(100 * lt.mean).toFixed(1)} points.`; })() : ""} Fitting the clusterings is not what makes the method work.`]);
    }
    if (R.mechanism) {
      const M = R.mechanism.mean_delta, sp = Object.keys(M).filter((c) => c.startsWith("random-k=")).map((c) => M[c]);
      F.push(["Random draws beat k-means restarts", `Compare 8 codebooks at each size: 8 random picks of training points, or 8 k-means runs from different random starts. Measured against one k-means run, the random picks gained ${M["random@8"].toFixed(1)} points and the restarts ${M["learned@8"].toFixed(1)}. Even a single random pick gained ${M["random@1"].toFixed(1)} points over a single k-means run, so where the codewords sit matters, not only how many draws there are. And with the total number of random codewords fixed, using many draws of 8 or a few draws of 512 changed the score by at most ${(Math.max(...sp) - Math.min(...sp)).toFixed(1)} points, as section 10 predicted.`]);
    }
    if (both("nystrom_l2", "rsc_l2").length) {
      const ny = versus("nystrom_l2", "rsc_l2"), rf = versus("rff_l2", "rsc_l2");
      const nr = document.getElementById("nysres");
      if (nr) nr.textContent = `On the benchmark Nyström scores higher than RTC on ${ny.win} of ${ny.n} datasets${tieTxt(ny)} (gaps under 0.1 points count as ties), by ${(100 * ny.mean).toFixed(1)} percentage points on average. After correcting for the many comparisons the paper makes, that gap could still be chance.`;
      F.push(["Nyström, a corrected Gaussian kernel on random points, does better still", `Nyström also picks random training points, but scores each point with Gaussian bumps around them instead of the triangle code. It beats RTC on ${ny.win} of ${ny.n} datasets${tieTxt(ny)}, though by only ${(100 * ny.mean).toFixed(1)} points on average. Random Fourier features (random waves) beat RTC on ${rf.win}. What matters is random codewords.` + (R.activation && Math.abs(R.activation.gaussian) < 0.3 ? " Nyström's edge seems to come from its correction for overlapping landmarks and its tuned width, not the bump shape: a Gaussian bump on the same codewords scored about the same as the triangle code (section 10)." : " Nyström also differs in its bump shape, its correction and its tuning (section 10).")]);
    }
    F.push([`${netWins + treeWins} of ${winners.length} won by networks or trees`, `Modern neural networks built for tables (RealMLP, TabM) win ${netWins} datasets and tree ensembles (random forest, gradient boosting, CatBoost) ${treeWins}: they are still the best single choice for one table of data. On the ${hard.length} datasets that are not small classroom sets (such as Iris and Wine), SCF-local closes a median ${(100 * med(hard.map((d) => R.gap[d]?.scf_local_l2 ?? null))).toFixed(0)}% of the gap between a linear model and the best of random forest and gradient boosting.`]);
    if (R.multitask && R.multitask.length) {
      const fm = R.multitask.filter((r) => r.dataset === "fashion_mnist"), g = (m) => fm.find((r) => r.method === m);
      if (g("rsc_shared") && g("hgb")) {
        const a = g("rsc_shared"), h = g("hgb");
        F.push(["Many targets: cheaper, not better", `A random code is computed once and can serve every question asked of the same inputs. For Fashion-MNIST (small greyscale images of clothes) we asked ten yes/no questions such as "is it a shoe?". With RTC and ridge regression on the 0/1 answers, the costly step of ridge depends only on the inputs, so all ten took ${a.seconds.toFixed(0)} s, against ${h.seconds.toFixed(0)} s for gradient boosting with one model per question (about ${Math.round(h.seconds / a.seconds)}× slower). But boosting ranked better: it put ${(100 * (1 - h.mean_auc)).toFixed(1)}% of yes/no pairs in the wrong order, against ${(100 * (1 - a.mean_auc)).toFixed(1)}% (1 − AUC, section 9).`]);
      }
    }
    F.push(["Unlabelled inputs gave no clear head start", "With the clusterings fitted on all training inputs, the stacked read-out did not overtake the baselines at small label budgets."]);
    $("find").innerHTML = F.map(([b, t]) => `<li><b>${esc(b)}</b>${esc(t)}</li>`).join("");
  }

  tower().catch((e) => { $("blk").textContent = "3-D scene unavailable: " + e.message; });
  codebook().catch((e) => { $("vqread").textContent = "Scene unavailable: " + e.message; });
  try { softcodes(); } catch (e) { $("scread").textContent = "Scene unavailable: " + e.message; }
  probe().catch((e) => { $("pracc").textContent = "3-D scene unavailable: " + e.message; });
  kernel().catch((e) => { $("kinfo").textContent = "3-D scene unavailable: " + e.message; });
  // the helix and the cards need only parts of results.json: run them even if it is missing or results() throws
  getJSON("site/data/results.json").catch(() => ({})).then((R) => families(R)).catch((e) => { $("hxacc").textContent = "3-D scene unavailable: " + e.message; });
  getJSON("site/data/results.json").then((R) => { results(R); })
    .catch((e) => { $("resh").textContent = "Results not built yet: run make report"; console.warn(e); });
}
