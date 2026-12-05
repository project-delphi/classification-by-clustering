// Microsite for "Partitions all the way down". Data files are produced by `cbc report`.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

{
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const getJSON = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });

  // colour helpers ---------------------------------------------------------
  const TEAL = new THREE.Color("#138fb5"), PINK = new THREE.Color("#ff2e7e"), MID = new THREE.Color("#d9e4e8");
  const ramp = (p, out = new THREE.Color()) => p < 0.5 ? out.copy(TEAL).lerp(MID, p * 2) : out.copy(MID).lerp(PINK, (p - 0.5) * 2);
  const GLASS = ["#7fd1e8", "#ffd36e", "#a6e3a1", "#f5a3c7", "#b7a6f5", "#8fe3d0", "#ffb38a", "#9ec5ff", "#e9e38b", "#f7b2b2", "#c3e88d", "#d0b3ff"];
  const cellColor = (lab) => GLASS[((lab * 2654435761) >>> 0) % GLASS.length];

  function visibleLoop(el, tick) {
    let on = false, raf = 0;
    const loop = () => { tick(); raf = on ? requestAnimationFrame(loop) : 0; };
    const io = new IntersectionObserver(([e]) => { on = e.isIntersecting; if (on && !raf) loop(); });
    io.observe(el);
  }

  function makeRenderer(canvas) {
    const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    return r;
  }

  function fit(renderer, camera, el) {
    const ro = new ResizeObserver(() => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    });
    ro.observe(el);
  }

  // ===================================================================== tower
  async function tower() {
    const T = await getJSON("site/data/tower.json");
    const G = T.grid, S = 10, M = T.tags.length, GAP = 0.5, BASE = 2.4;
    const canvas = $("tw"), stage = $("stage");
    const renderer = makeRenderer(canvas);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200);
    camera.position.set(18, 17, 19.5);
    const controls = new OrbitControls(camera, canvas);
    controls.target.set(0, (BASE + M * GAP) / 2 - 0.4, 0);
    controls.enableDamping = true; controls.enableZoom = false; controls.enablePan = false;
    controls.autoRotate = !reduce; controls.autoRotateSpeed = 0.55;
    fit(renderer, camera, stage);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8fb6c4, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(6, 14, 8); scene.add(sun);

    // terrain: decision probability after the first m blocks
    const geo = new THREE.PlaneGeometry(S, S, G - 1, G - 1); geo.rotateX(-Math.PI / 2);
    const colors = new Float32Array(G * G * 3); geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const terrain = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, metalness: 0.02, side: THREE.DoubleSide }));
    scene.add(terrain);
    const val = (arr, g, c) => arr[(G - 1 - g) * G + c];
    const H = 3.0;
    const toXZ = (x, y) => [((x - T.extent[0]) / (T.extent[1] - T.extent[0]) - 0.5) * S, -((y - T.extent[2]) / (T.extent[3] - T.extent[2]) - 0.5) * S];

    // training points resting on the terrain
    const pg = new THREE.BufferGeometry();
    const pp = new Float32Array(T.points.length * 3), pc = new Float32Array(T.points.length * 3);
    T.points.forEach(([x, y], i) => { const [X, Z] = toXZ(x, y); pp[3 * i] = X; pp[3 * i + 2] = Z; (T.y[i] ? PINK : TEAL).toArray(pc, 3 * i); });
    pg.setAttribute("position", new THREE.BufferAttribute(pp, 3)); pg.setAttribute("color", new THREE.BufferAttribute(pc, 3));
    const pts = new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.13, vertexColors: true }));
    scene.add(pts);

    function setSurface(m) {
      const P = T.cum[m - 1], pos = geo.attributes.position, c = new THREE.Color();
      for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) {
        const i = g * G + k, p = val(P, g, k);
        pos.setY(i, (p - 0.5) * H); ramp(p, c).toArray(colors, 3 * i);
      }
      pos.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals();
      T.points.forEach(([x, y], i) => {
        const col = Math.min(G - 1, Math.max(0, Math.round(((x - T.extent[0]) / (T.extent[1] - T.extent[0])) * (G - 1))));
        const row = Math.min(G - 1, Math.max(0, Math.round(((y - T.extent[2]) / (T.extent[3] - T.extent[2])) * (G - 1))));
        pp[3 * i + 1] = (P[row * G + col] - 0.5) * H + 0.12;
      });
      pg.attributes.position.needsUpdate = true;
    }

    // glass sheets, one per partition block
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
    const pretty = (t) => t.replace(/:s=\d+/, "").replace(/-tri/, " (triangle)").replace(/:mcs=/, " min size ").replace(/:k=/, " k=").replace(/:m=(\d)/, " #$1");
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
      $("blk").textContent = `${m} of ${M} partition blocks stacked`;
      $("sheet").textContent = "Newest sheet: " + pretty(T.tags[m - 1]);
    }
    slider.addEventListener("input", () => { anim = null; setM(+slider.value); });

    let anim = null;
    function replay() {
      if (reduce) { setM(M); return; }
      anim = { t0: performance.now() };
      sheets.forEach((s) => (s.position.y = s.userData.y + 9));
      setM(1);
    }
    $("play").addEventListener("click", replay);

    visibleLoop(stage, () => {
      if (anim) {
        const t = (performance.now() - anim.t0) / 1000, per = 0.32;
        sheets.forEach((s, i) => {
          const u = Math.min(1, Math.max(0, (t - i * per) / 0.6)), e = 1 - (1 - u) ** 3;
          s.position.y = s.userData.y + 9 * (1 - e);
        });
        const m = Math.min(M, 1 + Math.floor(t / per));
        if (m !== +slider.value) setM(m);
        if (t > M * per + 0.8) anim = null;
      }
      controls.update();
      renderer.render(scene, camera);
    });
    setM(1); replay();
  }

  // ===================================================================== helix
  async function helix() {
    const D = await getJSON("site/data/helix.json");
    const canvas = $("hx"), el = canvas.parentElement;
    const renderer = makeRenderer(canvas);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
    camera.position.set(5.2, 2.6, 5.2);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true; controls.enableZoom = false; controls.enablePan = false;
    controls.autoRotate = !reduce; controls.autoRotateSpeed = 1.1;
    fit(renderer, camera, el);
    const n = D.points.length, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    D.points.forEach(([x, y, z], i) => { pos[3 * i] = x; pos[3 * i + 1] = z; pos[3 * i + 2] = y; });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.075, vertexColors: true })));
    const c = new THREE.Color();
    const modes = [["Class", (i) => (D.y[i] ? PINK : TEAL)], ["Logistic regression", (i) => ramp(D.p_linear[i], c)],
      ["Stacked read-out", (i) => ramp(D.p_scf[i], c)],
      ...Object.keys(D.layers).map((t) => [t.replace(/:s=\d+/, "").replace(":k=", " k=").replace(":mcs=", " min ").replace("-tri", " tri"), (i) => c.set(cellColor(D.layers[t][i]))])];
    const box = $("hxmodes");
    box.innerHTML = modes.map(([name], i) => `<button aria-pressed="${i === 2}" data-i="${i}">${esc(name)}</button>`).join("");
    const paint = (k) => {
      for (let i = 0; i < n; i++) modes[k][1](i).toArray(col, 3 * i);
      g.attributes.color.needsUpdate = true;
      box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === k)));
    };
    box.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) paint(+b.dataset.i); });
    paint(2);
    $("hxacc").textContent = `Training accuracy: logistic regression ${pct(D.acc_linear)}, stacked read-out ${pct(D.acc_scf)}.`;
    visibleLoop(el, () => { controls.update(); renderer.render(scene, camera); });
  }

  // ================================================================= charts
  const SHOW = [["scf_local_l2", "SCF-local + L2", "--pink", "dot"], ["scf_l2", "SCF + L2", "--pink", "ring"],
    ["rff_l2", "RFF + L2 (same width)", "--orange", "sq"], ["hgb", "Gradient boosting", "--ink", "tri"], ["knn", "kNN", "--gray", "plus"]];
  const mark = (shape, x, y, color) => ({
    dot: `<circle cx="${x}" cy="${y}" r="6.5" fill="${color}" stroke="var(--panel)" stroke-width="2"/>`,
    ring: `<circle cx="${x}" cy="${y}" r="5" fill="var(--panel)" stroke="${color}" stroke-width="2.2"/>`,
    sq: `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
    tri: `<path d="M${x} ${y - 6.5}L${x + 6.5} ${y + 5}H${x - 6.5}Z" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`,
    plus: `<path d="M${x - 5} ${y}H${x + 5}M${x} ${y - 5}V${y + 5}" stroke="${color}" stroke-width="2.2"/>`,
  })[shape];

  function results(R) {
    const B = R.benchmark, ds = B.datasets;
    // ---- gap chart
    const filters = [["All", () => true], ["Classification", (d) => d.task === "classification"], ["Regression", (d) => d.task === "regression"], ["Hard only", (d) => d.difficulty === "hard"]];
    let fi = 0;
    $("gapf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("") +
      `<span class="tag" style="align-self:center">${SHOW.map(([, n, c, s]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(s, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ")}</span>`;
    const svg = $("gap"), fig = $("gapfig"), tip = $("tip");
    const draw = () => {
      const rows = ds.filter(filters[fi][1]).filter((d) => R.gap[d.id] && R.gap[d.id].scf_local_l2 !== null);
      const W = svg.clientWidth, rowH = 30, top = 34, H = top + rows.length * rowH + 16;
      fig.style.minHeight = H + "px";
      const L = W < 520 ? 104 : 150, Rm = 18, lo = -0.6, hi = 1.3;
      const X = (v) => L + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - L - Rm);
      let s = "";
      for (const v of [-0.5, 0, 0.5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top - 8}" y2="${H - 10}" stroke="var(--rule)" stroke-width="${v === 0 || v === 1 ? 1.5 : 1}" ${v === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
      s += `<text x="${X(0)}" y="${top - 14}" text-anchor="middle">linear = 0</text><text x="${X(1)}" y="${top - 14}" text-anchor="middle">best tree = 1</text>`;
      rows.forEach((d, r) => {
        const y = top + r * rowH + rowH / 2, gp = R.gap[d.id];
        s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" style="fill:var(--ink)">${esc(W < 520 ? d.name.slice(0, 12) : d.name)}</text>`;
        s += `<line x1="${X(gp.scf_l2)}" x2="${X(gp.scf_local_l2)}" y1="${y}" y2="${y}" stroke="var(--pink)" stroke-opacity=".35" stroke-width="4"/>`;
        for (const [m, , c, sh] of [...SHOW].reverse()) if (gp[m] !== null && gp[m] !== undefined) s += `<g data-d="${d.id}" data-m="${m}">${mark(sh, X(gp[m]), y, `var(${c})`)}</g>`;
        s += `<rect x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent" data-d="${d.id}"/>`;
      });
      svg.innerHTML = s;
    };
    svg.addEventListener("mousemove", (e) => {
      const t = e.target.closest("[data-d]");
      if (!t) { tip.style.opacity = 0; return; }
      const d = t.dataset.d, m = B.mean[d], name = ds.find((x) => x.id === d).name;
      const fmt = (v) => (v === null ? "–" : v.toFixed(3));
      tip.textContent = `${name}: linear ${fmt(m.linear_l2)} · SCF-local ${fmt(m.scf_local_l2)} · RFF ${fmt(m.rff_l2)} · GBDT ${fmt(m.hgb)}`;
      const r = fig.getBoundingClientRect();
      tip.style.left = Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4) + "px"; tip.style.top = e.clientY - r.top + 14 + "px"; tip.style.opacity = 1;
    });
    svg.addEventListener("mouseleave", () => (tip.style.opacity = 0));
    $("gapf").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; fi = +b.dataset.i; $("gapf").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw(); });
    const gro = new ResizeObserver(draw); gro.observe(fig);

    // ---- table
    const cols = ["scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "linear_l2", "kmeans_l2", "rff_l2", "knn", "rf", "hgb"].filter((m) => B.methods.some((x) => x.id === m));
    const nm = Object.fromEntries(B.methods.map((m) => [m.id, m.name]));
    $("tbl").innerHTML = `<thead><tr><th>Dataset</th>${cols.map((m) => `<th>${esc(nm[m])}</th>`).join("")}</tr></thead><tbody>` +
      ds.map((d) => {
        const row = B.mean[d.id], best = Math.max(...cols.map((m) => row[m] ?? -Infinity));
        return `<tr><td>${esc(d.name)}${d.task === "regression" ? " (R²)" : ""}</td>${cols.map((m) => `<td class="${row[m] === best ? "best" : ""} ${m.startsWith("scf") ? "ours" : ""}">${row[m] === null ? "–" : row[m].toFixed(3)}</td>`).join("")}</tr>`;
      }).join("") + "</tbody>";

    // ---- label efficiency
    if (R.label_eff) {
      const names = { letter: "Letter", covertype: "Covertype", fashion_mnist: "Fashion-MNIST", california: "California (R²)" };
      const keys = Object.keys(R.label_eff);
      let k = keys.includes("covertype") ? "covertype" : keys[0];
      $("ledata").innerHTML = keys.map((d) => `<button aria-pressed="${d === k}" data-d="${d}">${esc(names[d] || d)}</button>`).join("");
      const LS = [["scf_l2", "SCF + L2", "--pink", ""], ["rff_l2", "RFF + L2", "--orange", ""], ["hgb", "Grad. boosting", "--ink", ""], ["knn", "kNN", "--gray", "5 4"], ["linear_l2", "Linear", "--gray", ""]];
      const s2 = $("le"), f2 = $("lefig");
      const drawLE = () => {
        const W = s2.clientWidth, H = s2.clientHeight, ml = 44, mr = W < 520 ? 70 : 118, mt = 12, mb = 40;
        const D = R.label_eff[k], all = LS.flatMap(([m]) => (D[m] || []).map((p) => p[1]));
        let y0 = Math.min(...all), y1 = Math.max(...all); const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
        const fr = [...new Set(LS.flatMap(([m]) => (D[m] || []).map((p) => p[0])))].sort((a, b) => a - b);
        const X = (f) => ml + (Math.log(f / fr[0]) / Math.log(fr[fr.length - 1] / fr[0])) * (W - ml - mr), Y = (v) => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
        let s = "";
        const ticks = 5; for (let i = 0; i <= ticks; i++) { const v = y0 + ((y1 - y0) * i) / ticks; s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${ml - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
        fr.forEach((f, i) => { if (W < 520 && i % 2) return; s += `<text x="${X(f)}" y="${H - mb + 18}" text-anchor="middle">${f * 100 < 1 ? (f * 100).toFixed(1) : Math.round(f * 100)}%</text>`; });
        s += `<text x="${(ml + W - mr) / 2}" y="${H - 6}" text-anchor="middle">share of training labels used</text>`;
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
      $("ledata").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; k = b.dataset.d; $("ledata").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); drawLE(); });
      const lro = new ResizeObserver(drawLE); lro.observe(f2);
    }

    // ---- findings (numbers derived from the results file)
    const g = Object.values(R.gap), med = (a) => { a = a.filter((v) => v !== null && isFinite(v)).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : NaN; };
    const hard = ds.filter((d) => d.difficulty === "hard").map((d) => d.id);
    const beatLin = ds.filter((d) => B.mean[d.id].scf_local_l2 > B.mean[d.id].linear_l2).length;
    const beatRff = ds.filter((d) => B.mean[d.id].scf_local_l2 > B.mean[d.id].rff_l2).length;
    const F = window.FINDINGS || [];
    $("find").innerHTML = [
      [`${beatLin} of ${ds.length} datasets`, "where SCF-local beats a tuned linear model on raw inputs. Clustering turns a linear learner into a competitive nonlinear one."],
      [`${(100 * med(hard.map((d) => R.gap[d]?.scf_local_l2 ?? null))).toFixed(0)}% of the gap`, "between linear and the best tree ensemble closed by SCF-local (median over hard datasets), with no labels used to build features."],
      [`${beatRff} of ${ds.length} vs RFF`, "datasets where stacked clusters beat random Fourier features of identical width. RFF wins the rest, including most hard datasets."],
      ...F,
    ].map(([b, t]) => `<li><b>${esc(b)}</b>${esc(t)}</li>`).join("");
  }

  // copy + optional PDF link ---------------------------------------------
  $("cp").addEventListener("click", async () => { try { await navigator.clipboard.writeText($("cmd").textContent); $("cp").textContent = "Copied"; } catch { $("cp").textContent = "Select and copy"; } setTimeout(() => ($("cp").textContent = "Copy"), 1600); });

  tower().catch((e) => { $("blk").textContent = "3-D scene unavailable: " + e.message; });
  helix().catch((e) => { $("hxacc").textContent = "3-D scene unavailable: " + e.message; });
  getJSON("site/data/results.json").then(results).catch((e) => { $("resh").textContent = "Results not built yet: run make report"; console.warn(e); });
}
