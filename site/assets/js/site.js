// Microsite for "Partitions all the way down". Every number shown comes from site/data/*.json (written by `cbc report`).
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

{
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const getJSON = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });
  const pressed = (box, el) => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === el)));

  // colour helpers ---------------------------------------------------------
  const TEAL = new THREE.Color("#138fb5"), PINK = new THREE.Color("#ff2e7e"), MID = new THREE.Color("#d9e4e8");
  const ramp = (p, out = new THREE.Color()) => p < 0.5 ? out.copy(TEAL).lerp(MID, p * 2) : out.copy(MID).lerp(PINK, (p - 0.5) * 2);
  const GLASS = ["#7fd1e8", "#ffd36e", "#a6e3a1", "#f5a3c7", "#b7a6f5", "#8fe3d0", "#ffb38a", "#9ec5ff", "#e9e38b", "#f7b2b2", "#c3e88d", "#d0b3ff"];
  const cellColor = (lab) => GLASS[((lab * 2654435761) >>> 0) % GLASS.length];
  const FAM = { kmeans: "k-means", "kmeans-tri": "soft k-means", gmm: "Gaussian mixture", bisecting: "bisecting k-means", ward: "Ward (hierarchical)", spectral: "spectral", hdbscan: "HDBSCAN (density)", birch: "BIRCH", "rp-kmeans": "random-projection k-means" };
  const nice = (t) => { // "kmeans:k=32:s=0" -> "k-means, 32 cells"
    const [f, ...r] = t.split(":"), get = (p) => (r.find((x) => x.startsWith(p)) || "").slice(p.length);
    return (FAM[f] || f) + (get("k=") ? `, ${get("k=")} cells` : get("mcs=") ? `, min. cluster size ${get("mcs=")}` : "") + (get("m=") ? ` #${+get("m=") + 1}` : "");
  };
  const onFirstView = (el, fn) => { const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); fn(); } }, { threshold: 0.35 }); io.observe(el); };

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
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    });
    ro.observe(el);
  }
  function orbit(camera, canvas, speed) {
    const c = new OrbitControls(camera, canvas);
    c.enableDamping = true; c.enableZoom = false; c.enablePan = false; c.autoRotate = !reduce; c.autoRotateSpeed = speed;
    return c;
  }
  const lights = (scene) => { scene.add(new THREE.HemisphereLight(0xffffff, 0x8fb6c4, 2.2)); const s = new THREE.DirectionalLight(0xffffff, 1.6); s.position.set(6, 14, 8); scene.add(s); };

  // ============================================================ page chrome
  addEventListener("scroll", () => { const h = document.documentElement; $("progress").style.width = (100 * h.scrollTop / (h.scrollHeight - h.clientHeight)) + "%"; }, { passive: true });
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
    ["t1", "t2", "t3", "t4"].forEach((id) => ($(id).hidden = id !== b.dataset.t));
  });
  document.querySelectorAll("[data-copy]").forEach((btn) => btn.addEventListener("click", async () => {
    const code = [...btn.parentElement.querySelectorAll("code")].find((c) => !c.hidden);
    try { await navigator.clipboard.writeText(code.textContent); btn.textContent = "Copied"; } catch { btn.textContent = "Select and copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  }));
  function countUp(el, to) {
    if (reduce) { el.textContent = to; return; }
    const t0 = performance.now();
    const step = (t) => { const u = Math.min(1, (t - t0) / 900); el.textContent = Math.round(to * (1 - (1 - u) ** 3)); if (u < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }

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

  // ============================================================ linear probe
  async function probe() {
    const P = await getJSON("site/data/probe.json");
    const canvas = $("pr"), el = canvas.parentElement;
    const renderer = makeRenderer(canvas), scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100); camera.position.set(9, 6.5, 9);
    const controls = orbit(camera, canvas, 0.7); fit(renderer, camera, el); lights(scene);
    const S = 7, H = 2.2, G = P.grid;
    const X = (x) => ((x - P.extent[0]) / (P.extent[1] - P.extent[0]) - 0.5) * S;
    const Z = (y) => -((y - P.extent[2]) / (P.extent[3] - P.extent[2]) - 0.5) * S;
    const squash = (s) => Math.tanh(s / 2.5) * H;
    const n = P.points.length, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    P.points.forEach(([x, y], i) => { pos[3 * i] = X(x); pos[3 * i + 2] = Z(y); (P.y[i] ? TEAL : PINK).toArray(col, 3 * i); });
    const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pos, 3)); pg.setAttribute("color", new THREE.BufferAttribute(col, 3));
    scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.11, vertexColors: true })));
    // score surface and the decision plane (score = 0)
    const sg = new THREE.PlaneGeometry(S, S, G - 1, G - 1); sg.rotateX(-Math.PI / 2);
    const surf = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: 0x9fd8ea, transparent: true, opacity: 0.28, side: THREE.DoubleSide, roughness: 0.8, depthWrite: false }));
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(sg), new THREE.LineBasicMaterial({ color: 0x9fd8ea, transparent: true, opacity: 0.15 }));
    scene.add(surf, wire);
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(S * 1.05, S * 1.05), new THREE.MeshBasicMaterial({ color: 0xbfcfd6, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }));
    plane.rotation.x = -Math.PI / 2; scene.add(plane);
    let mode = "raw", lift = 1, cur = 1, target = 1, from = null;
    document.querySelectorAll('[data-n="probecols"]').forEach((e) => (e.textContent = P.n_cols.toLocaleString()));
    const heights = (m) => ({ pts: P[m + "_pts"].map(squash), grid: P[m + "_grid"].map(squash) });
    const H0 = { raw: heights("raw"), code: heights("code") };
    let shown = { pts: H0.raw.pts.slice(), grid: H0.raw.grid.slice() };
    function apply() {
      for (let i = 0; i < n; i++) pos[3 * i + 1] = shown.pts[i] * lift;
      pg.attributes.position.needsUpdate = true;
      const p = sg.attributes.position;
      for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) p.setY(g * G + k, shown.grid[(G - 1 - g) * G + k] * lift);
      p.needsUpdate = true; wire.geometry.dispose(); wire.geometry = new THREE.WireframeGeometry(sg);
    }
    function setMode(m) {
      from = { pts: shown.pts.slice(), grid: shown.grid.slice() }; mode = m; cur = 0; target = 1;
      if (reduce) cur = 1;
      $("pracc").textContent = m === "code"
        ? `Linear model on the cluster code (${P.n_cols.toLocaleString()} columns): test accuracy ${pct(P.acc_code)} on points it never saw. With this many columns, training accuracy alone would prove little.`
        : `Linear model on the raw inputs (2 columns): test accuracy ${pct(P.acc_raw)}, no better than guessing.`;
    }
    $("prmode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; pressed($("prmode"), b); setMode(b.dataset.m); });
    $("prlift").addEventListener("input", (e) => { lift = +e.target.value; apply(); });
    setMode("raw"); cur = 1; apply();
    visibleLoop(el, () => {
      if (from && cur < target) {
        cur = Math.min(1, cur + 0.04); const e = 1 - (1 - cur) ** 3, tgt = H0[mode];
        for (let i = 0; i < n; i++) shown.pts[i] = from.pts[i] + (tgt.pts[i] - from.pts[i]) * e;
        for (let i = 0; i < shown.grid.length; i++) shown.grid[i] = from.grid[i] + (tgt.grid[i] - from.grid[i]) * e;
        apply();
      }
      controls.update(); renderer.render(scene, camera);
    });
  }

  // ===================================================== random-partition kernel
  async function kernel() {
    const K = await getJSON("site/data/kernel.json");
    const canvas = $("kr"), el = canvas.parentElement;
    const renderer = makeRenderer(canvas), scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100); camera.position.set(8.5, 7.5, 8.5);
    const controls = orbit(camera, canvas, 0.45); fit(renderer, camera, el); lights(scene);
    const S = 7, H = 3, G = K.grid, ex = K.extent;
    const gx = (k) => ex[0] + (k / (G - 1)) * (ex[1] - ex[0]), gy = (g) => ex[3] - (g / (G - 1)) * (ex[3] - ex[2]);
    const toX = (x) => ((x - ex[0]) / (ex[1] - ex[0]) - 0.5) * S, toZ = (y) => -((y - ex[2]) / (ex[3] - ex[2]) - 0.5) * S;
    const geo = new THREE.PlaneGeometry(S, S, G - 1, G - 1); geo.rotateX(-Math.PI / 2);
    const colors = new Float32Array(G * G * 3); geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    scene.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide, transparent: true, opacity: 0.92 })));
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(S, S), new THREE.MeshBasicMaterial({ visible: false })); floor.rotation.x = -Math.PI / 2; scene.add(floor);
    const n = K.points.length, pp = new Float32Array(n * 3), pc = new Float32Array(n * 3);
    K.points.forEach(([x, y], i) => { pp[3 * i] = toX(x); pp[3 * i + 1] = 0.02; pp[3 * i + 2] = toZ(y); new THREE.Color("#9aa9b0").toArray(pc, 3 * i); });
    const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pp, 3)); pg.setAttribute("color", new THREE.BufferAttribute(pc, 3));
    scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.09, vertexColors: true })));
    const pin = new THREE.Mesh(new THREE.SphereGeometry(0.14, 20, 14), new THREE.MeshStandardMaterial({ color: 0xff2e7e, emissive: 0x551030 }));
    const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, H, 8), new THREE.MeshBasicMaterial({ color: 0xff2e7e }));
    scene.add(pin, stick);
    const Ms = [1, 2, 4, 8, 16, 32, 64, 128, 256];
    let mode = "random", anchor = [-0.9, 0.9], M = 1, random = [];
    const near = (C, x, y) => { let b = 0, bd = Infinity; for (let j = 0; j < C.length; j++) { const dx = C[j][0] - x, dy = C[j][1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; b = j; } } return b; };
    function draw() { // random Voronoi: k centres at random data points
      random = [];
      for (let m = 0; m < 256; m++) { const C = []; for (let j = 0; j < K.k; j++) C.push(K.data[(Math.random() * K.data.length) | 0]); random.push(C); }
      random.forEach((C) => { C.labels = new Int16Array(G * G); for (let g = 0; g < G; g++) for (let k = 0; k < G; k++) C.labels[g * G + k] = near(C, gx(k), gy(g)); });
    }
    function update() {
      const kv = new Float32Array(G * G);
      if (mode === "random") {
        const m = Math.min(M, random.length);
        for (let t = 0; t < m; t++) { const C = random[t], a = near(C, anchor[0], anchor[1]); for (let i = 0; i < G * G; i++) if (C.labels[i] === a) kv[i] += 1 / m; }
      } else {
        const m = Math.min(M, K.km_labels.length);
        for (let t = 0; t < m; t++) { const L = K.km_labels[t], a = near(K.km_centres[t], anchor[0], anchor[1]); for (let i = 0; i < G * G; i++) if (L[i] === a) kv[i] += 1 / m; }
      }
      const pos = geo.attributes.position, c = new THREE.Color();
      for (let i = 0; i < G * G; i++) { pos.setY(i, kv[i] * H); ramp(0.5 + kv[i] / 2, c).toArray(colors, 3 * i); }
      pos.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals();
      pin.position.set(toX(anchor[0]), H + 0.15, toZ(anchor[1])); stick.position.set(toX(anchor[0]), H / 2, toZ(anchor[1]));
      const capped = mode === "kmeans" && M > K.km_labels.length;
      $("kMv").textContent = capped ? K.km_labels.length : M;
      $("kinfo").textContent = mode === "random"
        ? `${M} random partition${M > 1 ? "s" : ""}, each with ${K.k} cells around randomly chosen data points. Click the surface to move the reference point.`
        : `${Math.min(M, K.km_labels.length)} k-means run${M > 1 ? "s" : ""} with different random starts, ${K.k} cells each.${capped ? " (64 runs is the most we precomputed.)" : ""}`;
    }
    $("kM").addEventListener("input", (e) => { M = Ms[+e.target.value]; update(); });
    $("kmode").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return; pressed($("kmode"), b); mode = b.dataset.m; $("kroll").disabled = mode !== "random";
      const top = mode === "random" ? Ms.length - 1 : Ms.indexOf(K.km_labels.length); $("kM").max = top;
      if (+$("kM").value > top) { $("kM").value = top; M = Ms[top]; }
      update();
    });
    $("kroll").addEventListener("click", () => { draw(); update(); });
    const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(); let down = null;
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
      const r = canvas.getBoundingClientRect(); mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(mouse, camera); const hit = ray.intersectObject(floor)[0]; if (!hit) return;
      anchor = [ex[0] + (hit.point.x / S + 0.5) * (ex[1] - ex[0]), ex[2] + (-hit.point.z / S + 0.5) * (ex[3] - ex[2])]; update();
    });
    draw(); update();
    visibleLoop(el, () => { controls.update(); renderer.render(scene, camera); });
  }

  // ===================================================================== helix
  async function helix() {
    const D = await getJSON("site/data/helix.json");
    const canvas = $("hx"), el = canvas.parentElement;
    const renderer = makeRenderer(canvas), scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100); camera.position.set(5.2, 2.6, 5.2);
    const controls = orbit(camera, canvas, 1.1); fit(renderer, camera, el);
    const n = D.points.length, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    D.points.forEach(([x, y, z], i) => { pos[3 * i] = x; pos[3 * i + 1] = z; pos[3 * i + 2] = y; });
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.075, vertexColors: true })));
    const c = new THREE.Color();
    const R = await getJSON("site/data/results.json").catch(() => null);
    const acc = D.layer_acc || {}, tags = Object.keys(D.layers);
    const PROB = `<span><i class="sw" style="background:var(--teal)"></i>teal class</span><span><i class="sw" style="background:#d9e4e8"></i>unsure</span><span><i class="sw" style="background:var(--pink)"></i>pink class</span><span>colour = predicted probability</span>`;
    const good = tags.filter((t) => acc[t] >= D.acc_scf - 0.01).length;
    let stackNote = "";
    if (R && R.benchmark) {
      const mm = Object.values(R.benchmark.mean).filter((r) => r.scf_l2 != null && r.kmeans_l2 != null);
      stackNote = ` On real data it is different: the stack beats a single 512-cell k-means on ${mm.filter((r) => r.scf_l2 > r.kmeans_l2 + 0.001).length} of ${mm.length} benchmark datasets.`;
    }
    const modes = [
      ["True class", (i) => (D.y[i] ? PINK : TEAL), "Colours: the two true classes.", `<span><i class="sw" style="background:var(--teal)"></i>teal class</span><span><i class="sw" style="background:var(--pink)"></i>pink class</span>`],
      ["Logistic regression", (i) => ramp(D.p_linear[i], c), `Logistic regression on (x, y, z): test accuracy ${pct(D.acc_linear)}. A flat cut can't follow a coil.`, PROB],
      ...tags.map((t) => ["One clustering: " + nice(t), (i) => c.set(cellColor(D.layers[t][i])),
        `Colours are cells, not classes. A read-out on this clustering alone: test accuracy ${acc[t] !== undefined ? pct(acc[t]) : "–"}.`, `<span>colours = cells (they do not mean classes)</span>`]),
      ["Stacked read-out", (i) => ramp(D.p_scf[i], c), `Stacked read-out on all ${tags.length} clusterings: test accuracy ${pct(D.acc_scf)}. Here ${good} of ${tags.length} single clusterings are already fine enough that none of their cells mixes the coils, so on this easy shape one good clustering is enough.${stackNote}`, PROB],
    ];
    const box = $("hxmodes");
    box.innerHTML = modes.map(([name], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${esc(name)}</button>`).join("");
    const paint = (k) => {
      for (let i = 0; i < n; i++) modes[k][1](i).toArray(col, 3 * i);
      g.attributes.color.needsUpdate = true; box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === k)));
      $("hxacc").textContent = modes[k][2]; $("hxleg").innerHTML = modes[k][3] + "<span>drag to orbit</span>";
    };
    box.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) paint(+b.dataset.i); });
    paint(0);
    visibleLoop(el, () => { controls.update(); renderer.render(scene, camera); });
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
    const nums = { datasets: ds.length, business: bus.length, svm: (R.svm_max_n || 10000).toLocaleString() };
    const have = { business: bus.length > 0, combine: !!R.combine };
    document.querySelectorAll("[data-needs]").forEach((e) => { if (!have[e.dataset.needs]) e.hidden = true; });
    document.querySelectorAll("[data-n]").forEach((e) => { const v = nums[e.dataset.n]; if (v !== undefined) e.textContent = e.textContent.match(/^[A-Z]/) && e.dataset.n === "business" ? ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"][v] || v : v; });
    countUp(document.querySelector('[data-count="datasets"]'), ds.length);
    countUp(document.querySelector('[data-count="methods"]'), B.methods.length);

    // ---- gap chart
    const filters = [["All", () => true], ["Science: classification", (d) => d.domain !== "business" && d.task === "classification"], ["Science: regression", (d) => d.domain !== "business" && d.task === "regression"], ["Business", (d) => d.domain === "business"]].slice(0, bus.length ? 4 : 3);
    let fi = 0;
    $("gapf").innerHTML = filters.map(([n], i) => `<button aria-pressed="${i === 0}" data-i="${i}">${n}</button>`).join("");
    $("gaplegend").innerHTML = SHOW.map(([, n, c, s]) => `<svg width="16" height="16" style="vertical-align:-3px" viewBox="-8 -8 16 16">${mark(s, 0, 0, css(c))}</svg> ${n}`).join("&nbsp;&nbsp; ") +
      `&nbsp;&nbsp; <svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="${css("--pink")}" stroke-opacity=".35" stroke-width="4"/></svg> from SCF + L2 to SCF-local &nbsp;&nbsp; ‹ › value beyond the edge of the scale. ` +
      `${SHOW.length} of ${B.methods.length} methods shown; all of them are in the table in section 7. Hover or tap a row for the scores.`;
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
    const order = ["scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "scf_svm", "linear_l2", "linear_l1", "kmeans_l2", "rff_l2", "svm_rbf", "knn", "mlp", "rf", "hgb"].filter((m) => nm[m]);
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
    const blurb = { trees: "Tree ensembles (random forest, gradient boosting): every large dataset here, and tables of mixed or skewed features such as business data.", kernel: "Kernel methods (RBF SVM, random cosine features): smooth numeric data.", "stacked clusters": "Stacked clusters (ours): small or low-dimensional data with a clear shape.", "neural network": "Neural networks (MLP): smooth numeric targets.", linear: "Linear models: small datasets, or targets that really are close to a straight-line function of the inputs.", neighbours: "Nearest neighbours: low-dimensional data with plenty of examples.", "single clustering": "One big clustering: rarely enough on its own." };
    $("guide").innerHTML = `<h3>Rules of thumb</h3><p class="tag">Wins counted from the table; the descriptions are our reading of ${Object.keys(R.winners || {}).length} datasets, not a statistical test.</p><ul>${Object.entries(wins).sort((a, b) => b[1].length - a[1].length).map(([k, v]) => `<li><b>${v.length}</b> ${esc(blurb[k] || k)} <span class="tag">${esc(v.join(", "))}</span></li>`).join("")}</ul>`;

    // ---- business cards
    const about = { bank_marketing: "Will a customer sign up for a term deposit after a phone campaign? (Portuguese bank)", fremtpl: "Will a French motor insurance policy report a claim this year? (Used to set insurance prices.)", cas_reserving: "Insurers pay claims over many years. From the first 3 years of payments, predict the share of premiums paid out in claims after 10 years. (Used to set aside reserves; real US filings.)", polish_bankruptcy: "Will a Polish company go bankrupt within 1 to 5 years? From 64 balance-sheet and profit-and-loss ratios.", taiwan_bankruptcy: "Will a Taiwanese listed company go bankrupt? From 95 financial ratios.", credit_default: "Will a credit-card client default next month? (Taiwan)", audit_risk: "Is a firm flagged high-risk in an external audit? (India) The flag is the auditors' own rule: high-risk unless every finding is in its lowest band. So this tests how well a method recovers a scoring rule, not fraud prediction.", dow_jones: "Will a Dow Jones stock go up next week? A buy signal from this week's prices and volumes. (2011)" };
    $("cards").innerHTML = bus.map((d) => {
      const row = B.mean[d.id], win = R.winners[d.id], scf = row.scf_local_l2, lin = row.linear_l2;
      const pr = d.pos_rate ? ` Only ${(100 * d.pos_rate).toFixed(1)}% are positive: always answering "no" would be ${(100 * (1 - d.pos_rate)).toFixed(1)}% accurate, but its AUC is 0.5.` : "";
      return `<article class="card"><h3>${esc(d.name)}</h3><p>${esc((about[d.id] || "") + pr)}</p><dl>${d.n ? `<dt>Size</dt><dd>${d.n.toLocaleString()} rows × ${d.d} features</dd>` : ""}<dt>Score</dt><dd>${METRIC[d.metric]}</dd><dt>Best</dt><dd>${esc(nm[win])} ${fmt(row[win])}</dd><dt>Ours</dt><dd>SCF-local ${fmt(scf)}</dd><dt>Linear</dt><dd>${fmt(lin)}</dd></dl><button class="link" data-d="${d.id}">Scoreboard ↑</button></article>`;
    }).join("");
    $("cards").addEventListener("click", (e) => { const b = e.target.closest("button[data-d]"); if (!b) return; board(b.dataset.d); $("who").scrollIntoView({ behavior: reduce ? "auto" : "smooth" }); });
    document.querySelectorAll(".card").forEach((el) => { el.classList.add("reveal"); rio.observe(el); });

    // ---- combining clusterings: mean change vs stacked hard partitions
    if (R.combine) {
      const names = { stack: "Stack (all, incl. soft)", consensus: "Consensus (1 clustering)", "consensus-ladder": "Consensus at 3 sizes", crossed: "Crossed pairs only", "stack+crossed": "Stack + crossed", "stack+consensus": "Stack + consensus" };
      const cols = R.combine.cols.filter((c) => c !== "stack-hard"), rows = Object.values(R.combine.rows);
      const means = cols.map((c) => { const v = rows.map((r) => r[c]).filter((x) => x != null); return [c, v.reduce((a, b) => a + b, 0) / (v.length || 1), v.filter((x) => x > 0.001).length]; }); // skip datasets where a variant could not be built
      const drawCB = () => {
        const s3 = $("cb"), W = s3.clientWidth, H = s3.clientHeight, L = W < 520 ? 130 : 180, rh = (H - 40) / means.length;
        const lim = Math.max(...means.map((m) => Math.abs(m[1]))) * 1.15, X = (v) => L + ((v + lim) / (2 * lim)) * (W - L - 60);
        s3.innerHTML = `<line x1="${X(0)}" x2="${X(0)}" y1="4" y2="${H - 28}" stroke="var(--ink2)"/>` + means.map(([c, v, w], i) => `<text x="${L - 8}" y="${10 + i * rh + rh / 2}" text-anchor="end" style="fill:var(--ink)">${esc(names[c] || c)}</text><rect x="${Math.min(X(0), X(v))}" y="${4 + i * rh + rh * 0.2}" width="${Math.abs(X(v) - X(0))}" height="${rh * 0.6}" rx="3" fill="var(${v > 0 ? "--pink" : "--gray"})"/><text x="${v > 0 ? X(v) + 6 : X(v) - 6}" y="${10 + i * rh + rh / 2}" text-anchor="${v > 0 ? "start" : "end"}">${(100 * v).toFixed(1)} (better on ${w} of ${rows.length})</text>`).join("") + `<text x="${X(0)}" y="${H - 8}" text-anchor="middle">mean change in score × 100 (0 = stacked hard clusterings)</text>`;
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
    }

    // ---- findings: every number computed from the results file
    const med = (a) => { a = a.filter((v) => v !== null && isFinite(v)).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : NaN; };
    const hard = ds.filter((d) => d.difficulty === "hard").map((d) => d.id);
    const both = (a, b) => ds.filter((d) => B.mean[d.id][a] != null && B.mean[d.id][b] != null);
    const versus = (a, b) => { const D = both(a, b), df = D.map((d) => B.mean[d.id][a] - B.mean[d.id][b]); return { n: D.length, win: df.filter((v) => v > 0.001).length, tie: df.filter((v) => Math.abs(v) <= 0.001).length, mean: df.reduce((x, y) => x + y, 0) / (df.length || 1) }; };
    const codeLin = versus("scf_l2", "linear_l2"), locLin = versus("scf_local_l2", "linear_l2"), stackKm = versus("scf_l2", "kmeans_l2"), rff = versus("scf_local_l2", "rff_l2");
    const winners = Object.values(R.winners || {}), treeWins = winners.filter((m) => m === "hgb" || m === "rf").length;
    const tieTxt = (v) => (v.tie ? `, tied on ${v.tie}` : "");
    const F = [
      [`${codeLin.win} of ${codeLin.n} datasets`, `where SCF + L2, which sees only the cluster code, beats a tuned linear model on the raw inputs${tieTxt(codeLin)}. SCF-local, which also sees the raw inputs, beats it on ${locLin.win}. The clusterings never see the labels; only the read-out does.`],
      [`${stackKm.win} of ${stackKm.n} vs one big clustering`, `datasets where stacking many clusterings beats a single 512-cell k-means with the same read-out, by ${(100 * stackKm.mean).toFixed(1)} points on average. On real data the stack matters, even though one fine clustering is enough on the easy toy shapes above.`],
      [`${(100 * med(hard.map((d) => R.gap[d]?.scf_local_l2 ?? null))).toFixed(0)}% of the gap`, `between a linear model and the best tree ensemble is closed by SCF-local (median over the ${hard.length} larger, harder datasets).`],
      [`${rff.win} of ${rff.n} vs random cosine features`, `datasets where SCF-local beats random Fourier features with the same number of columns${tieTxt(rff)}. RFF wins the other ${rff.n - rff.win - rff.tie}.`],
      [`${treeWins} of ${winners.length} won by trees`, "Random forests and gradient boosting are still the best single choice for tables of data."],
    ];
    if (R.ablation && R.ablation["only:kmeans-tri"] !== undefined) {
      const x = R.ablation["only:kmeans-tri"], drops = Object.entries(R.ablation).filter(([c]) => c.startsWith("drop:") && c !== "drop:kmeans-tri").map(([, v]) => Math.abs(v));
      F.push(["Soft codes and many sizes, not many algorithms", `Soft k-means codes at four sizes, used alone, scored ${(100 * Math.abs(x)).toFixed(1)} points ${x >= 0 ? "better" : "worse"} on average than all eight algorithms together. Dropping any other single algorithm changed the score by ${(100 * Math.max(...drops)).toFixed(1)} points or less. Soft membership and many cell sizes matter more than the variety of algorithms.`]);
    }
    if (R.random) {
      const rv = Object.values(R.random.rows).map((r) => r["random-voronoi"]).filter((v) => v !== null && v !== undefined);
      const rows = Object.values(R.random.rows).filter((r) => r["random-tri"] != null && r.scf != null), dt = rows.map((r) => r["random-tri"] - r.scf);
      const beat = dt.filter((v) => v > 0.001).length, mt = dt.reduce((a, b) => a + b, 0) / (dt.length || 1);
      F.push(["Random cells are a strong baseline", `Partitions around randomly chosen centres beat learned k-means partitions of the same size on ${rv.filter((v) => v > 0.001).length} of ${rv.length} datasets${rv.some((v) => Math.abs(v) <= 0.001) ? ` and tied on ${rv.filter((v) => Math.abs(v) <= 0.001).length}` : ""}.${rows.length ? ` Soft codes around random centres even beat the whole fitted bank on ${beat} of ${rows.length}, by ${(100 * mt).toFixed(1)} points on average.` : ""} Many smooth, disagreeing partitions matter more than fitting each one carefully.`]);
    }
    F.push(["Unlabelled inputs gave no clear head start", "With the clusterings fitted on all training inputs, the stacked read-out did not overtake the baselines at small label budgets."]);
    $("find").innerHTML = F.map(([b, t]) => `<li><b>${esc(b)}</b>${esc(t)}</li>`).join("");
  }

  tower().catch((e) => { $("blk").textContent = "3-D scene unavailable: " + e.message; });
  probe().catch((e) => { $("pracc").textContent = "3-D scene unavailable: " + e.message; });
  kernel().catch((e) => { $("kinfo").textContent = "3-D scene unavailable: " + e.message; });
  helix().catch((e) => { $("hxacc").textContent = "3-D scene unavailable: " + e.message; });
  getJSON("site/data/results.json").then(results).catch((e) => { $("resh").textContent = "Results not built yet: run make report"; console.warn(e); });
}
