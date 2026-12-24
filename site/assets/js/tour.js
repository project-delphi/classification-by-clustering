// The interactive tour: the glass-sheet tower of stop 3, the scenes in explainers.js, and the result sentences of stop 7.
import * as THREE from "three";
import { $, chrome, esc, getJSON, near, nice, onFirstView, pct, reduce } from "./core.js";
import { cellColor, fit, lights, makeRenderer, orbit, PINK, ramp, TEAL, visibleLoop } from "./common.js";
import { codebook, families, kernel, probe, softcodes } from "./explainers.js";
import { facts, fillBank } from "./facts.js";

// ===================================================================== tower
async function tower() {
  const T = await getJSON("tower.json");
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

chrome();
near($("stage"), () => tower().catch((e) => { $("blk").textContent = "3-D scene unavailable: " + e.message; }));
codebook().catch((e) => { $("vqread").textContent = "Scene unavailable: " + e.message; });
try { softcodes(); } catch (e) { $("scread").textContent = "Scene unavailable: " + e.message; }
near($("pr").parentElement, () => probe().catch((e) => { $("pracc").textContent = "3-D scene unavailable: " + e.message; }));
near($("kr").parentElement, () => kernel().catch((e) => { $("kinfo").textContent = "3-D scene unavailable: " + e.message; }));
// the helix and its cards need only parts of results.json: run them even if it is missing
const results = getJSON("results.json"), hxNear = new Promise((go) => near($("hx").parentElement, go));
results.catch(() => ({})).then((R) => families(R, hxNear)).catch((e) => { $("hxacc").textContent = "3-D scene unavailable: " + e.message; });
results.then((R) => {
  fillBank(R);
  const T = facts(R);
  for (const [id, text] of [["ablres", T.ablation], ["rtcres", T.random], ["mechres", T.mechanism], ["nysres", T.nystrom], ["scres", T.bump]]) if (text) $(id).innerHTML = text; else $(id).hidden = true;
}).catch((e) => {
  for (const id of ["rtcres", "mechres"]) $(id).textContent = "The results could not be loaded. The full paper has them.";
  $("ablres").hidden = $("nysres").parentElement.hidden = true; console.warn("no results file: run `make report`", e);
});
