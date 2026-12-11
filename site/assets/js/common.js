// Shared helpers for the microsite modules (site.js, explainers.js).
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

export const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (id) => document.getElementById(id);
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
export const pct = (v) => (100 * v).toFixed(1) + "%";
export const getJSON = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });
export const pressed = (box, el) => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === el)));

// colour helpers ---------------------------------------------------------
export const TEAL = new THREE.Color("#138fb5"), PINK = new THREE.Color("#ff2e7e"), MID = new THREE.Color("#d9e4e8");
export const ramp = (p, out = new THREE.Color()) => p < 0.5 ? out.copy(TEAL).lerp(MID, p * 2) : out.copy(MID).lerp(PINK, (p - 0.5) * 2);
export const GLASS = ["#7fd1e8", "#ffd36e", "#a6e3a1", "#f5a3c7", "#b7a6f5", "#8fe3d0", "#ffb38a", "#9ec5ff", "#e9e38b", "#f7b2b2", "#c3e88d", "#d0b3ff"];
export const cellColor = (lab) => GLASS[((lab * 2654435761) >>> 0) % GLASS.length];
export const FAM = { kmeans: "k-means", "kmeans-tri": "triangle k-means", gmm: "Gaussian mixture", bisecting: "bisecting k-means", ward: "Ward (hierarchical)", spectral: "spectral", hdbscan: "HDBSCAN (density)", birch: "BIRCH", "rp-kmeans": "random-projection k-means", marginal: "per-feature bins", subspace: "feature-triple k-means" };
export const nice = (t) => { // "kmeans:k=32:s=0" -> "k-means, 32 cells"
  const [f, ...r] = t.split(":"), get = (p) => (r.find((x) => x.startsWith(p)) || "").slice(p.length);
  return (FAM[f] || f) + (get("k=") ? `, ${get("k=")} cells` : get("mcs=") ? `, min. cluster size ${get("mcs=")}` : "") + (get("m=") ? ` #${+get("m=") + 1}` : "");
};
export const onFirstView = (el, fn, { threshold = 0.35, rootMargin = "0px" } = {}) => {
  if (!("IntersectionObserver" in window)) { fn(); return; }
  const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); fn(); } }, { threshold, rootMargin });
  io.observe(el);
};

export function visibleLoop(el, tick) {
  let on = false, raf = 0;
  const loop = () => { tick(); raf = on ? requestAnimationFrame(loop) : 0; };
  const io = new IntersectionObserver(([e]) => { on = e.isIntersecting; if (on && !raf) loop(); });
  io.observe(el);
}
export function makeRenderer(canvas) {
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  r.setPixelRatio(Math.min(devicePixelRatio, 2));
  return r;
}
export function fit(renderer, camera, el) {
  const ro = new ResizeObserver(() => {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  });
  ro.observe(el);
}
export function orbit(camera, canvas, speed) {
  const c = new OrbitControls(camera, canvas);
  c.enableDamping = true; c.enableZoom = false; c.enablePan = false; c.autoRotate = !reduce; c.autoRotateSpeed = speed;
  // Keyboard orbit, so the WebGL scenes are not pointer-only. Shift is left to the scenes that use it
  // (choosing a point in the probe, moving the kernel's reference point).
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "application");
  canvas.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown");
  canvas.addEventListener("keydown", (e) => {
    if (e.shiftKey || e.metaKey || e.ctrlKey || e.altKey) return;
    const step = 0.12;
    const d = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!d) return;
    e.preventDefault();
    const off = camera.position.clone().sub(c.target);
    const sph = new THREE.Spherical().setFromVector3(off);
    sph.theta += d[0];
    sph.phi = Math.max(0.12, Math.min(Math.PI - 0.12, sph.phi + d[1]));
    camera.position.copy(c.target).add(off.setFromSpherical(sph));
    camera.lookAt(c.target);
    c.update();
  });
  return c;
}
export const lights = (scene) => { scene.add(new THREE.HemisphereLight(0xffffff, 0x8fb6c4, 2.2)); const s = new THREE.DirectionalLight(0xffffff, 1.6); s.position.set(6, 14, 8); scene.add(s); };

export function countUp(el, to) {
  if (reduce) { el.textContent = to; return; }
  const t0 = performance.now();
  const step = (t) => { const u = Math.min(1, (t - t0) / 900); el.textContent = Math.round(to * (1 - (1 - u) ** 3)); if (u < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

