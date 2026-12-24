// Helpers for the three.js scenes of the tour (tour.js, explainers.js). Page chrome and plain helpers are in core.js.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { reduce } from "./core.js";

// colour helpers ---------------------------------------------------------
export const TEAL = new THREE.Color("#138fb5");
export const PINK = new THREE.Color("#ff2e7e");
const MID = new THREE.Color("#d9e4e8");
export const ramp = (p, out = new THREE.Color()) => p < 0.5 ? out.copy(TEAL).lerp(MID, p * 2) : out.copy(MID).lerp(PINK, (p - 0.5) * 2);
export const GLASS = ["#7fd1e8", "#ffd36e", "#a6e3a1", "#f5a3c7", "#b7a6f5", "#8fe3d0", "#ffb38a", "#9ec5ff", "#e9e38b", "#f7b2b2", "#c3e88d", "#d0b3ff"];
export const cellColor = (lab) => GLASS[((lab * 2654435761) >>> 0) % GLASS.length];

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
