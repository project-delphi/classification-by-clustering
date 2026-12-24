// Page chrome and small helpers for every hand-written page (home, tour, evidence). No dependency, no three.js.
export const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (id) => document.getElementById(id);
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
export const pct = (v) => (100 * v).toFixed(1) + "%";
export const signed = (v, d = 1) => (Math.abs(v) < 0.5 * 10 ** -d ? "" : v > 0 ? "+" : "−") + Math.abs(v).toFixed(d);
export const pressed = (box, el) => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === el)));
// site/data is found from this file's own address, so a page can sit in any folder
const loaded = {};
export const getJSON = (name) => (loaded[name] ||= fetch(new URL("../../data/" + name, import.meta.url)).then((r) => { if (!r.ok) throw new Error(name + " " + r.status); return r.json(); }));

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
// A link into a page lands before the charts above its target have filled in, and they then push the target away. Hold
// it in place until the reader moves. Going back or reloading keeps the position that the browser restores.
export function land() {
  let target = null, at = null; try { target = $(decodeURIComponent(location.hash.slice(1))); } catch { /* "#50%" names nothing here */ }
  if (!target || performance.getEntriesByType("navigation")[0]?.type !== "navigate") return;
  const height = () => document.body.offsetHeight, ro = new ResizeObserver(() => { target.scrollIntoView(); at = [scrollY, height()]; });
  // A drag of the scrollbar sends no pointer event, so watch the position too. If it changes while the page keeps its
  // height, that was the reader; while the page grows, the browser may be correcting for the growth.
  const moved = () => { if (at && height() === at[1] && Math.abs(scrollY - at[0]) > 2) stop(); };
  const stop = () => { ro.disconnect(); removeEventListener("scroll", moved); };
  ro.observe(document.body); addEventListener("scroll", moved, { passive: true }); setTimeout(stop, 5000);
  for (const e of ["wheel", "touchstart", "pointerdown", "keydown", "click"]) addEventListener(e, stop, { once: true, passive: true });
}
// start a heavy scene a little before it scrolls in, never on page load
export const near = (el, fn) => onFirstView(el, fn, { threshold: 0, rootMargin: "700px 0px" });

// ------------------------------------------------------------------ syntax highlighting (tiny, Python only)
export function highlight(el) {
  const src = el.textContent, re = /(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|\b(from|import|for|in|lambda|def|return|as|if|else|True|False|None)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g;
  let out = "", last = 0, m;
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index));
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "n";
    out += `<span class="tk-${cls}">${esc(m[0])}</span>`; last = re.lastIndex;
  }
  el.innerHTML = out + esc(src.slice(last));
}

// ------------------------------------------------------------------ the menu, the section bar, tooltips, copy buttons
export function chrome() {
  const here = location.pathname.replace(/index\.html$/, "");
  document.querySelectorAll("#menu > a, .droplist a").forEach((a) => {
    if (new URL(a.href).origin === location.origin && new URL(a.href).pathname.replace(/index\.html$/, "") === here) a.setAttribute("aria-current", "page");
  });
  const drops = document.querySelectorAll("details.drop");
  document.addEventListener("pointerdown", (e) => drops.forEach((d) => { if (!d.contains(e.target)) d.open = false; }), { capture: true });
  drops.forEach((d) => {
    d.addEventListener("keydown", (e) => { if (e.key === "Escape" && d.open) { d.open = false; d.querySelector("summary").focus(); } });
    d.addEventListener("focusout", (e) => { if (e.relatedTarget && !d.contains(e.relatedTarget)) d.open = false; });
    d.addEventListener("click", (e) => { if (e.target.closest("a")) d.open = false; });
  });
  if ($("secnav")) sectionBar($("secnav"));
  land();
  const tip = $("termtip");
  document.querySelectorAll(".term").forEach((t) => {
    t.tabIndex = 0; t.setAttribute("aria-describedby", "termtip");
    const show = () => { tip.textContent = t.dataset.def; const r = t.getBoundingClientRect(); tip.style.left = Math.max(8, Math.min(innerWidth - 328, r.left)) + "px"; tip.style.top = r.bottom + scrollY + 8 + "px"; tip.classList.add("on"); };
    const hide = () => tip.classList.remove("on");
    t.addEventListener("mouseenter", show); t.addEventListener("focus", show); t.addEventListener("click", show);
    t.addEventListener("mouseleave", hide); t.addEventListener("blur", hide);
    t.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
  });
  document.querySelectorAll("[data-copy]").forEach((btn) => btn.addEventListener("click", async () => {
    const code = btn.closest("pre").querySelector("code");
    try { await navigator.clipboard.writeText(code.textContent); btn.textContent = "Copied"; } catch { btn.textContent = "Select and copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  }));
  document.querySelectorAll("code.py").forEach(highlight);
}

function sectionBar(bar) { // marks the section being read
  const links = [...bar.querySelectorAll("a")], targets = links.map((a) => document.querySelector(a.getAttribute("href")));
  let ticking = false;
  const spy = () => {
    ticking = false;
    const line = bar.getBoundingClientRect().bottom + 60; // past where a jump to a section or a heading in it lands
    let cur = -1;
    targets.forEach((t, i) => { if (t && !t.hidden && t.getBoundingClientRect().top <= line) cur = i; });
    links.forEach((a, i) => { if (i === cur) a.setAttribute("aria-current", "location"); else a.removeAttribute("aria-current"); });
  };
  const schedule = () => { if (!ticking) { ticking = true; requestAnimationFrame(spy); } };
  addEventListener("scroll", schedule, { passive: true });
  new ResizeObserver(schedule).observe(document.body); // charts that fill in late move the sections too
  spy();
}
