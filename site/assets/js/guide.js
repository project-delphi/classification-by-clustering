// The student guide's web page: folds the optional sections, puts each answer under its question, keeps the reader's
// guess until the results, shows which sitting they are in, and starts the figures. The page reads the same without it,
// only longer, and the PDF has none of it.
import { land } from "./core.js";
import { figures } from "./figures.js";

const h = (tag, attrs = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v); e.append(...kids); return e; };
const keep = { get: (k) => { try { return localStorage.getItem("guide-" + k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem("guide-" + k, v); } catch { /* private window: nothing is kept */ } } };

// ------------------------------------------------------------------ optional sections, folded under their headings
const folds = [], FOLDED = "onbeforematch" in document.documentElement ? "until-found" : ""; // where the browser's own search can open a hidden part, let it
function fold() {
  const list = document.querySelector("#sec-answers > h1"); // every answer now stands under its question as well
  if (list && document.querySelector("details.answer")) list.after(h("div", { class: "extra-note" }, h("p", {}, "Each answer is also under its question. This is the full list.")));
  document.querySelectorAll("section.extra, #sec-answers").forEach((sec) => {
    const note = sec.querySelector(":scope > .extra-note"); if (!note) return;
    const body = h("div", { class: "extra-body" }), minutes = () => Math.max(1, Math.round(body.textContent.split(/\s+/).length / 130));
    while (note.nextSibling) body.append(note.nextSibling);
    // What closes a chapter sits at the end of its last section. When that section is optional, the chapter's questions
    // and the end of the sitting must still stay in sight.
    const tail = [];
    for (let at = body; at; ) { const last = at.lastElementChild; if (last?.matches(".sitting, .sitting-end, [id^='questions-']")) { tail.unshift(last); last.remove(); } else at = last?.matches("section") ? last : null; }
    sec.append(body); sec.after(...tail);
    // the contents list marks the last heading above the reader, and a heading in a folded section has no place on the page
    body.querySelectorAll("section[id]").forEach((s) => document.querySelector(`#TOC a[href="#${CSS.escape(s.id)}"]`)?.removeAttribute("data-scroll-target"));
    const name = sec.querySelector("h1, h2, h3").textContent.trim(), button = h("button", { type: "button", class: "act", "aria-expanded": "false" }), read = minutes();
    const set = (open) => {
      if (open) body.removeAttribute("hidden"); else body.setAttribute("hidden", FOLDED);
      button.setAttribute("aria-expanded", String(open)); button.textContent = open ? "Fold this section" : `Open this section (about ${read} min)`; button.setAttribute("aria-label", `${button.textContent}: ${name}`);
      sec.classList.toggle("folded", !open); count();
    };
    button.addEventListener("click", () => set(body.hasAttribute("hidden")));
    body.addEventListener("beforematch", () => set(true));
    note.append(button); folds.push({ sec, body, set, open: () => !body.hasAttribute("hidden"), extra: sec.classList.contains("extra") });
  });
  const all = keep.get("open") === "all"; folds.forEach((f) => f.set(all && f.extra));
  let shut = []; // a printout shows everything, and the page folds again after it
  addEventListener("beforeprint", () => { shut = folds.filter((f) => !f.open()); shut.forEach((f) => f.set(true)); });
  addEventListener("afterprint", () => shut.splice(0).forEach((f) => f.set(false)));
}
const reveal = (id) => { // a link into a folded section opens it first
  let t = null; try { t = id && document.getElementById(decodeURIComponent(id)); } catch { /* a malformed fragment names nothing */ }
  if (!t) return; folds.forEach((f) => { if (f.sec === t || f.body.contains(t)) f.set(true); });
  for (let d = t.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
  for (let c = t.closest(".callout-collapse"); c; c = c.parentElement.closest(".callout-collapse")) { c.classList.add("show"); document.querySelector(`[aria-controls="${c.id}"]`)?.setAttribute("aria-expanded", "true"); }
};
const switches = [];
const extras = () => folds.filter((f) => f.extra), allOpen = () => extras().every((f) => f.open());
function count() { switches.forEach((b) => (b.textContent = allOpen() ? "Fold the optional sections" : "Open all optional sections")); }
function allSwitch() {
  const b = h("button", { type: "button", class: "act", onclick: () => { const open = !allOpen(); extras().forEach((f) => f.set(open)); keep.set("open", open ? "all" : ""); } });
  switches.push(b); return b;
}

// ------------------------------------------------------------------ the answer under each question
function answers() {
  const home = document.getElementById("sec-answers"); if (!home) return;
  const numbered = {}, named = {};
  home.querySelectorAll("ol").forEach((ol) => { if (ol.parentElement.closest("li")) return; let n = ol.start; [...ol.children].forEach((li) => (numbered[n++] = li)); });
  home.querySelectorAll("li > strong:first-child, li > p:first-child > strong:first-child").forEach((s) => { const m = /^([VTF]\d+)\.$/.exec(s.textContent.trim()); if (m) named[m[1]] = s.closest("li"); });
  const add = (li, answer) => {
    const copy = h("div", {}); copy.append(...[...answer.cloneNode(true).childNodes]);
    copy.querySelectorAll("[id]").forEach((e) => e.removeAttribute("id"));
    const label = copy.querySelector("strong"); if (label && /^[VTF]\d+\.$/.test(label.textContent.trim())) label.remove();
    li.append(h("details", { class: "answer" }, h("summary", {}, "Show the answer"), copy));
  };
  document.querySelectorAll(".callout-tip").forEach((box) => {
    if (home.contains(box)) return;
    box.querySelectorAll("ol").forEach((ol) => { if (ol.parentElement.closest("li")) return; let n = ol.start; [...ol.children].forEach((li) => { if (numbered[n]) add(li, numbered[n]); n++; }); });
    box.querySelectorAll("li").forEach((li) => { const m = /^([VTF]\d+)\./.exec(li.textContent.trim()); if (m && named[m[1]]) add(li, named[m[1]]); });
  });
}

function closers() { // a question in the running text keeps its answer back until the reader asks for it
  const held = [...document.querySelectorAll(".reveal")].map((answer) => {
    const set = (open) => { b.hidden = open; answer.classList.toggle("held", !open); }; // it stays in the page, where MathJax can draw its formula
    const b = h("button", { type: "button", class: "act check", onclick: () => { set(true); answer.tabIndex = -1; answer.focus({ preventScroll: true }); } }, "Check");
    answer.before(b); set(false); return { set, open: () => b.hidden };
  });
  let shown = [];
  addEventListener("beforeprint", () => { shown = held.filter((a) => !a.open()); shown.forEach((a) => a.set(true)); });
  addEventListener("afterprint", () => shown.splice(0).forEach((a) => a.set(false)));
}

// ------------------------------------------------------------------ the guess at the start, and its answer in the results
const GUESSES = { worse: "worse", same: "about the same", better: "better" };
function guess() {
  const ask = document.querySelector("#guess .callout-body-container, #guess .callout-body"), tell = document.querySelector("#guess-answer .callout-body-container, #guess-answer .callout-body"); if (!ask || !tell) return;
  let mine = keep.get("guess"); // held here as well, because a browser may refuse to store it
  const said = h("p", { class: "said", "aria-live": "polite" }), back = h("p", { class: "said" }), row = h("span", { class: "seg", role: "group", "aria-label": "Your guess" });
  const show = () => {
    const g = GUESSES[mine];
    row.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.key === mine)));
    said.textContent = g ? `Noted: ${g}. This page will remind you when the answer comes. (It is kept in your browser and sent nowhere.)` : "";
    back.replaceChildren(...(g ? ["Your guess was ", h("b", {}, g), "."] : ["You did not leave a guess at the start. Which one would it have been?"]));
  };
  for (const [key, name] of Object.entries(GUESSES)) row.append(h("button", { type: "button", "data-key": key, onclick: () => { mine = key; keep.set("guess", key); show(); } }, name[0].toUpperCase() + name.slice(1)));
  ask.append(h("p", { class: "asked" }, "Random centres score ", row), said); tell.prepend(back); show();
}

// ------------------------------------------------------------------ the five sittings, beside the text
function sittings() {
  const starts = [1, 2, 3, 4, 5].map((n) => document.getElementById("sitting-" + n)), side = document.querySelector("#quarto-sidebar, #quarto-margin-sidebar, nav#TOC")?.closest(".sidebar") ?? document.getElementById("TOC")?.parentElement;
  if (starts.some((s) => !s) || !side) return;
  const name = (s) => s.querySelector("strong").textContent.replace(/^Sitting \d of 5: /, "").replace(/\.$/, "");
  const links = starts.map((s, i) => h("a", { href: "#sitting-" + (i + 1), title: `Sitting ${i + 1}: ${name(s)}` }, h("b", {}, String(i + 1)), h("span", {}, name(s))));
  side.prepend(h("nav", { class: "route", "aria-label": "The five sittings" }, h("p", {}, "Sittings"), h("div", {}, ...links), allSwitch()));
  let waiting = false;
  const mark = () => { waiting = false; let at = -1; starts.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.4) at = i; }); links.forEach((a, i) => { if (i === at) a.setAttribute("aria-current", "step"); else a.removeAttribute("aria-current"); a.classList.toggle("past", i < at); }); };
  const soon = () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } };
  addEventListener("scroll", soon, { passive: true }); new ResizeObserver(soon).observe(document.body); mark();
}

for (const step of [answers, closers, fold, guess, sittings, figures]) try { step(); } catch (e) { console.warn(step.name, e); }
document.getElementById("open-optional")?.append(allSwitch()); count();
// Quarto makes room for its fixed menu bar after a click on a link, but not when the page opens at a section
const room = (v) => (document.documentElement.style.scrollPaddingTop = v);
document.addEventListener("click", (e) => { const a = e.target.closest("a[href^='#']"); if (a) { room(""); reveal(a.getAttribute("href").slice(1)); } }, { capture: true });
addEventListener("hashchange", () => reveal(location.hash.slice(1)));
room("66px"); reveal(location.hash.slice(1)); land();
