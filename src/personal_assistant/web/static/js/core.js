// The reactor core and the side cards on the Console page. Look only: it watches the state the page already shows
// (#voice-state, #ask-log, the talk button, the pause row, the kill switch) and calls nothing.
import { el } from "/static/js/common.js";
import { coreState, glanceCards } from "/static/js/corelib.js";

const $ = (id) => document.getElementById(id);

export function initCore() {
  const core = $("core"), label = $("core-label"), voice = $("voice-state"), log = $("ask-log"), mic = $("mic"), pause = $("pause-row"), root = $("console");
  if (!core) return;
  const paint = () => {
    const v = coreState({
      kill: root.dataset.kill === "1",
      paused: pause.dataset.paused === "1",
      busy: log.getAttribute("aria-busy") === "true",
      talking: mic.getAttribute("aria-pressed") === "true",
      voice: voice.textContent.replace(/^Voice: /, "").trim(),
    });
    if (core.dataset.state !== v.state) core.dataset.state = v.state;
    if (label.textContent !== v.label) label.textContent = v.label;
  };
  const seen = new MutationObserver(paint);
  seen.observe(voice, { childList: true, characterData: true, subtree: true });
  seen.observe(log, { attributes: true, attributeFilter: ["aria-busy"] });
  seen.observe(mic, { attributes: true, attributeFilter: ["aria-pressed"] });
  seen.observe(pause, { attributes: true, attributeFilter: ["data-paused"] });
  seen.observe(root, { attributes: true, attributeFilter: ["data-kill"] });
  paint();
}

function card(c) {
  const ul = el("ul", { class: "glance-rows" });
  for (const r of c.rows) {
    const li = el("li", {}, el("span", { class: "glance-k", text: r.label }), r.value ? el("span", { class: "glance-v" + (r.warn ? " is-warn" : ""), text: r.value }) : null);
    if (r.target) li.append(el("progress", { class: "glance-bar", max: String(r.target), value: String(Math.min(r.done, r.target)), "aria-hidden": "true" }));
    ul.append(li);
  }
  return el("section", { class: "glance-card", "aria-labelledby": "glance-" + c.id }, el("h2", { id: "glance-" + c.id, text: c.title }), ul);
}

/** Draws the side cards from the overview; null (the overview failed) removes them, so nothing old looks current. */
export function paintGlance(overview) {
  const d = new Date(), pad = (n) => String(n).padStart(2, "0");
  const g = glanceCards(overview, `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`);
  for (const side of ["left", "right"]) {
    const box = $("glance-" + side);
    box.replaceChildren(...g[side].map(card));
    box.hidden = !g[side].length;
  }
}
