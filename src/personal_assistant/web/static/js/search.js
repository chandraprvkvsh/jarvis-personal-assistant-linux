// Notes search on the real endpoints: GET /api/v1/search?q= -> {mode:"bm25"|"hybrid", results:[{doc,heading,snippet,score,source,chunk_id}]},
// GET /search/status -> {enabled,available,model,indexed,chunks,reason}, POST /search/semantic {enabled}, POST /search/index (202).
// Snippets are text; query words are highlighted by splitting the text, never by inserting HTML.
import { apiX, el, icon, notAvailable, errorState, emptyState, skeleton, toast } from "/static/js/common.js";

const out = document.getElementById("results"), q = document.getElementById("q");

export function highlight(text, term) {
  const p = el("p");
  const words = [...new Set(String(term).toLowerCase().split(/\s+/).filter((w) => w.length > 1))].map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const src = String(text).replace(/\*\*/g, "");
  if (!words.length) { p.textContent = src; return p; }
  const re = new RegExp("(" + words.join("|") + ")", "gi");
  src.split(re).forEach((part, i) => { if (!part) return; if (i % 2 === 1) p.append(el("mark", { text: part })); else p.append(document.createTextNode(part)); });
  return p;
}

async function run(term) {
  if (!term) return;
  history.replaceState(null, "", "/search?q=" + encodeURIComponent(term));
  out.replaceChildren(skeleton(4));
  const res = await apiX("/search?q=" + encodeURIComponent(term), { fixture: true });
  if (res.status === 404 || res.status === 501) { out.replaceChildren(notAvailable("Notes search")); return; }
  if (!res.ok) { out.replaceChildren(errorState("search results", () => run(term))); return; }
  const rows = res.data?.results || [];
  out.replaceChildren();
  if (!rows.length) { out.append(emptyState("search", "Nothing found", "Try other words, or add a notes folder on the Data page.")); return; }
  out.append(el("p", { class: "muted small", text: `${rows.length} result${rows.length > 1 ? "s" : ""}, ${res.data.mode === "hybrid" ? "keyword and meaning combined" : "keyword match"}.` }));
  const stack = el("div", { class: "stack" });
  for (const r of rows) {
    const card = el("article", { class: "card result", id: "chunk-" + (r.chunk_id ?? "") });
    card.append(el("h2", {}, icon("briefing"), " " + (r.heading || r.doc)), highlight(r.snippet, term), el("span", { class: "doc", text: `${r.doc}${r.source ? "  /  " + r.source : ""}${typeof r.score === "number" ? "  /  score " + r.score.toFixed(2) : ""}` }));
    stack.append(card);
  }
  out.append(stack);
  const hit = new URLSearchParams(location.search).get("chunk");
  if (hit) document.getElementById("chunk-" + hit)?.scrollIntoView({ block: "center" });
}

// ---- semantic status
const sem = document.getElementById("sem"), toggle = document.getElementById("sem-toggle"), idx = document.getElementById("sem-index");
async function status() {
  const res = await apiX("/search/status", { fixture: true });
  if (!res.ok) { sem.hidden = true; return; }
  const s = res.data; sem.hidden = false;
  document.getElementById("mode-badge").textContent = s.enabled && s.available ? "hybrid" : "keyword";
  document.getElementById("mode-badge").className = "badge badge-" + (s.enabled && s.available ? "ok" : "quiet");
  document.getElementById("sem-text").textContent = s.available ? `Model ${s.model || "?"}: ${s.indexed ?? 0} of ${s.chunks ?? 0} passages indexed.` : "Semantic search is not available: " + (s.reason || "not installed") + ". Keyword search still works.";
  toggle.checked = !!s.enabled; toggle.disabled = !s.available; idx.disabled = !s.available || !s.enabled;
}
toggle.addEventListener("change", async () => {
  const res = await apiX("/search/semantic", { method: "POST", body: { enabled: toggle.checked }, fixture: true });
  if (!res.ok) toast("Could not change search mode.", { kind: "bad" });
  status();
});
idx.addEventListener("click", async () => {
  idx.disabled = true;
  const res = await apiX("/search/index", { method: "POST", fixture: true });
  toast(res.ok ? "Building the index in the background. Come back in a minute." : "Could not start the index: " + (res.data?.detail || res.status), { kind: res.ok ? "ok" : "bad" });
  setTimeout(status, 4000);
});
document.getElementById("search-form").addEventListener("submit", (e) => { e.preventDefault(); run(q.value.trim()); });
if (q.value.trim()) run(q.value.trim());
status();
