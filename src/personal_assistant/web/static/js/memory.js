// Memory page: suggestions from GET /api/v1/memory/suggestions -> [{id,text,kind,source_message_id,created_utc}];
// accept = POST .../{id}/accept (201, a MemoryItem), dismiss = POST .../{id}/dismiss (204).
import { apiX, el, icon, toast, ago } from "/static/js/common.js";

const box = document.getElementById("suggestions"), list = document.getElementById("suggest-list");

async function load() {
  const res = await apiX("/memory/suggestions", { fixture: true });
  const rows = res.ok && Array.isArray(res.data) ? res.data : [];
  box.hidden = rows.length === 0;
  list.replaceChildren();
  for (const s of rows) {
    const li = el("li");
    const t = el("span", {});
    t.append(el("strong", { text: s.text }), el("span", { class: "muted small", text: `  ${s.kind}, ${ago(s.created_utc)}` }));
    const row = el("span", { class: "actions-row" });
    const yes = el("button", { class: "btn btn-primary btn-sm", type: "button" }, icon("ok"), "Remember");
    const no = el("button", { class: "btn btn-sm", type: "button", "aria-label": "Dismiss: " + s.text }, icon("x"), "Dismiss");
    yes.addEventListener("click", async () => {
      yes.disabled = no.disabled = true;
      const r = await apiX("/memory/suggestions/" + s.id + "/accept", { method: "POST", fixture: true });
      if (r.ok && r.data?.crisis && r.data.card) { // nothing was stored: the fixed card's words stay up instead
        const c = r.data.card, card = el("section", { class: "card crisis", role: "alert" });
        card.append(el("h3", { text: c.title }), el("p", { text: c.body }), ...(c.lines || []).map((l) => el("p", { text: l })));
        li.replaceChildren(card);
      } else if (r.ok) { toast("Remembered.", { kind: "ok", ms: 1500 }); setTimeout(() => location.reload(), 600); } else { toast("Could not save it.", { kind: "bad" }); yes.disabled = no.disabled = false; }
    });
    no.addEventListener("click", async () => {
      yes.disabled = no.disabled = true;
      const r = await apiX("/memory/suggestions/" + s.id + "/dismiss", { method: "POST", fixture: true });
      if (r.ok) { document.dispatchEvent(new CustomEvent("pa:suggestions-refresh")); load(); } else { toast("Could not dismiss it.", { kind: "bad" }); yes.disabled = no.disabled = false; }
    });
    row.append(yes, no);
    li.append(t, row);
    list.append(li);
  }
  document.dispatchEvent(new CustomEvent("pa:suggestions-refresh"));
}
load();
