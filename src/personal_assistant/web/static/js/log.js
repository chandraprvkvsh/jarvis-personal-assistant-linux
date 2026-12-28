// Log page on /api/v1/console/daybook: GET entries?from=&to=, POST undo {batch_id, confirm}.
import { apiX, el, icon, toast, emptyState, errorState, skeleton } from "/static/js/common.js";
import { byDay, savedWith, undoMessage } from "/static/js/loglib.js";

const list = document.getElementById("log"), note = document.getElementById("log-note"), days = document.getElementById("log-days");
let entries = [], turn = 0;

const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

function askUndo(row, e, opener) {
  list.querySelector(".log-confirm")?.remove();
  const all = savedWith(entries, e.batch_id);
  const box = el("div", { class: "log-confirm", role: "group", "aria-label": "Confirm undo" });
  box.append(el("p", { text: "This removes everything saved together:" }));
  const ul = el("ul"); all.forEach((x) => ul.append(el("li", { text: `${x.words} (${x.date})` }))); box.append(ul);
  const yes = el("button", { class: "btn btn-danger btn-sm", type: "button", text: "Undo this save" });
  const no = el("button", { class: "btn btn-quiet btn-sm", type: "button", text: "Keep it" });
  no.addEventListener("click", () => { box.remove(); opener.focus(); });
  yes.addEventListener("click", async () => {
    yes.disabled = true;
    const res = await apiX("/console/daybook/undo", { method: "POST", body: { batch_id: e.batch_id, confirm: true }, timeout: 60000 });
    if (res.ok) toast(undoMessage(res.data), { kind: res.data.copies_left ? "warn" : "ok", ms: 12000 });
    else toast(res.data?.error ? `Not undone: ${res.data.error}.` : "No clear answer: check the list below.", { kind: "bad", ms: 12000 });
    load();
  });
  box.append(el("div", { class: "actions-row" }, yes, no));
  row.append(box);
  no.focus();
}

function entryRow(e) {
  const li = el("li");
  const line = el("div", { class: "actions-row" }, el("span", { class: "grow", text: e.words }));
  if (e.batch_id) {
    const b = el("button", { class: "btn btn-quiet btn-sm", type: "button", "aria-label": `Undo ${e.words}` }, icon("undo"), "Undo");
    b.addEventListener("click", () => askUndo(li, e, b));
    line.append(b);
  }
  li.append(line);
  return li;
}

async function load() {
  const mine = ++turn;
  note.textContent = "";
  list.replaceChildren(skeleton(3));
  const to = new Date(), from = new Date();
  from.setDate(from.getDate() - (Number(days.value) - 1));
  const res = await apiX(`/console/daybook/entries?from=${iso(from)}&to=${iso(to)}`);
  if (mine !== turn) return; // a newer choice is loading
  if (res.status === 404) { list.replaceChildren(emptyState("info", "No life logger", "The life logger is not installed, so there is nothing to show here.")); return; }
  if (!res.ok || !Array.isArray(res.data?.entries)) { list.replaceChildren(errorState("your log", load)); return; }
  entries = res.data.entries;
  if (res.data.truncated) note.textContent = "There are too many entries to show them all: the oldest ones are left out.";
  list.replaceChildren();
  if (!entries.length) list.append(emptyState("log", "Nothing logged in these days", "Say it in chat, for example: gym for an hour."));
  for (const [day, rows] of byDay(entries)) {
    const card = el("section", { class: "card" }, el("h2", { text: new Date(day + "T12:00").toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" }) }));
    const ul = el("ul", { class: "stack" }); rows.forEach((e) => ul.append(entryRow(e)));
    card.append(ul); list.append(card);
  }
}
days.addEventListener("change", load);
load();
