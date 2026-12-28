// Routines page on /api/v1/routines: GET/POST list, PATCH/DELETE {id}, POST {id}/run.
// Routine: {id,name,trigger:{kind,spec},action:{tool,args,notify},enabled,last_run_utc,last_status,run_count}.
// The tool picker comes from /ui/tools (READ and LOW tools only). New routines are saved switched off.
import { api, apiX, el, icon, ago, notAvailable, errorState, skeleton, toast, emptyState } from "/static/js/common.js";
import { DAYS, EVENTS, buildRoutine, coerce, describeAction, describeTrigger, dryRun } from "/static/js/routinelib.js";

const list = document.getElementById("routines"), form = document.getElementById("routine-form");
const $ = (id) => document.getElementById(id);
let tools = [];

// ------------------------------------------------------------------ list
function row(r) {
  const card = el("article", { class: "card routine" });
  const main = el("div");
  const h = el("h3");
  h.append(r.name, el("span", { class: "badge badge-" + (r.enabled ? "ok" : "quiet"), text: r.enabled ? "on" : "off" }));
  const bad = r.last_status && !/^(ok|done|succeeded)/i.test(r.last_status);
  main.append(h,
    el("p", { text: describeTrigger(r.trigger) + ": " + describeAction(r.action, tools) + "." }),
    el("p", { class: "muted small", text: `Last run: ${r.last_run_utc ? ago(r.last_run_utc) : "never"}${r.last_status ? " (" + r.last_status + ")" : ""}. Runs so far: ${r.run_count ?? 0}.` }));
  if (bad) main.querySelector("p.muted").append(el("span", { class: "badge badge-warn", text: "check it" }));
  const tl = el("div", { class: "actions-row" });
  const run = el("button", { class: "btn btn-sm", type: "button" }, icon("play"), "Run now");
  run.addEventListener("click", async () => {
    run.disabled = true;
    const res = await apiX("/routines/" + r.id + "/run", { method: "POST", timeout: 60000 });
    run.disabled = false;
    toast(res.ok ? "Ran: " + (res.data?.summary || res.data?.status || "done") : "Could not run it: " + (res.data?.detail || res.status), { kind: res.ok ? "ok" : "bad" });
    load();
  });
  const toggle = el("button", { class: "btn btn-sm", type: "button", "aria-pressed": r.enabled ? "true" : "false", text: r.enabled ? "Switch off" : "Switch on" });
  toggle.addEventListener("click", async () => { const res = await apiX("/routines/" + r.id, { method: "PATCH", body: { enabled: !r.enabled } }); res.ok ? load() : toast("Could not change it: " + (res.data?.detail || res.status), { kind: "bad" }); });
  const dry = el("button", { class: "btn btn-quiet btn-sm", type: "button" }, icon("eye"), "Dry run");
  dry.addEventListener("click", () => showDry(card, dryRun(r, tools.find((t) => t.name === r.action.tool), { killOn: document.body.dataset.kill === "1" })));
  const del = el("button", { class: "btn btn-danger btn-sm", type: "button", "aria-label": "Delete " + r.name }, icon("trash"), "Delete");
  del.addEventListener("click", async () => {
    const res = await apiX("/routines/" + r.id, { method: "DELETE" });
    if (!res.ok) { toast("Could not delete it.", { kind: "bad" }); return; }
    toast(`Deleted "${r.name}".`, { kind: "ok", action: { label: "Undo", run: async () => { await apiX("/routines", { method: "POST", body: { name: r.name, trigger: r.trigger, action: r.action, enabled: false } }); load(); } } });
    load();
  });
  tl.append(run, toggle, dry, del);
  card.append(main, tl);
  return card;
}

function showDry(host, lines) {
  host.querySelector(".dry")?.remove();
  const box = el("div", { class: "dry", role: "note" });
  box.append(el("strong", { text: "Dry run: nothing was changed" }));
  const ul = el("ul"); lines.forEach((l) => ul.append(el("li", { text: l }))); box.append(ul);
  host.append(box);
}

async function load() {
  list.replaceChildren(skeleton(3));
  const res = await apiX("/routines");
  if (res.status === 404 || res.status === 501) { $("new-routine").disabled = true; list.replaceChildren(notAvailable("Routines")); return; }
  if (!res.ok) { list.replaceChildren(errorState("routines", load)); return; }
  const rows = Array.isArray(res.data) ? res.data : [];
  list.replaceChildren();
  if (!rows.length) list.append(emptyState("routines", "No routines yet", "Create one to read your pipeline every morning, or run a weekly review."));
  rows.forEach((r) => list.append(row(r)));
}

// ------------------------------------------------------------------ builder
function kind() { return document.querySelector('input[name="rf-kind"]:checked').value; }
function syncKind() {
  $("rf-clock").hidden = kind() !== "clock"; $("rf-interval").hidden = kind() !== "interval"; $("rf-event").hidden = kind() !== "event";
}
document.querySelectorAll('input[name="rf-kind"]').forEach((i) => i.addEventListener("change", syncKind));

DAYS.forEach((d) => {
  const lab = el("label", { class: "chip" });
  lab.append(el("input", { type: "checkbox", value: d, name: "rf-day" }), el("span", { text: d[0].toUpperCase() + d.slice(1) }));
  $("rf-days").append(lab);
});
EVENTS.forEach(([v, l]) => $("rf-ev").append(el("option", { value: v, text: l })));
$("rf-ev").addEventListener("change", () => { $("rf-evtool-wrap").hidden = $("rf-ev").value !== "action_succeeded"; });

function fillTools() {
  $("rf-tool").replaceChildren(el("option", { value: "", text: "Choose..." }));
  const groups = new Map();
  tools.forEach((t) => { if (!groups.has(t.source)) groups.set(t.source, []); groups.get(t.source).push(t); });
  for (const [src, ts] of groups) {
    const g = el("optgroup", { label: src.replace("_", " ") });
    ts.forEach((t) => g.append(el("option", { value: t.name, text: t.name })));
    $("rf-tool").append(g);
  }
  $("rf-evtool").replaceChildren(el("option", { value: "", text: "Any tool" }));
  tools.forEach((t) => $("rf-evtool").append(el("option", { value: t.name, text: t.name })));
}

function drawArgs() {
  const t = tools.find((x) => x.name === $("rf-tool").value);
  $("rf-tool-desc").textContent = t ? t.description + (t.tier === "low" ? " (makes a change: asks for your approval each time)" : " (read only)") : "";
  $("rf-args").replaceChildren();
  for (const f of t?.fields || []) {
    const id = "arg-" + f.name;
    const wrap = el("div", { class: "field" });
    wrap.append(el("label", { for: id, text: f.name.replace(/_/g, " ") + (f.required ? " (required)" : "") }));
    let input;
    if (f.type === "boolean") input = el("input", { id, type: "checkbox", "data-arg": f.name });
    else if (f.enum) { input = el("select", { id, "data-arg": f.name }); input.append(el("option", { value: "", text: "-" })); f.enum.forEach((v) => input.append(el("option", { value: v, text: v }))); }
    else input = el("input", { id, "data-arg": f.name, type: f.type === "string" ? "text" : "number", maxlength: f.maxLength, min: f.minimum, max: f.maximum, placeholder: f.default !== undefined ? String(f.default) : "" });
    wrap.append(input);
    $("rf-args").append(wrap);
  }
}
$("rf-tool").addEventListener("change", drawArgs);

function collect() {
  const t = tools.find((x) => x.name === $("rf-tool").value);
  const args = {}; let err = null;
  for (const f of t?.fields || []) {
    const node = $("arg-" + f.name);
    const raw = f.type === "boolean" ? (node.checked ? "true" : "") : node.value;
    const c = coerce(f, raw);
    if (c.error) err = err || c.error; else args[f.name] = c.value;
  }
  const form_ = { name: $("rf-name").value, kind: kind(), at: $("rf-at").value, days: [...document.querySelectorAll('input[name="rf-day"]:checked')].map((i) => i.value), every: $("rf-every").value, event: $("rf-ev").value, eventTool: $("rf-evtool").value, tool: $("rf-tool").value, args, notify: $("rf-notify").checked };
  const built = buildRoutine(form_);
  if (err && built.ok) return { ok: false, error: err };
  return built;
}
const showErr = (m) => { $("rf-error").hidden = !m; $("rf-error").textContent = m || ""; };

$("rf-dryrun").addEventListener("click", () => {
  const b = collect();
  if (!b.ok) { showErr(b.error); return; }
  showErr("");
  const box = $("rf-dry"); box.hidden = false; box.replaceChildren(el("strong", { text: "Dry run: nothing was changed" }));
  const ul = el("ul"); dryRun(b.body, tools.find((t) => t.name === b.body.action.tool), { killOn: document.body.dataset.kill === "1" }).forEach((l) => ul.append(el("li", { text: l }))); box.append(ul);
});
$("new-routine").addEventListener("click", () => { form.hidden = false; $("rf-name").focus(); });
$("rf-cancel").addEventListener("click", () => { form.hidden = true; $("new-routine").focus(); });
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const b = collect();
  if (!b.ok) { showErr(b.error); return; }
  showErr("");
  const res = await apiX("/routines", { method: "POST", body: b.body });
  if (res.ok) { form.hidden = true; form.reset(); syncKind(); drawArgs(); $("rf-dry").hidden = true; toast("Routine saved, switched off. Switch it on when you are happy with the dry run.", { kind: "ok", ms: 8000 }); load(); }
  else showErr(typeof res.data?.detail === "string" ? res.data.detail : "The assistant refused that routine.");
});

async function start() {
  const t = await api("/ui/tools");
  tools = t.ok ? t.data.tools : [];
  fillTools(); syncKind(); drawArgs();
  load();
}
start();
