// The Console's read-only "Settings at a glance" panel. It only reads (GET) and shows plain words; every change is made on the
// page linked in each box or with `pa ...`. No control here can change consent, plug-in trust or voice approvals.
import { api, el, icon } from "/static/js/common.js";
import { voiceBox, proactiveBox, ritualsBox, pluginsBox, modelBox, adviceBox, lastResultItems, lastResultNodes } from "/static/js/consolesettingslib.js";

const $ = (id) => document.getElementById(id);
const STALE_MS = 60000;

function paint(id, box) {
  const body = $(`set-${id}-body`);
  const kids = [];
  if (box.state === "error") kids.push(el("p", { class: "set-error", text: box.message }));
  else if (box.state === "empty") kids.push(el("p", { class: "muted", text: box.message }));
  if (box.rows.length) {
    const dl = el("dl", { class: "kv" });
    for (const [k, v] of box.rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
    kids.push(dl);
  }
  if (box.items.length) {
    const ul = el("ul", { class: "set-list" });
    for (const i of box.items) ul.append(el("li", {}, el("span", { text: i.text }), i.note ? el("span", { class: "set-note", text: " " + i.note }) : null));
    kids.push(ul);
  }
  if (box.warning) {
    const w = el("p", { class: "set-warning", role: "note" });
    w.append(icon("warn"), el("span", { text: box.warning }));
    kids.push(w);
  }
  if (box.note) kids.push(el("p", { class: "muted small", text: box.note }));
  body.replaceChildren(...kids);
  body.setAttribute("aria-busy", "false");
}

// The user-only last results of ready plug-ins (protocol 1.1 owner_text). Plain text only: lastResultNodes puts every
// plug-in string into textContent.
async function paintResults(plugins) {
  const rows = plugins && plugins.ok && plugins.data && Array.isArray(plugins.data.plugins) ? plugins.data.plugins : [];
  const ready = rows.filter((p) => p && typeof p.id === "string" && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(p.id) && p.status === "ready").slice(0, 4);
  const body = $("set-plugins-body");
  for (const p of ready) {
    const res = await api("/api/v1/plugins/" + encodeURIComponent(p.id) + "/last-result");
    const node = lastResultNodes(el, p.title || p.id, lastResultItems(p.id, res));
    if (node) body.append(node);
  }
}

export function initSettings({ announce }) {
  const S = { busy: false, at: 0, settings: null, voice: undefined };
  async function load(manual) {
    if (S.busy) return;
    S.busy = true;
    const btn = $("set-refresh");
    btn.disabled = true;
    const [settings, proactive, rituals, plugins, status, advice] = await Promise.all([
      api("/api/v1/settings"), api("/api/v1/proactive/status"), api("/api/v1/rituals/due"), api("/api/v1/plugins"), api("/ui/status"), api("/api/v1/advice/status"),
    ]);
    S.settings = settings;
    paint("voice", voiceBox(settings, S.voice));
    paint("proactive", proactiveBox(proactive));
    paint("rituals", ritualsBox(rituals));
    paint("plugins", pluginsBox(plugins));
    paintResults(plugins);
    paint("model", modelBox(status, advice));
    paint("advice", adviceBox(advice));
    S.at = Date.now();
    S.busy = false;
    btn.disabled = false;
    if (manual) announce("Settings summary refreshed.");
  }
  $("set-refresh").addEventListener("click", () => load(true));
  document.addEventListener("visibilitychange", () => { if (!document.hidden && Date.now() - S.at > STALE_MS) load(false); });
  load(false);
  return { setVoice(v) { S.voice = v; if (S.settings) paint("voice", voiceBox(S.settings, v)); } };
}
