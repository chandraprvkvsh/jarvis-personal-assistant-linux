import { apiX, toast } from "/static/js/common.js";
// Settings: show the custom colour box only when "Custom" is chosen, and preview the theme at once.
const form = document.getElementById("appearance-form");
if (form) {
  const custom = document.getElementById("custom-field");
  const sync = () => {
    const chosen = form.querySelector('input[name="accent"]:checked');
    if (custom) custom.hidden = !(chosen && chosen.value === "custom");
    const theme = form.querySelector('input[name="theme"]:checked');
    if (theme) document.documentElement.dataset.theme = theme.value;
  };
  form.addEventListener("change", sync);
  sync();
}

// ---- Voice approvals: GET|PUT /api/v1/voice-approvals/settings -> {settings:{enabled,mode,show_code_on_screen}, convenience_risks}

const vaBody = document.getElementById("va-body");
if (vaBody) {
  const status = document.getElementById("va-status"), warning = document.getElementById("va-warning");
  const modeInputs = [...document.querySelectorAll('input[name="va-mode"]')];
  let current = null;
  const draw = (data) => {
    current = data.settings;
    document.getElementById("va-enabled").checked = !!current.enabled;
    document.getElementById("va-code").checked = !!current.show_code_on_screen;
    modeInputs.forEach((i) => { i.checked = i.value === current.mode; });
    document.getElementById("va-risk").textContent = data.convenience_risks || "";
    warning.hidden = true;
  };
  const save = async (patch, okText) => {
    const res = await apiX("/voice-approvals/settings", { method: "PUT", body: patch });
    if (!res.ok) { toast("Could not save: " + (res.data?.detail || res.status), { kind: "bad" }); return false; }
    draw(res.data);
    if (okText) toast(okText, { kind: "ok" });
    return true;
  };
  const load = async () => {
    const res = await apiX("/voice-approvals/settings");
    if (res.status === 501 || res.status === 404) { status.textContent = "Voice approvals are not running in this version or mode."; return; }
    if (!res.ok) { status.textContent = "Could not load the voice approval settings."; return; }
    status.hidden = true; vaBody.hidden = false;
    draw(res.data);
  };
  document.getElementById("va-enabled").addEventListener("change", (e) => save({ enabled: e.target.checked }, "Saved."));
  document.getElementById("va-code").addEventListener("change", (e) => save({ show_code_on_screen: e.target.checked }, "Saved."));
  modeInputs.forEach((i) => i.addEventListener("change", async () => {
    if (i.value === "convenience") { warning.hidden = false; document.getElementById("va-confirm").focus(); return; }
    warning.hidden = true;
    await save({ mode: "standard" }, "Standard mode.");
  }));
  document.getElementById("va-confirm").addEventListener("click", async () => { await save({ mode: "convenience" }, "Convenience mode is ON."); });
  document.getElementById("va-cancel").addEventListener("click", () => { modeInputs.forEach((x) => { x.checked = x.value === (current?.mode || "standard"); }); warning.hidden = true; });
  load();
}
