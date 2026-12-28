// First-run wizard: doctor results, notes folder, voice link, appearance, kill-switch explainer.
import { api, el, icon, store, toast } from "/static/js/common.js";
import { setAppearance, setKill } from "/static/js/palette.js";

const list = document.getElementById("doctor-list");
async function check() {
  list.replaceChildren(el("li", { class: "muted", text: "Checking" }));
  const res = await api("/ui/doctor", { timeout: 30000 });
  list.replaceChildren();
  const rows = res.ok ? res.data?.results : null;
  if (!rows) { list.append(el("li", { class: "muted", text: "No results yet. Run pa doctor in a terminal." })); return; }
  for (const r of rows) {
    const kind = r.status === "ok" ? "ok" : r.status === "warn" ? "warn" : "bad";
    const li = el("li");
    li.append(el("span", { class: "badge badge-" + kind }, icon(kind), r.status), el("strong", { text: r.name }), el("span", { class: "muted", text: r.detail || "" }));
    list.append(li);
  }
}
document.getElementById("recheck").addEventListener("click", check);

document.getElementById("step-notes").addEventListener("submit", async (e) => {
  e.preventDefault();
  const path = document.getElementById("notes-path").value.trim(), st = document.getElementById("notes-status");
  if (!path.startsWith("/") && !path.startsWith("~")) { st.textContent = "Enter the full path, starting with / or ~."; return; }
  st.textContent = "Adding...";
  const add = await api("/api/v1/sources", { method: "POST", body: { path } });
  if (!add.ok || add.data?.id === undefined) { st.textContent = "Could not add that folder (" + (add.status || "offline") + ")."; return; }
  const scan = await api("/api/v1/sources/" + add.data.id + "/scan", { method: "POST" });
  st.textContent = scan.ok ? "Added and scanned." : "Added. The scan did not finish: try again on the Data page.";
});

const themes = [["light", "Light"], ["dark", "Dark"], ["high_contrast", "High contrast"], ["auto", "Follow my system"]];
const box = document.getElementById("theme-choices");
themes.forEach(([key, label]) => { const b = el("button", { class: "chip-btn", type: "button", text: label }); b.addEventListener("click", () => setAppearance({ theme: key })); box.append(b); });
document.querySelectorAll("[data-dens]").forEach((b) => {
  const draw = () => document.querySelectorAll("[data-dens]").forEach((x) => x.setAttribute("aria-pressed", String(document.documentElement.dataset.density === x.dataset.dens)));
  b.addEventListener("click", async () => { await setAppearance({ density: b.dataset.dens }); draw(); }); draw();
});
document.getElementById("kill-test").addEventListener("click", () => setKill(true));
document.getElementById("kill-off").addEventListener("click", () => setKill(false));
document.getElementById("finish").addEventListener("click", () => { store("pa.onboarded", true); toast("Setup finished.", { kind: "ok" }); location.href = "/"; });
check();
