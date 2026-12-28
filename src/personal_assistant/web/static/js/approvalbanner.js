// The active approval challenge, in the app shell on every page (including chat): GET /api/v1/approvals/active
// -> {action_id, code_visible_on_screen, code?, expires_utc, buttons}. Approve and Reject use the normal approval API.
// The spoken code lives only in this element's text while the window is open: never stored, never logged.
import { apiX, api, toast } from "/static/js/common.js";
import { viewModel, announcement, decisionMessage, staleMessage } from "/static/js/activelib.js";

const POLL_MS = 2000, POLL_TIMEOUT_MS = 5000, DECIDE_MS = 60000;
const box = document.getElementById("approval-banner");
if (box) {
  const text = document.getElementById("ab-text"), codeEl = document.getElementById("ab-code"), timeEl = document.getElementById("ab-time"), live = document.getElementById("ab-live"), staleEl = document.getElementById("ab-stale");
  const approveBtn = document.getElementById("ab-approve"), rejectBtn = document.getElementById("ab-reject");
  let model = null, prevLeft = null, tick = null, busy = false, expires = null, previews = new Map(), stale = "", asked = 0, answered = 0;

  const paintButtons = () => { approveBtn.disabled = rejectBtn.disabled = busy || !!stale; };

  /** The last check failed: what is on screen may be out of date, so it cannot be answered until a check works again. */
  function setStale(message) {
    if (message && message !== stale) live.textContent = message;
    stale = message;
    staleEl.textContent = message;
    staleEl.hidden = !message;
    paintButtons();
  }

  async function decide(verb) {
    if (!model || busy || stale) return;
    busy = true; paintButtons();
    try {
      // approving also runs the action, which can take a while
      const res = await api("/api/v1/approvals/" + encodeURIComponent(model.actionId) + "/" + verb, { method: "POST", timeout: DECIDE_MS });
      toast(decisionMessage(verb, res.status), { kind: res.ok ? "ok" : "bad", ms: res.ok ? 6000 : 12000 });
      document.dispatchEvent(new CustomEvent("pa:status-refresh"));
    } finally { busy = false; paintButtons(); await poll(); }
  }
  approveBtn.addEventListener("click", () => decide("approve"));
  rejectBtn.addEventListener("click", () => decide("reject"));

  function hide() { box.hidden = true; model = null; prevLeft = null; codeEl.textContent = ""; setStale(""); clearInterval(tick); tick = null; }

  function drawTime() {
    if (!model) return;
    const left = Math.max(0, Math.ceil(expires - Date.now() / 1000));
    timeEl.textContent = left + " s left";
    const say = announcement(prevLeft, left, model.code);
    if (say) live.textContent = say;
    prevLeft = left;
    if (left <= 0) hide();
  }

  function show(m, preview) {
    const fresh = !model || model.actionId !== m.actionId;
    model = m;
    expires = Date.now() / 1000 + m.left;
    box.hidden = false;
    text.textContent = preview ? "Approval waiting: " + preview : "An approval is waiting for you.";
    codeEl.textContent = m.code ? "Voice code: " + m.code : "";
    codeEl.hidden = !m.code;
    approveBtn.hidden = rejectBtn.hidden = !m.buttons;
    paintButtons();
    if (fresh) { prevLeft = null; clearInterval(tick); tick = setInterval(drawTime, 1000); }
    drawTime();
  }

  async function poll() {
    const turn = ++asked;
    const res = await apiX("/approvals/active", { timeout: POLL_TIMEOUT_MS });
    if (turn < answered) return; // a newer check has already been shown
    answered = turn;
    if (!res.ok || !res.data) { if (model) setStale(staleMessage(res.status)); return; }
    const m = viewModel(res.data);
    if (!m) { hide(); return; }
    setStale("");
    show(m, previews.get(m.actionId));
  }

  document.addEventListener("pa:pending", (e) => { previews = new Map((e.detail?.pending || []).map((p) => [p.id, p.tool + ": " + p.preview])); });
  poll();
  setInterval(() => { if (!document.hidden) poll(); }, POLL_MS);
  document.addEventListener("pa:status-refresh", poll);
}
