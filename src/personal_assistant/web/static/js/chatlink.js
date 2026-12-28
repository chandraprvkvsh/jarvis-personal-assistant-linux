// A small, separate /ws/chat connection for quick actions on the tracker ("add a task", "log minutes").
// It sends one instant-path sentence and waits for the outcome, so the page can show it optimistically and then
// confirm or roll back. Anything that changes data still goes through the same approval rules as chat.
import { api } from "/static/js/common.js";

const CONV = "tracker-quick";

export function runCommand(text, { timeoutMs = 30000, onApproval } = {}) {
  return new Promise((resolve) => {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    let ws;
    try { ws = new WebSocket(scheme + "://" + location.host + "/ws/chat"); } catch { resolve({ status: "error", summary: "Could not connect." }); return; }
    const out = { status: "error", summary: "No answer.", actionId: null, action: null, tools: new Map() };
    const finish = (status, summary) => { clearTimeout(timer); out.status = status; if (summary) out.summary = summary; try { ws.close(); } catch { /* closed */ } resolve(out); };
    const timer = setTimeout(() => finish("error", "The assistant did not answer in time."), timeoutMs);
    ws.addEventListener("open", () => ws.send(JSON.stringify({ type: "user_message", conversation_id: CONV, text, client_msg_id: crypto.randomUUID() })));
    ws.addEventListener("error", () => finish("error", "Could not reach the assistant."));
    ws.addEventListener("message", (m) => {
      let ev; try { ev = JSON.parse(m.data); } catch { return; }
      if (ev.type === "tool_started") out.tools.set(ev.action.id, ev.action);
      else if (ev.type === "approval_required") { out.status = "approval"; out.action = ev.action; out.actionId = ev.action.id; out.summary = ev.action.preview; if (onApproval) onApproval(ev.action); }
      else if (ev.type === "tool_result") { out.actionId = ev.action_id; if (out.status !== "approval") { out.status = ev.ok ? "done" : "failed"; out.summary = ev.summary; } }
      else if (ev.type === "error") finish("error", ev.message);
      else if (ev.type === "turn_done") finish(out.status === "error" ? "done" : out.status);
    });
    ws.addEventListener("close", () => { if (out.status === "error") finish("error"); });
  });
}

export const approve = (id) => api("/api/v1/approvals/" + id + "/approve", { method: "POST" });
export const reject = (id) => api("/api/v1/approvals/" + id + "/reject", { method: "POST" });
export const undoAction = (id) => api("/api/v1/actions/" + id + "/undo", { method: "POST" });
