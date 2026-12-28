// what an approval card says. Pure functions, no DOM, no network: tested with node.
// - approvalLines: the "what will happen" lines in plain words. Reference numbers (batch ids, entry ids, hashes) are
//   not shown: they tell a person nothing, and the read-back above the card already lists what will be saved.
// - approvalOutcome: the card's heading and status line once the approval was decided (approved, denied, expired...).
// - attachApprovals: where each earlier approval belongs in a reloaded conversation.

const clip = (v, n) => String(v === undefined || v === null ? "" : v).slice(0, n);
const ID_KEY = /(?:^|_)(?:id|ids|uuid|sha256|hash|digest|token|idempotency_key|request_id)$/i;
const ID_VALUE = /^(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32,128})$/i;
const QUIET_ID = /^(?:batch_id|entry_ids|sha256)$/; // the life log's own references and the health hash: never listed
const MAX_VALUE = 4000; // longer than any tool's text argument; a cut is always marked
const whole = (v) => { const s = String(v === undefined ? "" : v); return s.length > MAX_VALUE ? s.slice(0, MAX_VALUE) + CUT : s; };
const isIdValue = (v) => (typeof v === "string" && ID_VALUE.test(v)) || (Array.isArray(v) && v.length > 0 && v.every((x) => typeof x === "string" && ID_VALUE.test(x)));
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const CHANNEL = { typed_yes: "your typed yes", voice_yes: "your spoken yes", click: "this click" };
export const CUT = "... (cut short; see the Approvals page)";
/** An action's preview within 300 characters; a cut one says so. */
export function clipPreview(v) {
  const s = String(v === undefined || v === null ? "" : v);
  return s.length > 300 ? s.slice(0, 300 - CUT.length) + CUT : s;
}
export const WILL_DO = "If you approve, Jarvis will do this:";
export const HEALTH_HIDDEN = "Health details are not shown on this card. They are in the read-back above.";

function daybookLines(args) {
  const out = [];
  const n = Array.isArray(args.entry_ids) ? args.entry_ids.length : 0;
  const fixes = Array.isArray(args.corrections) ? args.corrections.length : 0;
  if (n) out.push(`${plural(n, "entry", "entries")} from the read-back above`);
  if (fixes) out.push(`${plural(fixes, "correction", "corrections")} to earlier entries`);
  if (typeof args.channel === "string" && CHANNEL[args.channel]) out.push(`Confirmed by ${CHANNEL[args.channel]}`);
  return out;
}

/** Lines for the card's "what will happen" box. Never HTML; at most 12 lines. */
export function approvalLines(tool, args) {
  const a = args && typeof args === "object" && !Array.isArray(args) ? args : {};
  const keys = Object.keys(a);
  if (keys.length === 1 && keys[0] === "sha256") return [HEALTH_HIDDEN]; // health arguments are stored only as a hash
  if (typeof tool === "string" && /^daybook\.log(?:_health)?$/.test(tool)) {
    const lines = daybookLines(a);
    if (lines.length) return lines;
  }
  const out = [];
  for (const [k, v] of Object.entries(a)) {
    if (v === null || v === undefined || v === "" || (Array.isArray(v) && v.length === 0)) continue;
    if (ID_KEY.test(k) || isIdValue(v)) continue; // a reference number: approvalLeftOut lists it
    out.push(`${clip(k, 60).replace(/_/g, " ")}: ${whole(typeof v === "string" ? v : JSON.stringify(v))}`);
  }
  if (out.length <= 12) return out;
  return [...out.slice(0, 11), `${out.length - 11} more fields are not shown here. See the Approvals page before you approve.`];
}

const isEmpty = (v) => v === null || v === undefined || v === "" || (Array.isArray(v) && v.length === 0);
const asText = (v) => (typeof v === "string" ? v : JSON.stringify(v));

/** What approvalLines leaves out but a person must know before approving: reference numbers (which deal, which task),
 *  any other value that looks like a UUID or a hash (a note's text can), and arguments past its line limit. Only the
 *  life log's batch and entry ids and the health hash stay out. */
export function approvalLeftOut(args) {
  const a = args && typeof args === "object" && !Array.isArray(args) ? args : {};
  const used = Object.entries(a).filter(([, v]) => !isEmpty(v));
  const out = [];
  for (const [k, v] of used) {
    if (QUIET_ID.test(k) && isIdValue(v)) continue;
    const name = clip(k, 60).replace(/_/g, " ");
    if (ID_KEY.test(k)) out.push(`${name.replace(/ id$/i, "")} number: ${whole(asText(v))}`);
    else if (isIdValue(v)) out.push(`${name}: ${whole(asText(v))}`);
  }
  if (used.filter(([k, v]) => !ID_KEY.test(k) && !isIdValue(v)).length > 12) out.push("More details are on the Approvals page.");
  return out;
}

export const INCOMPLETE = "This card cannot show every detail. Approve it on the Approvals page.";

/** True when the card cannot show every argument whole (too many, one that is cut, or none received): its Approve button
 *  must then stay off. */
export function approvalIncomplete(tool, args) {
  if (!args || typeof args !== "object" || Array.isArray(args)) return true;
  if (typeof tool === "string" && /^daybook\.log(?:_health)?$/.test(tool) && daybookLines(args).length) return false; // the read-back shows it
  const used = Object.entries(args).filter(([k, v]) => !isEmpty(v) && !(QUIET_ID.test(k) && isIdValue(v)));
  return used.filter(([k, v]) => !ID_KEY.test(k) && !isIdValue(v)).length > 12 || used.some(([k, v]) => k.length > 60 || asText(v).length > MAX_VALUE);
}

/** null while the approval is still open; otherwise {state, head, text} for the card. `state` is the card's
 *  data-state: done (green), failed, rejected (grey). */
export function approvalOutcome(status, summary) {
  const sum = clip(typeof summary === "string" ? summary : "", 200).trim();
  switch (status) {
    case "proposed": return null;
    case "approved": case "running": return { state: "done", head: "Approved", text: "Approved. Working on it." };
    case "succeeded": return { state: "done", head: "Approved", text: ("Approved. " + sum).trim() };
    case "failed": return { state: "failed", head: "Approved, but it did not work", text: ("Approved, but it did not work. " + sum).trim() };
    case "rejected": return { state: "rejected", head: "Rejected", text: "Rejected. Nothing was done." };
    case "expired": return { state: "rejected", head: "Expired", text: "Expired before you answered. Nothing was done." };
    case "undone": return { state: "rejected", head: "Undone", text: "Approved, then undone." };
    default: return { state: "rejected", head: "Closed", text: "Closed. Nothing was done." };
  }
}

/** One approval from GET /api/v1/conversations/<id>/approvals, cleaned; null when it is not usable. */
export function cleanApproval(a) {
  if (!a || typeof a.id !== "string" || !a.id || a.id.length > 64 || typeof a.tool !== "string" || typeof a.status !== "string") return null;
  const t = Number(a.created_utc);
  return { id: a.id, tool: clip(a.tool, 80), preview: clipPreview(a.preview), tier: clip(a.tier || "confirm", 20), status: clip(a.status, 20),
    summary: clip(a.summary, 300), created_utc: Number.isFinite(t) ? t : 0 };
}

/** Where earlier approvals go in a reloaded conversation. `rows` are the shown messages ({role, created_utc}), oldest
 *  first. An approval belongs to the reply that closed its turn: the first assistant row at or after its time.
 *  Returns {byRow: Map(rowIndex -> approvals), tail: approvals after the last reply}. Approvals older than the first
 *  shown message are left out (their messages are not on the page). */
export function attachApprovals(rows, approvals) {
  const byRow = new Map();
  const tail = [];
  const list = (Array.isArray(approvals) ? approvals : []).map(cleanApproval).filter(Boolean).sort((x, y) => x.created_utc - y.created_utc);
  const msgs = Array.isArray(rows) ? rows : [];
  const first = msgs.length ? Number(msgs[0].created_utc) || 0 : 0;
  for (const a of list) {
    if (msgs.length && a.created_utc < first) continue;
    const i = msgs.findIndex((m) => m && m.role === "assistant" && (Number(m.created_utc) || 0) >= a.created_utc);
    if (i < 0) tail.push(a);
    else byRow.set(i, [...(byRow.get(i) || []), a]);
  }
  return { byRow, tail };
}
