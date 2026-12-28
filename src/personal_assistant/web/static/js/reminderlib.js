// pure helpers for the fired-reminder toast. No DOM, no network: tested with node.

const isId = (v) => Number.isInteger(v) && v > 0;

// One firing of one reminder: a snooze keeps the instance and moves its due time, and the Planner's clock may give a
// reminder its instance after it was shown, so the key is the reminder and the due time.
export function firedKey(item) {
  return `${isId(item.reminder_id) ? "r" + item.reminder_id : "i" + item.instance_id}:${item.due_utc}`;
}

// Items from GET /api/v1/reminders/fired that were not shown yet (by firedKey), oldest first.
export function newlyFired(items, shown) {
  const seen = shown instanceof Set ? shown : new Set(shown || []);
  return (Array.isArray(items) ? items : [])
    .filter((i) => i && (isId(i.instance_id) || isId(i.reminder_id)) && !seen.has(firedKey(i)))
    .sort((a, b) => a.due_utc - b.due_utc || (a.instance_id ?? 0) - (b.instance_id ?? 0));
}

// The toast text: the title as plain text (never HTML) plus the local due time.
export function toastText(item) {
  const title = String(item?.title ?? "").replace(/\s+/g, " ").trim().slice(0, 120) || "A reminder";
  const at = String(item?.due_local ?? "").slice(11, 16);
  return at ? `Reminder: ${title} (${at})` : `Reminder: ${title}`;
}

// The two actions, as API calls (path and JSON body).
export function actionCall(kind, item) {
  // no instance: the Planner's clock has not picked it up, so it is answered by its reminder id
  const id = isId(item?.instance_id) ? item.instance_id : isId(item?.reminder_id) ? `unpicked/${item.reminder_id}` : null;
  if (id === null) return null;
  if (kind === "done") return { path: `/api/v1/reminders/${id}/done`, body: {} };
  if (kind === "snooze") return { path: `/api/v1/reminders/${id}/snooze`, body: { option: "10m" } };
  return null;
}
