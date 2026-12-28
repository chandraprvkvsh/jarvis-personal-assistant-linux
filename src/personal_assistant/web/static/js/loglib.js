// Pure helpers for the Log page (no DOM), tested with node --test.
export const APPS = { planner_balance: "Planner", focus_shield: "Focus Shield", vitalis: "Vitalis", business_hub: "Business Hub" };

/** [[day, entries], ...], newest day first. */
export function byDay(entries) {
  const days = new Map();
  for (const e of entries) { if (!days.has(e.date)) days.set(e.date, []); days.get(e.date).push(e); }
  return [...days].sort((a, b) => (a[0] < b[0] ? 1 : -1));
}

/** Everything on the page that one undo would remove. */
export function savedWith(entries, batchId) { return entries.filter((e) => e.batch_id === batchId); }

function names(copies, state) {
  return [...new Set((copies || []).filter((c) => c.state === state).map((c) => APPS[c.app] || c.app))].join(", ");
}

/** What an undo did, naming each app that still holds a copy. */
export function undoMessage(r) {
  const n = r.undone;
  let msg = `Undone: ${n} ${n === 1 ? "entry" : "entries"}.`;
  const left = names(r.copies, "left"), waiting = names(r.copies, "waiting");
  if (left) msg += ` Still in ${left}: remove it there.`;
  if (waiting) msg += ` Not yet removed from ${waiting}: it is tried again with your next log.`;
  return msg;
}
