// Pure helpers for the routine builder (no DOM, unit-tested with node): plain-language descriptions, building the
// trigger/action the API wants from form values, and the "dry run" explanation. Nothing here changes any data.

export const DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
const DAY_NAMES = { mon: "Monday", tue: "Tuesday", wed: "Wednesday", thu: "Thursday", fri: "Friday", sat: "Saturday", sun: "Sunday" };
export const EVENTS = [
  ["briefing_generated", "After the daily briefing is made"],
  ["action_succeeded", "After an action succeeds"],
  ["approval_proposed", "When something is waiting for my approval"],
];

export function describeDays(days) {
  const d = (days || []).filter((x) => DAYS.includes(x));
  if (!d.length || d.length === 7) return "every day";
  if (d.length === 5 && ["mon", "tue", "wed", "thu", "fri"].every((x) => d.includes(x))) return "on weekdays";
  if (d.length === 2 && d.includes("sat") && d.includes("sun")) return "on weekends";
  return "on " + DAYS.filter((x) => d.includes(x)).map((x) => DAY_NAMES[x]).join(", ");
}

export function describeTrigger(t) {
  const spec = t?.spec || {};
  if (t?.kind === "event") {
    const label = (EVENTS.find((e) => e[0] === spec.event) || [null, String(spec.event || "an event")])[1];
    return label + (spec.tool ? ` (${spec.tool})` : "");
  }
  if (spec.every_minutes) return `Every ${spec.every_minutes} minutes`;
  return `At ${spec.at || "?"} ${describeDays(spec.days)}`;
}

export function describeAction(action, tools) {
  const tool = (tools || []).find((x) => x.name === action?.tool);
  const args = Object.entries(action?.args || {}).map(([k, v]) => `${k} ${typeof v === "string" ? '"' + v + '"' : v}`).join(", ");
  return (tool ? tool.description.replace(/\.$/, "") : action?.tool || "?") + (args ? ` (${args})` : "") + (action?.notify ? ", then notify me" : "");
}

/** form: {kind:"clock"|"interval"|"event", at, days[], every, event, eventTool, tool, args:{}, notify, name} -> API body (disabled by default). */
export function buildRoutine(form) {
  const name = String(form.name || "").trim();
  if (!name) return { ok: false, error: "Give the routine a name." };
  if (!form.tool) return { ok: false, error: "Choose what it should do." };
  let trigger;
  if (form.kind === "clock") {
    if (!/^\d{1,2}:\d{2}$/.test(form.at || "")) return { ok: false, error: "Pick a time of day." };
    const days = (form.days || []).filter((d) => DAYS.includes(d));
    trigger = { kind: "time", spec: days.length && days.length < 7 ? { at: form.at, days } : { at: form.at } };
  } else if (form.kind === "interval") {
    const n = parseInt(form.every, 10);
    if (!(n >= 15 && n <= 1440)) return { ok: false, error: "Repeat every 15 to 1440 minutes." };
    trigger = { kind: "time", spec: { every_minutes: n } };
  } else {
    if (!EVENTS.some((e) => e[0] === form.event)) return { ok: false, error: "Choose an event." };
    trigger = { kind: "event", spec: form.event === "action_succeeded" && form.eventTool ? { event: form.event, tool: form.eventTool } : { event: form.event } };
  }
  const args = {};
  for (const [k, v] of Object.entries(form.args || {})) if (v !== "" && v !== null && v !== undefined) args[k] = v;
  return { ok: true, body: { name, trigger, action: { tool: form.tool, args, notify: !!form.notify }, enabled: false } };
}

/** Convert a text field value to the type of the tool argument, or return {error}. */
export function coerce(field, raw) {
  if (raw === "" || raw === undefined) return field.required ? { error: field.name + " is required" } : { value: "" };
  if (field.type === "integer" || field.type === "number") {
    const n = Number(raw);
    if (!Number.isFinite(n) || (field.type === "integer" && !Number.isInteger(n))) return { error: field.name + " must be a number" };
    if (field.minimum !== undefined && n < field.minimum) return { error: `${field.name} must be at least ${field.minimum}` };
    if (field.maximum !== undefined && n > field.maximum) return { error: `${field.name} must be at most ${field.maximum}` };
    return { value: n };
  }
  if (field.type === "boolean") return { value: raw === true || raw === "true" || raw === "on" };
  return { value: String(raw) };
}

/** What would happen if this routine ran now. Reading the tool tier is enough: this never calls the backend. */
export function dryRun(routine, tool, { killOn = false, enabled = null } = {}) {
  const lines = [];
  lines.push("When: " + describeTrigger(routine.trigger) + ".");
  if (!tool) { lines.push("It would be refused: that tool is not allowed in routines."); return lines; }
  if (killOn) lines.push("The kill switch is ON, so every routine is skipped until you turn it off.");
  if ((enabled ?? routine.enabled) === false) lines.push("It is switched off, so it will not run by itself. Run now still works.");
  lines.push(`What: ${describeAction(routine.action, [tool])}.`);
  if (tool.tier === "read") lines.push("This only reads data. Nothing is changed.");
  else lines.push("This makes a change, so it waits on the Approvals page each time. Nothing is changed until you approve it.");
  if (routine.action?.notify) lines.push("A desktop notification with the result is sent.");
  lines.push("Limits: at most one run a minute, 48 a day for this routine, and routines never trigger other routines.");
  return lines;
}
