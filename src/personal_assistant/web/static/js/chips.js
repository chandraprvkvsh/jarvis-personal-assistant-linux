// Quick-action chips and suggested prompts, derived from the tracker data (the ops board). Pure functions.

export function deriveChips(tracker, status) {
  const chips = [];
  const t = tracker || {};
  const pending = (status?.pending || []).length;
  if (pending) chips.push({ label: `Review ${pending} approval${pending > 1 ? "s" : ""}`, href: "/approvals", icon: "approvals" });
  const tasks = (t.timeline || []).filter((r) => r.kind === "task");
  if (tasks.length) chips.push({ label: `Plan my day (${tasks.length} task${tasks.length > 1 ? "s" : ""})`, prompt: "Plan my day from my tasks and time blocks.", icon: "ops" });
  else chips.push({ label: "What is on today?", prompt: "What's on today", icon: "ops" });
  const behind = (t.pace || []).filter((p) => String(p.pace || "").toLowerCase().includes("behind"));
  for (const p of behind.slice(0, 1)) chips.push({ label: `${p.key} is behind: ${p.done}/${p.target}`, prompt: `Why is ${p.key} behind pace this week and what is the smallest catch-up?`, icon: "target" });
  const due = (t.pipeline?.facts || []).find((f) => /follow/i.test(f.label));
  if (due) chips.push({ label: `${due.label}: ${due.value}`, prompt: "Which follow-ups are due and who should I contact first?", icon: "data" });
  if (t.fellowship && typeof t.fellowship.days === "number") chips.push({ label: `${t.fellowship.days} days to ${t.fellowship.label}`, prompt: "How many days to Fellowship?", icon: "calendar" });
  return chips.slice(0, 5);
}

export const SUGGESTED = [
  { title: "Plan my day", text: "Plan my day from my tasks and time blocks.", icon: "ops" },
  { title: "Add a task", text: "/task ", icon: "check-square", fill: true },
  { title: "Log a distraction", text: "/log 20 youtube", icon: "clock", fill: true },
  { title: "Ask my notes", text: "/ask-notes ", icon: "search", fill: true },
];
