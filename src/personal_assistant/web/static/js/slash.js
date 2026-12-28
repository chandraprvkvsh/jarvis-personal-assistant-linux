// Slash commands for the chat box. Pure functions (no DOM) so they can be unit-tested with node.
// Each command turns what you typed into a plain sentence the assistant's instant path understands, so it runs
// without the model and under the same approval rules as anything else.

export const COMMANDS = [
  { name: "/task", args: "<title> [for tomorrow]", help: "Add a task in Momentum" },
  { name: "/log", args: "<minutes> <what>", help: "Log minutes of distraction, or: /log gym 30" },
  { name: "/note", args: "<text>", help: "Keep a short note" },
  { name: "/remember", args: "<fact>", help: "Remember a fact or preference" },
  { name: "/ask-notes", args: "<question>", help: "Search your notes and answer from them" },
];

export function matching(text) {
  const t = String(text || "");
  if (!t.startsWith("/") || /\s/.test(t)) return [];
  const head = t.toLowerCase();
  return COMMANDS.filter((c) => c.name.startsWith(head));
}

/** {ok:true, send} or {ok:false, error} or {ok:null} when the text is not a slash command. */
export function translate(text) {
  const raw = String(text || "").trim();
  if (!raw.startsWith("/")) return { ok: null };
  const m = /^\/([a-z-]+)\s*([\s\S]*)$/i.exec(raw);
  if (!m) return { ok: false, error: "Type a command such as /task or /log." };
  const name = m[1].toLowerCase();
  const rest = m[2].trim();
  const need = (what) => ({ ok: false, error: `Add ${what} after /${name}.` });
  switch (name) {
    case "task":
      return rest ? { ok: true, send: "add task " + rest } : need("a title");
    case "note":
    case "remember":
      return rest ? { ok: true, send: "remember: " + rest } : need("the text to keep");
    case "ask-notes":
    case "asknotes":
      return rest ? { ok: true, send: "Search my notes and answer from them: " + rest } : need("your question");
    case "log": {
      const gym = /^(gym|girlfriend)\s+(\d{1,4})\s*(?:min|mins|minutes|m)?$/i.exec(rest);
      if (gym) return { ok: true, send: `${gym[1].toLowerCase()} ${gym[2]} min` };
      const lg = /^(\d{1,3})\s*(?:min|mins|minutes|m)?\s+(?:of\s+|on\s+)?([A-Za-z][\w ]{0,39})$/i.exec(rest);
      if (lg) return { ok: true, send: `log ${lg[1]} min of ${lg[2].trim()}` };
      return { ok: false, error: "Use /log 20 youtube, or /log gym 30." };
    }
    default:
      return { ok: false, error: `Unknown command /${name}. Try /task, /log, /note, /remember or /ask-notes.` };
  }
}
