// Feeds a JSON list of real ChatEvents (dumped by pydantic in test_console_.py) through the page's reducer and prints the result.
import { readFileSync } from "node:fs";
import { newTurn, applyEvent } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";
const events = JSON.parse(readFileSync(process.argv[2], "utf8"));
const t = newTurn();
for (const ev of events) applyEvent(t, ev);
console.log(JSON.stringify({
  text: t.text, sentences: t.sentences, status: t.status, error: t.error, retryable: t.retryable, crisis: t.crisis, done: t.done, messageId: t.messageId,
  chips: [...t.chips.values()].map((c) => ({ state: c.state, label: c.label, text: c.text, link: c.link })),
  approvals: t.approvals.map((a) => ({ tool: a.tool, preview: a.preview, lines: a.lines })),
}));
