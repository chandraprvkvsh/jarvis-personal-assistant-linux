// Turns the tree from md.js into DOM nodes. Only createElement and textContent are used: there is no innerHTML and
// no way for the input to add an attribute other than the validated href of a link.
import { el, icon, toast } from "/static/js/common.js";
import { parseMarkdown } from "/static/js/md.js";

function inline(nodes, parent) {
  for (const n of nodes) {
    switch (n.type) {
      case "text": parent.append(document.createTextNode(n.text)); break;
      case "br": parent.append(document.createElement("br")); break;
      case "code": parent.append(el("code", { class: "md-code", text: n.text })); break;
      case "strong": { const e = document.createElement("strong"); inline(n.children, e); parent.append(e); break; }
      case "em": { const e = document.createElement("em"); inline(n.children, e); parent.append(e); break; }
      case "del": { const e = document.createElement("del"); inline(n.children, e); parent.append(e); break; }
      case "link": {
        const a = document.createElement("a");
        a.setAttribute("href", n.href);
        a.setAttribute("rel", "noopener noreferrer");
        a.setAttribute("target", "_blank");
        inline(n.children, a);
        parent.append(a);
        break;
      }
      case "cite": { // "[c5]" is shown as a small source number
        const ids = n.ids.join(", ");
        const sup = el("sup", { class: "md-cite", text: ids });
        sup.setAttribute("title", "Source " + ids + " of what this answer used");
        sup.setAttribute("aria-label", "source " + ids);
        parent.append(sup);
        break;
      }
      default: break; // an unknown node type renders nothing
    }
  }
}

export async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    const label = button.querySelector(".copy-label");
    if (label) { label.textContent = "Copied"; setTimeout(() => { label.textContent = "Copy"; }, 1500); }
    toast("Copied to the clipboard.", { kind: "ok", ms: 1500 });
  } catch { toast("Your browser did not allow copying.", { kind: "warn" }); }
}

function codeBlock(n) {
  const wrap = el("div", { class: "code-block" });
  const head = el("div", { class: "code-head" });
  head.append(el("span", { class: "code-lang", text: n.lang || "code" }));
  const btn = el("button", { class: "btn btn-quiet btn-sm", type: "button", "aria-label": "Copy code" });
  btn.append(icon("copy"), el("span", { class: "copy-label", text: "Copy" }));
  btn.addEventListener("click", () => copyText(n.text, btn));
  head.append(btn);
  const pre = el("pre", { class: "code", tabindex: "0" });
  pre.append(el("code", { text: n.text }));
  wrap.append(head, pre);
  return wrap;
}

function blocks(nodes, parent) {
  for (const n of nodes) {
    switch (n.type) {
      case "paragraph": { const p = document.createElement("p"); inline(n.children, p); parent.append(p); break; }
      case "heading": { const h = document.createElement("h" + Math.min(6, n.level + 2)); h.className = "md-h"; inline(n.children, h); parent.append(h); break; }
      case "code": parent.append(codeBlock(n)); break;
      case "hr": parent.append(document.createElement("hr")); break;
      case "quote": { const q = document.createElement("blockquote"); blocks(n.children, q); parent.append(q); break; }
      case "list": {
        const l = document.createElement(n.ordered ? "ol" : "ul");
        if (n.ordered && n.start && n.start !== 1) l.setAttribute("start", String(n.start));
        for (const item of n.items) { const li = document.createElement("li"); blocks(item.children, li); l.append(li); }
        parent.append(l);
        break;
      }
      case "table": {
        const wrap = el("div", { class: "table-wrap" });
        const t = el("table", { class: "table" });
        const tr = document.createElement("tr");
        n.head.forEach((c) => { const th = document.createElement("th"); th.setAttribute("scope", "col"); inline(c, th); tr.append(th); });
        t.append(el("thead", {}, tr));
        const body = document.createElement("tbody");
        n.rows.forEach((r) => { const row = document.createElement("tr"); r.forEach((c) => { const td = document.createElement("td"); inline(c, td); row.append(td); }); body.append(row); });
        t.append(body);
        wrap.append(t);
        parent.append(wrap);
        break;
      }
      default: break;
    }
  }
}

/** Render markdown text into `target` (replacing its children). Returns the plain source for copy buttons. */
export function renderInto(target, text) {
  const frag = document.createDocumentFragment();
  blocks(parseMarkdown(text), frag);
  target.replaceChildren(frag);
}
