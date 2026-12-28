// Small, safe markdown parser. It turns text into a plain-object tree (no HTML anywhere), and mdview.js turns that
// tree into DOM nodes with createElement/textContent. Raw HTML in the input is just text. Links are kept only when
// their scheme is http or https. There is no image, no iframe, no script, no style, no event attribute, no way to
// express any of them: the tree has a fixed list of node types.
//
// Block nodes:  heading, paragraph, code, list, quote, hr, table
// Inline nodes: text, code, strong, em, del, link, br, cite (a source number)
// This file has no imports and no DOM access so it can be unit-tested with node.

export const MAX_INPUT = 200000;
const MAX_DEPTH = 6;

export function safeHref(raw) {
  const url = String(raw || "").trim();
  if (!url || url.length > 2000) return null;
  // Scheme check on the raw text first: anything with a colon before a slash must be http or https.
  if (/[\u0000-\u001f\u007f\s]/.test(url)) return null;
  if (!/^https?:\/\/[^\s/?#]+/i.test(url)) return null;
  try {
    const u = new URL(url);
    if (u.protocol !== "http:" && u.protocol !== "https:") return null;
    return u.href;
  } catch { return null; }
}

// ---------------------------------------------------------------- inline
const PATTERNS = [
  ["code", /(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/],
  ["link", /\[([^\]\n]{1,300})\]\(\s*<?((?:\([^()\s<>]{0,300}\)|[^)\s>]){1,2000})>?(?:\s+"[^"\n]*")?\s*\)/],
  ["strong", /\*\*(?=\S)([\s\S]+?)(?<=\S)\*\*|__(?=\S)([\s\S]+?)(?<=\S)__/],
  ["del", /~~(?=\S)([\s\S]+?)(?<=\S)~~/],
  ["em", /\*(?=[^\s*])([\s\S]+?)(?<=[^\s*])\*(?!\*)|(?<![A-Za-z0-9_])_(?=[^\s_])([\s\S]+?)(?<=[^\s_])_(?![A-Za-z0-9_])/],
  ["autolink", /https?:\/\/[^\s<>"'`]+[^\s<>"'`.,;:!?)\]]/],
  // the advice answers mark what a sentence is based on as "[c5]" or "[c1, c2]" (an item of "what I used").
  // On screen that is a small source number, never the raw tag.
  ["cite", /\[\s*c\d{1,3}(?:\s*[,;\/]\s*c\d{1,3}){0,7}\s*\]/i],
];

export function parseInline(text, depth = 0) {
  const out = [];
  let rest = String(text);
  const pushText = (t) => {
    if (!t) return;
    const parts = t.split("\n");
    parts.forEach((p, i) => {
      if (i > 0) out.push({ type: "br" });
      if (p) out.push({ type: "text", text: p });
    });
  };
  while (rest) {
    let best = null;
    for (const [kind, re] of PATTERNS) {
      if (depth >= 3 && kind !== "code" && kind !== "autolink") continue;
      const m = re.exec(rest);
      if (m && (best === null || m.index < best.m.index)) best = { kind, m };
    }
    if (!best) { pushText(rest); break; }
    const { kind, m } = best;
    pushText(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    if (kind === "cite") {
      const last = out[out.length - 1];
      if (last && last.type === "text") last.text = last.text.replace(/[ \t]+$/, ""); // "tomorrow [c5]." -> "tomorrow⁵."
      out.push({ type: "cite", ids: (m[0].match(/\d+/g) || []).map(Number) });
    } else if (kind === "code") out.push({ type: "code", text: m[2].replace(/^ (.*) $/s, "$1") });
    else if (kind === "link") {
      const href = safeHref(m[2]);
      if (href) out.push({ type: "link", href, children: parseInline(m[1], depth + 1) });
      else out.push({ type: "text", text: m[1] }); // unsafe scheme: keep the label, drop the link
    } else if (kind === "autolink") {
      const href = safeHref(m[0]);
      if (href) out.push({ type: "link", href, children: [{ type: "text", text: m[0] }] });
      else out.push({ type: "text", text: m[0] });
    } else {
      const inner = m[1] ?? m[2];
      out.push({ type: kind, children: parseInline(inner, depth + 1) });
    }
  }
  return out;
}

// ---------------------------------------------------------------- blocks
const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)[^\n]*$/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$/;
const HR = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE = /^ {0,3}>[ \t]?(.*)$/;
const LIST = /^( *)([-*+]|\d{1,9}[.)])[ \t]+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/;

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split("|").map((c) => c.trim());
}

function startsBlock(line, next) {
  return FENCE.test(line) || HEADING.test(line) || HR.test(line) || QUOTE.test(line) || LIST.test(line)
    || (line.includes("|") && next !== undefined && TABLE_SEP.test(next) && next.includes("-"));
}

export function parseBlocks(lines, depth = 0) {
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (depth >= MAX_DEPTH) { blocks.push({ type: "paragraph", children: parseInline(lines.slice(i).join("\n").trim()) }); break; }
    let m = FENCE.exec(line);
    if (m) {
      const fence = m[1];
      const body = [];
      i++;
      while (i < lines.length && !(lines[i].trim().startsWith(fence[0].repeat(fence.length)) && lines[i].trim().replace(new RegExp("^\\" + fence[0] + "+"), "").trim() === "")) { body.push(lines[i]); i++; }
      i++; // closing fence (or end of input while streaming)
      blocks.push({ type: "code", lang: m[2].slice(0, 20), text: body.join("\n") });
      continue;
    }
    m = HEADING.exec(line);
    if (m) { blocks.push({ type: "heading", level: m[1].length, children: parseInline(m[2]) }); i++; continue; }
    if (HR.test(line)) { blocks.push({ type: "hr" }); i++; continue; }
    if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && QUOTE.test(lines[i])) { body.push(QUOTE.exec(lines[i])[1]); i++; }
      blocks.push({ type: "quote", children: parseBlocks(body, depth + 1) });
      continue;
    }
    m = LIST.exec(line);
    if (m) {
      const base = m[1].length;
      const ordered = /\d/.test(m[2]);
      const items = [];
      while (i < lines.length) {
        const lm = LIST.exec(lines[i]);
        if (!lm || lm[1].length !== base || /\d/.test(lm[2]) !== ordered) break;
        const width = lm[1].length + lm[2].length + 1;
        const body = [lm[3]];
        i++;
        while (i < lines.length) {
          const l = lines[i];
          if (!l.trim()) {
            // a blank line stays in the item only when the next non-blank line is indented under it
            let j = i + 1;
            while (j < lines.length && !lines[j].trim()) j++;
            if (j < lines.length && /^ +/.test(lines[j]) && lines[j].search(/\S/) > base) { body.push(""); i++; continue; }
            break;
          }
          const ind = l.search(/\S/);
          if (ind > base) { body.push(l.slice(Math.min(ind, width))); i++; continue; }
          if (LIST.test(l) || startsBlock(l, lines[i + 1])) break;
          body.push(l.trim()); i++; // lazy continuation
        }
        items.push({ children: parseBlocks(body, depth + 1) });
        while (i < lines.length && !lines[i].trim() && LIST.test(lines[i + 1] || "") && LIST.exec(lines[i + 1])[1].length === base) i++;
      }
      const start = ordered ? parseInt(m[2], 10) : null;
      blocks.push({ type: "list", ordered, start, items });
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      const head = splitRow(line).map((c) => parseInline(c));
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) { rows.push(splitRow(lines[i]).map((c) => parseInline(c))); i++; }
      blocks.push({ type: "table", head, rows });
      continue;
    }
    const para = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !startsBlock(lines[i], lines[i + 1])) { para.push(lines[i]); i++; }
    blocks.push({ type: "paragraph", children: parseInline(para.join("\n").trim()) });
  }
  return blocks;
}

export function parseMarkdown(text) {
  let src = String(text ?? "");
  if (src.length > MAX_INPUT) src = src.slice(0, MAX_INPUT);
  return parseBlocks(src.replace(/\r\n?/g, "\n").split("\n"));
}

/** Plain text of a tree (for copy buttons, screen-reader announcements and tests). */
export function plainText(nodes) {
  let out = "";
  for (const n of nodes) {
    if (n.type === "text" || n.type === "code") out += n.text;
    else if (n.type === "br") out += "\n";
    else if (n.children) out += plainText(n.children) + (n.type === "paragraph" || n.type === "heading" ? "\n" : "");
    else if (n.items) out += n.items.map((it) => plainText(it.children)).join("\n") + "\n";
  }
  return out;
}

/** Every node type and link in a tree, for tests: the sanitiser guarantee in one place. */
export function audit(nodes, found = { types: new Set(), hrefs: [] }) {
  for (const n of nodes) {
    found.types.add(n.type);
    if (n.type === "link") found.hrefs.push(n.href);
    if (n.children) audit(n.children, found);
    if (n.items) n.items.forEach((it) => audit(it.children, found));
    if (n.head) { n.head.forEach((c) => audit(c, found)); n.rows.forEach((r) => r.forEach((c) => audit(c, found))); }
  }
  return found;
}
