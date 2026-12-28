// Shared helpers for the page scripts. Plain ES module, no build step, no inline code.
// Nothing here ever assigns HTML strings: nodes are built with createElement/textContent only.

export function csrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  return meta ? meta.content : "";
}

export function isFake() { return document.body?.dataset.fake === "1"; }

/** JSON request to the app. Adds the CSRF header; never throws: returns {ok, status, data}. A success whose body is not
 * readable JSON (cut off by the timeout, or an HTML page) is not ok; 204 and 205 have no body and stay ok with data null. */
export async function api(url, { method = "GET", body, timeout = 15000 } = {}) {
  const headers = { Accept: "application/json" };
  const init = { method, headers, credentials: "same-origin" };
  if (method !== "GET") headers["X-CSRF-Token"] = csrfToken();
  if (body !== undefined) { headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
  const ctl = new AbortController();
  init.signal = ctl.signal;
  const timer = setTimeout(() => ctl.abort(), timeout);
  try {
    const resp = await fetch(url, init);
    if (resp.status === 401 && !window.__paSignedOut) { // the session ended (an assistant restart): one page-wide notice, not one per poll
      window.__paSignedOut = true;
      window.dispatchEvent(new Event("pa:signed-out"));
    }
    let data = null, readable = true;
    try { data = await resp.json(); } catch { readable = resp.status === 204 || resp.status === 205; }
    return { ok: resp.ok && readable, status: resp.status, data };
  } catch {
    return { ok: false, status: 0, data: null };
  } finally {
    clearTimeout(timer);
  }
}

/** Same as api() but in fake mode a 404 falls back to the web-local fixture of the same name. */
export async function apiOrFixture(url, fixture, opts = {}) {
  const res = await api(url, opts);
  if (res.status === 404 && isFake() && fixture) return api("/ui/fixtures/" + fixture, opts);
  return res;
}

/** Request to /api/v1<path>. In `pa serve --fake`, a 404 or 501 falls back to the same path under /ui/fixtures,
 * or goes there first when `fixture: true` (for endpoints whose fake-mode answer is an empty stub). */
export async function apiX(path, opts = {}) {
  const { fixture, ...rest } = opts;
  if (fixture && isFake()) return api("/ui/fixtures" + path, rest);
  const res = await api("/api/v1" + path, rest);
  if (isFake() && (res.status === 404 || res.status === 501)) return api("/ui/fixtures" + path, rest);
  return res;
}

export async function postForm(url) {
  const resp = await fetch(url, { method: "POST", headers: { "X-CSRF-Token": csrfToken(), Accept: "application/json" }, credentials: "same-origin" });
  let body = null;
  try { body = await resp.json(); } catch { body = null; }
  return { ok: resp.ok, status: resp.status, body };
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children) if (child !== null && child !== undefined) node.append(child);
  return node;
}

/** the line of a memory.forget card that says what will be forgotten (passwords masked by the server). Shown on the
 * card only: never announced or read out. Null for every other tool.*/
export function forgetLine(action) {
  if (action.tool !== "memory.forget") return null;
  const line = el("p", { "aria-live": "off", text: "Loading what will be forgotten..." });
  api("/api/v1/approvals/" + encodeURIComponent(action.id) + "/forgets").then((res) => {
    if (!res.ok) line.textContent = "Could not load what will be forgotten. Check the Memory page before you approve.";
    else if (typeof res.data?.text === "string") line.textContent = res.data.text;
    else line.remove(); // the line above already quotes it
  });
  return line;
}

const SVG_NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    if (key === "text") node.textContent = value; else node.setAttribute(key, String(value));
  }
  for (const child of children) if (child) node.append(child);
  return node;
}

/** An icon from the sprite (static/icons.svg). */
export function icon(name, cls = "") {
  const node = svg("svg", { class: "icon" + (cls ? " " + cls : ""), "aria-hidden": "true", focusable: "false" });
  node.append(svg("use", { href: "/static/icons.svg#i-" + name }));
  return node;
}

export function iconButton(name, label, onClick, cls = "btn btn-quiet btn-icon btn-sm") {
  const b = el("button", { class: cls, type: "button", "aria-label": label, title: label });
  b.append(icon(name));
  if (onClick) b.addEventListener("click", onClick);
  return b;
}

export function store(key, value) {
  try {
    if (value === undefined) { const raw = localStorage.getItem(key); return raw === null ? null : JSON.parse(raw); }
    if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, JSON.stringify(value));
  } catch { /* private mode or storage disabled */ }
  return value === undefined ? null : value;
}

export function debounce(fn, ms = 200) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

export function ago(utc) {
  if (!utc) return "never";
  const s = Math.max(0, Math.round(Date.now() / 1000 - utc));
  if (s < 90) return "just now";
  if (s < 5400) return Math.round(s / 60) + " min ago";
  if (s < 172800) return Math.round(s / 3600) + " h ago";
  return Math.round(s / 86400) + " days ago";
}

/** Only http(s) links, to this machine or anywhere: javascript:, data: and the rest are refused. */
export function safeUrl(url) {
  try {
    const u = new URL(String(url), location.origin);
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
  } catch { return null; }
}

/** Link to the page of an app: same-origin paths stay in this app, other http(s) opens with noopener. */
export function linkEl(url, text, cls = "") {
  const safe = safeUrl(url);
  if (!safe) return el("span", { class: cls, text });
  const a = el("a", { href: safe, class: cls, text });
  if (new URL(safe).origin !== location.origin) { a.rel = "noopener noreferrer"; a.target = "_blank"; }
  return a;
}

// ---- toasts: one polite live region; an optional action button (for Undo)
export function toast(message, { kind = "info", action = null, ms = 6000 } = {}) {
  const host = document.getElementById("toasts");
  if (!host) return { close() {} };
  const node = el("div", { class: "toast", "data-kind": kind });
  node.append(el("span", { class: "grow", text: message }));
  const close = () => node.remove();
  if (action) {
    const b = el("button", { class: "btn btn-sm", type: "button", text: action.label });
    b.addEventListener("click", async () => { b.disabled = true; try { await action.run(); } finally { close(); } });
    node.append(b);
  }
  const x = iconButton("x", "Dismiss", close);
  node.append(x);
  host.append(node);
  // The text is also written into the live region so screen readers announce it once.
  const live = document.getElementById("toast-live");
  if (live) { live.textContent = ""; setTimeout(() => { live.textContent = message; }, 50); }
  if (ms) setTimeout(close, ms);
  while (host.querySelectorAll(".toast").length > 4) host.querySelector(".toast")?.remove();
  return { close };
}

export function skeleton(lines = 3) {
  const wrap = el("div", { class: "skel-wrap", "aria-hidden": "true" });
  for (let i = 0; i < lines; i++) wrap.append(el("span", { class: "skel", }));
  return wrap;
}

export function emptyState(iconName, title, text, ...extra) {
  const box = el("div", { class: "empty-state" });
  box.append(icon(iconName, "icon-xl"), el("h2", { text: title }), el("p", { class: "muted", text }));
  extra.forEach((n) => box.append(n));
  return box;
}

export function notAvailable(what) {
  return emptyState("info", "Not available yet", what + " is not available in this version of the assistant yet. It will appear here as soon as the backend supports it.");
}

export function errorState(what, retry) {
  const btn = retry ? el("button", { class: "btn", type: "button", text: "Try again" }) : null;
  if (btn) btn.addEventListener("click", retry);
  return emptyState("warn", "Could not load " + what, "The assistant did not answer. Your data is unchanged.", btn);
}

// ---- keyboard: focus trap for simple popovers
export function onEscape(fn) {
  const h = (e) => { if (e.key === "Escape") fn(e); };
  document.addEventListener("keydown", h);
  return () => document.removeEventListener("keydown", h);
}
