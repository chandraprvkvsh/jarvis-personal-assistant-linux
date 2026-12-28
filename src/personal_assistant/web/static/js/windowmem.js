// the Jarvis app window tells the assistant its size and position so the next start opens it there
// (the browser itself does not). Runs on every page, only in the app window; four numbers, nothing else.
import { csrfToken } from "/static/js/common.js";
import { isAppWindow, geometry, sameGeometry } from "/static/js/windowmemlib.js";

const URL_ = "/api/v1/console/window";
let last = null;
let timer = 0;

function send(keepalive) {
  if (document.visibilityState === "hidden" && !keepalive) return;
  const g = geometry(window);
  if (!g || sameGeometry(g, last)) return;
  last = g;
  // keepalive lets the last report leave while the window closes; a failure is harmless (the old place is kept)
  fetch(URL_, {
    method: "POST", credentials: "same-origin", keepalive: !!keepalive,
    headers: { "Content-Type": "application/json", Accept: "application/json", "X-CSRF-Token": csrfToken() },
    body: JSON.stringify(g),
  }).catch(() => {});
}

if (typeof window !== "undefined" && isAppWindow(window)) {
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(() => send(false), 600); });
  window.addEventListener("pagehide", () => send(true));
  setInterval(() => send(false), 5000); // a move fires no event: look again now and then
  setTimeout(() => send(false), 1500);
}
