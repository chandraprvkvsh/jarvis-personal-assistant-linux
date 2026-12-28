// pure helpers for remembering the app window's size and position. No DOM, no network: tested with node.

// True in the Jarvis app window (a browser started with --app=...), false in an ordinary browser tab.
export function isAppWindow(win) {
  try { return !!win.matchMedia && win.matchMedia("(display-mode: standalone)").matches; } catch { return false; }
}

// {w, h, x, y} as whole numbers, or null when the window reports nothing usable (minimised, a broken report).
export function geometry(win) {
  const n = (v) => (typeof v === "number" && Number.isFinite(v) ? Math.round(v) : null);
  const w = n(win?.outerWidth), h = n(win?.outerHeight);
  if (w === null || h === null || w < 480 || h < 360 || w > 16384 || h > 16384) return null;
  const out = { w, h };
  const x = n(win?.screenX), y = n(win?.screenY);
  if (x !== null && y !== null && x >= 0 && y >= 0 && x <= 32767 && y <= 32767) { out.x = x; out.y = y; }
  return out;
}

export function sameGeometry(a, b) {
  return !!a && !!b && a.w === b.w && a.h === b.h && a.x === b.x && a.y === b.y;
}
