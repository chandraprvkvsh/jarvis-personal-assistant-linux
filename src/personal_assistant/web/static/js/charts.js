// Inline SVG charts for the tracker. No libraries; every chart has a text label for screen readers and uses the
// theme colours through CSS classes (see tracker.css), so Light, Dark and High contrast all work.
import { svg, el } from "/static/js/common.js";

const W = 320;

function chart(width, height, label) {
  return svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label, preserveAspectRatio: "xMidYMid meet" });
}

/** Horizontal funnel: one bar per stage, widths relative to the first stage, conversion % between stages. */
export function funnel(stages) {
  const rows = stages.filter((s) => Number.isFinite(s.count));
  const max = Math.max(1, ...rows.map((s) => s.count));
  const h = 30;
  const label = "Pipeline funnel: " + rows.map((s) => `${s.name} ${s.count}`).join(", ");
  const c = chart(W, rows.length * h + 4, label);
  rows.forEach((s, i) => {
    const y = i * h + 2;
    const w = Math.max(4, Math.round(((W - 110) * s.count) / max));
    c.append(svg("text", { x: 0, y: y + 17, class: "ch-label", text: s.name }));
    c.append(svg("rect", { x: 92, y: y + 3, width: w, height: h - 10, rx: 4, class: "ch-bar ch-step-" + Math.min(i, 4) }));
    c.append(svg("text", { x: 92 + w + 6, y: y + 17, class: "ch-num", text: String(s.count) }));
  });
  const wrap = el("div", { class: "chart-wrap" });
  wrap.append(c);
  const conv = rows.length > 1 && rows[0].count ? Math.round((rows[rows.length - 1].count / rows[0].count) * 100) : null;
  if (conv !== null) wrap.append(el("p", { class: "muted small", text: `${conv}% of ${rows[0].name} reached ${rows[rows.length - 1].name}.` }));
  return wrap;
}

/** Weekly pace: done against target for each habit, with the pace label as text (not colour alone). */
export function paceBars(rows) {
  const wrap = el("div", { class: "pace-list" });
  for (const r of rows) {
    const frac = r.target ? Math.min(1, r.done / r.target) : 0;
    const label = String(r.pace || "").replace(/_/g, " ");
    const pace = label.toLowerCase();
    const kind = pace.includes("behind") ? "warn" : pace.includes("ahead") || frac >= 1 ? "ok" : "";
    const row = el("div", { class: "pace-row" });
    row.append(el("span", { class: "pace-key", text: r.key }));
    const c = chart(200, 14, `${r.key}: ${r.done} of ${r.target}${label ? ", " + label : ""}`);
    c.append(svg("rect", { x: 0, y: 2, width: 200, height: 10, rx: 5, class: "ch-track" }));
    c.append(svg("rect", { x: 0, y: 2, width: Math.max(2, Math.round(200 * frac)), height: 10, rx: 5, class: "ch-bar ch-" + (kind || "accent") }));
    row.append(c);
    row.append(el("span", { class: "pace-num", text: `${r.done}/${r.target}` }));
    row.append(el("span", { class: "badge badge-" + (kind || "quiet"), text: label || "no pace" }));
    wrap.append(row);
  }
  return wrap;
}

/** Sparkline with the last point marked, min and max noted, and a text summary. */
export function sparkline(values, unit = "min") {
  const v = values.filter((x) => Number.isFinite(x));
  const wrap = el("div", { class: "spark" });
  if (v.length < 2) { wrap.append(el("p", { class: "muted", text: "Not enough days yet." })); return wrap; }
  const w = 280, h = 64, pad = 6;
  const lo = Math.min(...v), hi = Math.max(...v), span = Math.max(1, hi - lo);
  const pts = v.map((y, i) => [pad + (i * (w - 2 * pad)) / (v.length - 1), h - pad - ((y - lo) / span) * (h - 2 * pad)]);
  const avg = Math.round(v.reduce((a, b) => a + b, 0) / v.length);
  const last = v[v.length - 1];
  const c = chart(w, h, `Last ${v.length} days: latest ${last} ${unit}, average ${avg}, low ${lo}, high ${hi}`);
  c.append(svg("polygon", { points: pts.map((p) => p.join(",")).join(" ") + ` ${w - pad},${h - pad} ${pad},${h - pad}`, class: "ch-area" }));
  c.append(svg("polyline", { points: pts.map((p) => p.join(",")).join(" "), class: "ch-line", fill: "none" }));
  const [lx, ly] = pts[pts.length - 1];
  c.append(svg("circle", { cx: lx, cy: ly, r: 4, class: "ch-dot" }));
  wrap.append(c);
  const meta = el("div", { class: "spark-meta" });
  meta.append(el("span", { class: "big", text: String(last) }), el("span", { class: "muted small", text: `${unit} latest` }), el("span", { class: "muted small", text: `avg ${avg} / low ${lo} / high ${hi}` }));
  wrap.append(meta);
  return wrap;
}

/** Countdown ring: how much of the window has passed, days left in the middle. */
export function ring(days, windowDays) {
  const win = Math.max(windowDays || 120, days, 1);
  const frac = Math.min(1, Math.max(0, 1 - days / win));
  const r = 44, circ = 2 * Math.PI * r;
  const c = chart(120, 120, `${days} days left`);
  c.append(svg("circle", { cx: 60, cy: 60, r, class: "ch-ring-track", fill: "none", "stroke-width": 10 }));
  const arc = svg("circle", { cx: 60, cy: 60, r, class: "ch-ring", fill: "none", "stroke-width": 10, "stroke-linecap": "round", "stroke-dasharray": `${(circ * frac).toFixed(1)} ${circ.toFixed(1)}`, transform: "rotate(-90 60 60)" });
  c.append(arc);
  c.append(svg("text", { x: 60, y: 62, class: "ch-big", "text-anchor": "middle", text: String(days) }));
  c.append(svg("text", { x: 60, y: 80, class: "ch-sub", "text-anchor": "middle", text: days === 1 ? "day" : "days" }));
  return c;
}

/** Habit heat-strip: one square per day, oldest first, and the current streak as text. */
export function heatStrip(name, days) {
  const n = days.length, cell = 10, gap = 3;
  const c = chart(n * (cell + gap), cell + 2, `${name}: ${days.filter(Boolean).length} of ${n} days`);
  days.forEach((d, i) => c.append(svg("rect", { x: i * (cell + gap), y: 1, width: cell, height: cell, rx: 2, class: d ? "ch-cell on" : "ch-cell" })));
  let streak = 0;
  for (let i = n - 1; i >= 0 && days[i]; i--) streak++;
  return { svg: c, streak, done: days.filter(Boolean).length, total: n };
}

/** Goal progress with a target-date marker. progress is 0..1 or null (then only the date is shown). */
export function goalBar(g) {
  const row = el("div", { class: "goal" });
  const head = el("div", { class: "goal-head" });
  head.append(el("span", { class: "goal-title", text: g.statement }));
  const left = g.days_left;
  head.append(el("span", { class: "badge badge-" + (left !== null && left < 14 ? "warn" : "quiet"), text: left === null ? "no date" : left < 0 ? `${-left} days overdue` : left === 0 ? "due today" : `${left} days left` }));
  row.append(head);
  const p = typeof g.progress === "number" ? Math.max(0, Math.min(1, g.progress)) : null;
  const c = chart(300, 18, `${g.statement}: ${p === null ? "progress not tracked" : Math.round(p * 100) + "% done"}${g.target_date ? ", target " + g.target_date : ""}`);
  c.append(svg("rect", { x: 0, y: 5, width: 300, height: 8, rx: 4, class: "ch-track" }));
  if (p !== null) c.append(svg("rect", { x: 0, y: 5, width: Math.max(3, 300 * p), height: 8, rx: 4, class: "ch-bar ch-accent" }));
  c.append(svg("path", { d: "M296 1 L296 17", class: "ch-marker" }));
  row.append(c);
  row.append(el("p", { class: "muted small", text: (p === null ? "Progress is not tracked in Momentum. " : Math.round(p * 100) + "% done. ") + (g.target_date ? "Target " + g.target_date + "." : "") }));
  return row;
}
