// Pure helpers for the active-approval banner (no DOM; unit-tested with node).

export function secondsLeft(expiresUtc, nowMs = Date.now()) {
  if (typeof expiresUtc !== "number") return 0;
  return Math.max(0, Math.ceil(expiresUtc - nowMs / 1000));
}

/** What the banner shows for one /api/v1/approvals/active answer. The code is shown only when the server sent it. */
export function viewModel(data, nowMs = Date.now()) {
  if (!data || !data.action_id) return null;
  const left = secondsLeft(data.expires_utc, nowMs);
  if (left <= 0) return null;
  return {
    actionId: String(data.action_id),
    buttons: data.buttons !== false,
    code: data.code_visible_on_screen && typeof data.code === "string" && data.code ? data.code : null,
    left,
  };
}

/** What to tell the user after a click on Approve or Reject. A click without an answer may still have arrived.*/
export function decisionMessage(verb, status) {
  if (status >= 200 && status < 300) return verb === "approve" ? "Approved." : "Rejected. Nothing was done.";
  if (status === 0) return "No answer from Jarvis, so your click may not have arrived. Check the Approvals page.";
  if (status === 401) return "Your sign-in has ended. Reload the page, then answer again.";
  if (status === 404 || status === 409) return "This request is no longer waiting: it was already answered or it timed out.";
  return "Your answer could not be saved. Check the Approvals page.";
}

/** Why the banner cannot be answered after a check that failed with this HTTP status (0 = no answer). */
export function staleMessage(status) {
  return status === 401 ? "Your sign-in has ended. Reload the page to answer." : "Connection to Jarvis lost. The buttons come back when it answers.";
}

/** Screen readers hear the start, 10 s, 5 s and the end, not every second. */
export function announcement(prevLeft, left, hasCode) {
  // the code itself is never put in a live region (it would be spoken by the screen reader, and kept in its log)
  if (prevLeft === null) return hasCode ? `Approval waiting. The voice code is on screen. ${left} seconds.` : `Approval waiting. ${left} seconds.`;
  for (const mark of [10, 5]) if (prevLeft > mark && left <= mark) return `${mark} seconds left to approve.`;
  return null;
}
