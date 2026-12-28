"""Migration for voice-approval challenges (builder P). Appended to `data.db.MIGRATIONS`.

Audit and rate-limit memory only. One row per spoken challenge: ids, class, state, attempt count and the hash of the
arguments it was bound to. The code, the transcript and any audio are never stored, and neither is the window: it
lives in memory on a monotonic clock, so a restart fails closed (`ApprovalManager` expires every open row at
start-up). The hourly limit counts these rows, so it survives reconnects and restarts.
"""

SCHEMA_APPROVALS = """
CREATE TABLE approval_challenges(
  id TEXT PRIMARY KEY,
  action_id TEXT NOT NULL,
  args_hash TEXT NOT NULL,
  class TEXT NOT NULL CHECK(class IN('A','B')),
  state TEXT NOT NULL CHECK(state IN('issued','open','approved','failed','expired','cancelled')),
  attempts INTEGER NOT NULL DEFAULT 0,
  created_utc INTEGER NOT NULL
);
CREATE INDEX approval_challenges_created ON approval_challenges(created_utc);
CREATE INDEX approval_challenges_state ON approval_challenges(state);
"""
