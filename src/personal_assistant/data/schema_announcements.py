"""Migration for the proactive-speech announcer (builder N). Appended to `data.db.MIGRATIONS`.

One row per announcement, keyed by a dedupe key such as `momentum.reminder:<instance_id>:<due_utc>`.
Rows hold only templated lines and ids: never health content, never model text.
"""

SCHEMA_ANNOUNCEMENTS = """
CREATE TABLE announcements(
  key TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  importance INTEGER NOT NULL CHECK(importance BETWEEN 1 AND 3),
  privacy TEXT NOT NULL DEFAULT 'normal' CHECK(privacy IN('normal','health','mental_health')),
  state TEXT NOT NULL CHECK(state IN('pending','spoken','notified','queued','acked','snoozed','muted','expired','suppressed')),
  due_utc INTEGER NOT NULL,
  expires_utc INTEGER,
  deliveries INTEGER NOT NULL DEFAULT 0,
  last_delivered_utc INTEGER,
  channel TEXT,
  reason TEXT,
  first_seen_utc INTEGER NOT NULL,
  not_before_utc INTEGER,
  wait_since_utc INTEGER,
  payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX announcements_state ON announcements(state, due_utc);
"""
