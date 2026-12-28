-- focus-shield schema v1. Dates are local YYYY-MM-DD TEXT; *_utc columns are epoch seconds.
CREATE TABLE settings(key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_utc INTEGER NOT NULL);

CREATE TABLE llm_calls(id INTEGER PRIMARY KEY, task TEXT NOT NULL, model TEXT NOT NULL, reasoning TEXT NOT NULL,
  prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms INTEGER,
  outcome TEXT NOT NULL CHECK(outcome IN('ok','ok_after_retry','invalid','http_error','timeout')),
  error TEXT, created_utc INTEGER NOT NULL);

CREATE TABLE jobs(id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK(kind IN('weekly_reflection')),
  payload_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN('queued','running','done','failed','cancelled')),
  progress_text TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  created_utc INTEGER NOT NULL, started_utc INTEGER, heartbeat_utc INTEGER, finished_utc INTEGER);
CREATE INDEX ix_jobs_status ON jobs(status, created_utc);

CREATE TABLE audit_log(id INTEGER PRIMARY KEY, table_name TEXT NOT NULL, row_id INTEGER NOT NULL,
  action TEXT NOT NULL CHECK(action IN('insert','update','delete')),
  actor TEXT NOT NULL CHECK(actor IN('user','system','user_confirmed_proposal')),
  proposal_id INTEGER, diff_json TEXT, created_utc INTEGER NOT NULL);

CREATE TABLE distraction_categories(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE CHECK(length(name) BETWEEN 1 AND 60),
  daily_limit_min INTEGER NOT NULL DEFAULT 30 CHECK(daily_limit_min BETWEEN 0 AND 1440),
  active INTEGER NOT NULL DEFAULT 1, source TEXT NOT NULL DEFAULT 'user' CHECK(source IN('user','seed')),
  created_utc INTEGER NOT NULL);

CREATE TABLE distraction_rules(id INTEGER PRIMARY KEY,
  category_id INTEGER NOT NULL REFERENCES distraction_categories(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK(kind IN('domain','app','title_keyword')),
  pattern TEXT NOT NULL CHECK(length(pattern) BETWEEN 1 AND 100),
  UNIQUE(category_id, kind, pattern));

CREATE TABLE distraction_logs(id INTEGER PRIMARY KEY,
  category_id INTEGER NOT NULL REFERENCES distraction_categories(id) ON DELETE CASCADE,
  local_date TEXT NOT NULL, minutes INTEGER NOT NULL CHECK(minutes BETWEEN 1 AND 600),
  source TEXT NOT NULL CHECK(source IN('manual','sampler')), note TEXT, created_utc INTEGER NOT NULL);
CREATE INDEX ix_dlog_date ON distraction_logs(local_date, category_id);

-- Only matched minutes are kept; window titles are never stored.
CREATE TABLE sampler_minutes(local_date TEXT NOT NULL, minute_of_day INTEGER NOT NULL CHECK(minute_of_day BETWEEN 0 AND 1439),
  category_id INTEGER NOT NULL REFERENCES distraction_categories(id) ON DELETE CASCADE,
  PRIMARY KEY(local_date, minute_of_day));

CREATE TABLE daily_checkins(local_date TEXT PRIMARY KEY CHECK(local_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
  status TEXT NOT NULL CHECK(status IN('under','over')), created_utc INTEGER NOT NULL);

CREATE TABLE life_logs(id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN('gym','relationship_time')),
  local_date TEXT NOT NULL, minutes INTEGER CHECK(minutes IS NULL OR minutes BETWEEN 1 AND 1440),
  note TEXT, created_utc INTEGER NOT NULL);
CREATE INDEX ix_life_date ON life_logs(kind, local_date);

CREATE TABLE weekly_reviews(id INTEGER PRIMARY KEY, week_start TEXT NOT NULL UNIQUE,
  facts_json TEXT, sources_json TEXT, reflection TEXT, priorities_json TEXT,
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN('open','done')),
  created_utc INTEGER NOT NULL, done_utc INTEGER);

CREATE TABLE review_proposals(id INTEGER PRIMARY KEY, review_id INTEGER NOT NULL REFERENCES weekly_reviews(id) ON DELETE CASCADE,
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'proposed' CHECK(status IN('proposed','accepted','edited','dismissed')),
  llm_call_id INTEGER REFERENCES llm_calls(id), created_utc INTEGER NOT NULL, decided_utc INTEGER);
CREATE TRIGGER trg_review_proposals_start_proposed BEFORE INSERT ON review_proposals
WHEN NEW.status<>'proposed' OR NEW.decided_utc IS NOT NULL
BEGIN SELECT RAISE(ABORT,'proposal must start as proposed'); END;
CREATE TRIGGER trg_review_proposals_decision_final BEFORE UPDATE OF status ON review_proposals
WHEN OLD.status<>'proposed' AND NEW.status IS NOT OLD.status
BEGIN SELECT RAISE(ABORT,'proposal decision is final'); END;

CREATE TABLE notifications(id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK(kind IN('followups_due','deadline','gym_behind','gf_behind','limit_exceeded','checkin','review_ready','system')),
  dedupe_key TEXT NOT NULL UNIQUE, title TEXT NOT NULL, body TEXT NOT NULL, open_path TEXT, local_date TEXT NOT NULL,
  channel TEXT NOT NULL CHECK(channel IN('desktop','inbox_only')), suppressed_reason TEXT,
  delivered_ok INTEGER, error TEXT, created_utc INTEGER NOT NULL, read_utc INTEGER);
CREATE INDEX ix_notif_read ON notifications(read_utc, created_utc);
CREATE INDEX ix_notif_day ON notifications(local_date, channel);
