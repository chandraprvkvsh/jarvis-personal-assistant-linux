"""Migration 12: rituals and relationship support. Every statement is idempotent (IF NOT EXISTS).

`rel_*` tables hold ONLY what the user typed about people they chose to name: category `relationship` is implied, the
rows are never read by a model tool, and `rel_people` is just a name (no score, no data about the other person).
`rit_*` tables hold the user's own reviews, decisions and counts; each text row carries its consent category.
"""

SCHEMA_RITUALS = """
CREATE TABLE IF NOT EXISTS rit_week_reviews(id INTEGER PRIMARY KEY, week_start TEXT NOT NULL UNIQUE,
  facts_json TEXT NOT NULL, summary TEXT NOT NULL, created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rit_week_answers(id INTEGER PRIMARY KEY,
  review_id INTEGER NOT NULL REFERENCES rit_week_reviews(id) ON DELETE CASCADE,
  question TEXT NOT NULL CHECK(question IN('worked','drained','commitment')),
  text TEXT NOT NULL CHECK(length(text)<=1000),
  category TEXT NOT NULL CHECK(category IN('health','relationship','startup','finance','general')),
  created_utc INTEGER NOT NULL, UNIQUE(review_id, question));
CREATE TABLE IF NOT EXISTS rit_premortems(id INTEGER PRIMARY KEY, decision TEXT NOT NULL CHECK(length(decision)<=500),
  reasons_json TEXT NOT NULL, check_back TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'general' CHECK(category IN('health','relationship','startup','finance','general')),
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN('open','closed')), created_utc INTEGER NOT NULL, closed_utc INTEGER);
CREATE TABLE IF NOT EXISTS rit_decisions(id INTEGER PRIMARY KEY, decision TEXT NOT NULL CHECK(length(decision)<=500),
  options_json TEXT NOT NULL, confidence INTEGER NOT NULL CHECK(confidence BETWEEN 1 AND 99), check_back TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'general' CHECK(category IN('health','relationship','startup','finance','general')),
  premortem_id INTEGER REFERENCES rit_premortems(id) ON DELETE SET NULL,
  origin TEXT NOT NULL DEFAULT 'owner' CHECK(origin IN('owner','model')),
  outcome TEXT CHECK(outcome IS NULL OR outcome IN('worked','did_not_work')), outcome_note TEXT,
  created_utc INTEGER NOT NULL, reviewed_utc INTEGER);
CREATE INDEX IF NOT EXISTS rit_decisions_check ON rit_decisions(check_back);
CREATE TABLE IF NOT EXISTS rit_activity(day TEXT PRIMARY KEY, last_hour INTEGER NOT NULL CHECK(last_hour BETWEEN 0 AND 23),
  count INTEGER NOT NULL CHECK(count>=0));
CREATE TABLE IF NOT EXISTS rit_sent(key TEXT PRIMARY KEY, day TEXT NOT NULL, ts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_people(id INTEGER PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK(length(name)<=60),
  created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_dates(id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES rel_people(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK(kind IN('birthday','anniversary','other')), label TEXT NOT NULL DEFAULT '' CHECK(length(label)<=80),
  month INTEGER NOT NULL CHECK(month BETWEEN 1 AND 12), day INTEGER NOT NULL CHECK(day BETWEEN 1 AND 31),
  year INTEGER, created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_prefs(id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES rel_people(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK(kind IN('likes','dislikes')), text TEXT NOT NULL CHECK(length(text)<=200), created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_appreciations(id INTEGER PRIMARY KEY,
  person_id INTEGER REFERENCES rel_people(id) ON DELETE CASCADE,
  text TEXT NOT NULL CHECK(length(text)<=500), week_start TEXT NOT NULL, created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_moments(id INTEGER PRIMARY KEY,
  person_id INTEGER REFERENCES rel_people(id) ON DELETE CASCADE,
  text TEXT NOT NULL CHECK(length(text)<=300), day TEXT NOT NULL, created_utc INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rel_ifthen(id INTEGER PRIMARY KEY,
  person_id INTEGER REFERENCES rel_people(id) ON DELETE CASCADE,
  cue TEXT NOT NULL CHECK(length(cue)<=120), action TEXT NOT NULL CHECK(length(action)<=200),
  cadence_days INTEGER NOT NULL CHECK(cadence_days BETWEEN 1 AND 60), fade_after INTEGER NOT NULL CHECK(fade_after BETWEEN 1 AND 20),
  successes INTEGER NOT NULL DEFAULT 0, last_surfaced TEXT, enabled INTEGER NOT NULL DEFAULT 1, created_utc INTEGER NOT NULL);
"""


# Migration 17: a decision may be logged with just its words ("log a decision: X"); the confidence and the
# check-back date are added later or never. SQLite cannot drop a NOT NULL, so the table is rebuilt with every row kept.
SCHEMA_DECISIONS_OPTIONAL = """
CREATE TABLE rit_decisions_v17(id INTEGER PRIMARY KEY, decision TEXT NOT NULL CHECK(length(decision)<=500),
  options_json TEXT NOT NULL, confidence INTEGER CHECK(confidence IS NULL OR confidence BETWEEN 1 AND 99), check_back TEXT,
  category TEXT NOT NULL DEFAULT 'general' CHECK(category IN('health','relationship','startup','finance','general')),
  premortem_id INTEGER REFERENCES rit_premortems(id) ON DELETE SET NULL,
  origin TEXT NOT NULL DEFAULT 'owner' CHECK(origin IN('owner','model')),
  outcome TEXT CHECK(outcome IS NULL OR outcome IN('worked','did_not_work')), outcome_note TEXT,
  created_utc INTEGER NOT NULL, reviewed_utc INTEGER);
INSERT INTO rit_decisions_v17(id,decision,options_json,confidence,check_back,category,premortem_id,origin,outcome,
  outcome_note,created_utc,reviewed_utc)
  SELECT id,decision,options_json,confidence,check_back,category,premortem_id,origin,outcome,outcome_note,created_utc,
  reviewed_utc FROM rit_decisions;
DROP TABLE rit_decisions;
ALTER TABLE rit_decisions_v17 RENAME TO rit_decisions;
CREATE INDEX IF NOT EXISTS rit_decisions_check ON rit_decisions(check_back);
"""
