-- business-hub schema v1. Epoch INTEGER *_utc columns; dates are local YYYY-MM-DD TEXT.

CREATE TABLE settings(key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_utc INTEGER NOT NULL);
CREATE TABLE llm_calls(id INTEGER PRIMARY KEY, task TEXT NOT NULL, model TEXT NOT NULL, reasoning TEXT NOT NULL,
  prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms INTEGER,
  outcome TEXT NOT NULL CHECK(outcome IN('ok','ok_after_retry','invalid','http_error','timeout')),
  error TEXT, created_utc INTEGER NOT NULL);
CREATE TABLE jobs(id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK(kind IN('lead_research','lead_assess','competitor_check','competitor_summarise','application_critique')),
  payload_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN('queued','running','done','failed','cancelled')),
  progress_text TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  created_utc INTEGER NOT NULL, started_utc INTEGER, heartbeat_utc INTEGER, finished_utc INTEGER);
CREATE INDEX ix_jobs_status ON jobs(status, created_utc);
CREATE TABLE audit_log(id INTEGER PRIMARY KEY, table_name TEXT NOT NULL, row_id INTEGER NOT NULL,
  action TEXT NOT NULL CHECK(action IN('insert','update','delete')),
  actor TEXT NOT NULL CHECK(actor IN('user','system','user_confirmed_proposal')),
  proposal_id INTEGER, diff_json TEXT, created_utc INTEGER NOT NULL);

-- CRM
CREATE TABLE organisations(id INTEGER PRIMARY KEY, name TEXT NOT NULL CHECK(length(name)<=200),
  domain TEXT UNIQUE, website TEXT,
  kind TEXT NOT NULL DEFAULT 'prospect' CHECK(kind IN('prospect','client','investor','program','competitor','partner','other')),
  notes TEXT, source TEXT NOT NULL DEFAULT 'user' CHECK(source IN('user','seed','lead')),
  created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL, archived_utc INTEGER);
CREATE TABLE contacts(id INTEGER PRIMARY KEY, org_id INTEGER REFERENCES organisations(id) ON DELETE SET NULL,
  name TEXT NOT NULL CHECK(length(name)<=200), role TEXT, email TEXT, profile_url TEXT, notes TEXT,
  source TEXT NOT NULL DEFAULT 'user' CHECK(source IN('user','seed')),
  created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL, archived_utc INTEGER);
CREATE TABLE leads(id INTEGER PRIMARY KEY, run_id INTEGER, domain TEXT NOT NULL, company_name TEXT, website TEXT,
  fit_score INTEGER CHECK(fit_score BETWEEN 0 AND 100), fit_reasons_json TEXT, outreach_draft TEXT, unknowns_json TEXT,
  injection_flagged INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'candidate' CHECK(status IN('candidate','proposed','accepted','rejected','expired')),
  reject_reason TEXT, llm_call_id INTEGER REFERENCES llm_calls(id), accepted_org_id INTEGER, accepted_deal_id INTEGER,
  created_utc INTEGER NOT NULL, decided_utc INTEGER);
CREATE INDEX ix_leads_status ON leads(status, created_utc);
CREATE TABLE deals(id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES organisations(id),
  title TEXT NOT NULL CHECK(length(title)<=200),
  stage TEXT NOT NULL DEFAULT 'lead' CHECK(stage IN('lead','contacted','call','proposal','won','lost')),
  primary_contact_id INTEGER REFERENCES contacts(id), value_note TEXT, lost_reason TEXT,
  origin TEXT NOT NULL DEFAULT 'user' CHECK(origin IN('user','lead')), origin_lead_id INTEGER REFERENCES leads(id),
  stage_changed_utc INTEGER NOT NULL, created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL, closed_utc INTEGER);
CREATE INDEX ix_deals_stage ON deals(stage);
CREATE TABLE deal_stage_history(id INTEGER PRIMARY KEY, deal_id INTEGER NOT NULL REFERENCES deals(id),
  from_stage TEXT, to_stage TEXT NOT NULL, changed_utc INTEGER NOT NULL);
CREATE INDEX ix_dsh_changed ON deal_stage_history(changed_utc);
CREATE TABLE interactions(id INTEGER PRIMARY KEY, deal_id INTEGER REFERENCES deals(id),
  contact_id INTEGER REFERENCES contacts(id), org_id INTEGER REFERENCES organisations(id),
  kind TEXT NOT NULL CHECK(kind IN('outreach_sent','reply_received','call','meeting','email','note','other')),
  occurred_utc INTEGER NOT NULL, summary TEXT, created_utc INTEGER NOT NULL,
  CHECK(coalesce(deal_id,contact_id,org_id) IS NOT NULL));
CREATE INDEX ix_inter_kind ON interactions(kind, occurred_utc);
CREATE TABLE programs(id INTEGER PRIMARY KEY, name TEXT NOT NULL CHECK(length(name)<=200),
  kind TEXT NOT NULL DEFAULT 'program' CHECK(kind IN('program','vc','angel','grant','competition','other')),
  website TEXT, notes TEXT, source TEXT NOT NULL DEFAULT 'user', created_utc INTEGER NOT NULL);
CREATE TABLE applications(id INTEGER PRIMARY KEY, program_id INTEGER NOT NULL REFERENCES programs(id),
  cycle_label TEXT, deadline_date TEXT,
  status TEXT NOT NULL DEFAULT 'researching' CHECK(status IN('researching','drafting','submitted','interview','accepted','rejected','withdrawn','no_response')),
  contact_id INTEGER REFERENCES contacts(id), submitted_utc INTEGER, outcome_utc INTEGER, outcome_notes TEXT, notes TEXT,
  created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL);
CREATE INDEX ix_app_status ON applications(status, deadline_date);
CREATE TABLE application_status_history(id INTEGER PRIMARY KEY, application_id INTEGER NOT NULL REFERENCES applications(id),
  from_status TEXT, to_status TEXT NOT NULL, changed_utc INTEGER NOT NULL);
CREATE TABLE application_items(id INTEGER PRIMARY KEY, application_id INTEGER NOT NULL REFERENCES applications(id),
  position INTEGER NOT NULL DEFAULT 0, question TEXT NOT NULL, answer TEXT, char_limit INTEGER, file_ref TEXT,
  updated_utc INTEGER NOT NULL);
CREATE TABLE tasks(id INTEGER PRIMARY KEY, title TEXT NOT NULL CHECK(length(title)<=300), due_date TEXT,
  kind TEXT NOT NULL DEFAULT 'follow_up' CHECK(kind IN('follow_up','application','competitor','other')),
  deal_id INTEGER REFERENCES deals(id), contact_id INTEGER REFERENCES contacts(id),
  org_id INTEGER REFERENCES organisations(id), application_id INTEGER REFERENCES applications(id), change_item_id INTEGER,
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN('open','done','dropped')),
  created_utc INTEGER NOT NULL, done_utc INTEGER);
CREATE INDEX ix_tasks_status ON tasks(status, due_date);
CREATE TABLE notes(id INTEGER PRIMARY KEY, body TEXT NOT NULL CHECK(length(body)<=5000),
  deal_id INTEGER REFERENCES deals(id), org_id INTEGER REFERENCES organisations(id),
  contact_id INTEGER REFERENCES contacts(id), application_id INTEGER REFERENCES applications(id),
  source TEXT NOT NULL DEFAULT 'user' CHECK(source IN('user','competitor_change','lead')), source_ref_id INTEGER,
  created_utc INTEGER NOT NULL);
CREATE TABLE org_facts(id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES organisations(id), text TEXT NOT NULL,
  source_url TEXT, quote TEXT, label TEXT NOT NULL CHECK(label IN('confirmed','unverified','user_stated')),
  checked_utc INTEGER, origin_lead_id INTEGER REFERENCES leads(id));
CREATE TABLE drafts(id INTEGER PRIMARY KEY, deal_id INTEGER NOT NULL REFERENCES deals(id),
  body TEXT NOT NULL CHECK(length(body)<=2000), origin TEXT NOT NULL DEFAULT 'user' CHECK(origin IN('user','lead')),
  created_utc INTEGER NOT NULL, sent_utc INTEGER);

-- Lead engine
CREATE TABLE research_runs(id INTEGER PRIMARY KEY, query TEXT, pasted_urls_json TEXT, notes TEXT,
  status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN('queued','running','done','failed')),
  job_id INTEGER REFERENCES jobs(id), stats_json TEXT, error TEXT, created_utc INTEGER NOT NULL, finished_utc INTEGER);
CREATE TABLE fetched_pages(id INTEGER PRIMARY KEY, url TEXT NOT NULL, final_url TEXT, host TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN('ok','robots_disallowed','blocked','not_html','too_large','error')),
  http_status INTEGER, sha256 TEXT, title TEXT, text TEXT CHECK(text IS NULL OR length(text)<=20000),
  injection_flags_json TEXT, fetched_utc INTEGER NOT NULL, error TEXT, run_id INTEGER);
CREATE INDEX ix_pages_host ON fetched_pages(host, fetched_utc);
CREATE INDEX ix_pages_sha ON fetched_pages(sha256);
CREATE TABLE robots_cache(host TEXT PRIMARY KEY, body TEXT, status TEXT NOT NULL CHECK(status IN('ok','missing','error')),
  fetched_utc INTEGER NOT NULL);
CREATE TABLE lead_claims(id INTEGER PRIMARY KEY, lead_id INTEGER NOT NULL REFERENCES leads(id), text TEXT NOT NULL,
  source_url TEXT, quote TEXT, label TEXT NOT NULL CHECK(label IN('confirmed','unverified')));
CREATE TABLE lead_pages(lead_id INTEGER NOT NULL REFERENCES leads(id), page_id INTEGER NOT NULL REFERENCES fetched_pages(id),
  PRIMARY KEY(lead_id, page_id));
CREATE TABLE lead_suppressions(domain TEXT PRIMARY KEY, reason TEXT, created_utc INTEGER NOT NULL);

-- Competitors
CREATE TABLE competitors(id INTEGER PRIMARY KEY, org_id INTEGER REFERENCES organisations(id), name TEXT NOT NULL,
  notes TEXT, active INTEGER NOT NULL DEFAULT 1, check_interval_days INTEGER NOT NULL DEFAULT 7 CHECK(check_interval_days BETWEEN 1 AND 90),
  last_checked_utc INTEGER, created_utc INTEGER NOT NULL);
CREATE TABLE competitor_urls(id INTEGER PRIMARY KEY, competitor_id INTEGER NOT NULL REFERENCES competitors(id),
  url TEXT NOT NULL, label TEXT NOT NULL DEFAULT 'home' CHECK(label IN('home','pricing','product','careers','blog','other')),
  UNIQUE(competitor_id, url));
CREATE TABLE snapshots(id INTEGER PRIMARY KEY, competitor_url_id INTEGER NOT NULL REFERENCES competitor_urls(id),
  fetched_utc INTEGER NOT NULL, status TEXT NOT NULL, http_status INTEGER, sha256 TEXT, text TEXT);
CREATE INDEX ix_snap_url ON snapshots(competitor_url_id, fetched_utc);
CREATE TABLE competitor_changes(id INTEGER PRIMARY KEY, competitor_url_id INTEGER NOT NULL REFERENCES competitor_urls(id),
  old_snapshot_id INTEGER REFERENCES snapshots(id), new_snapshot_id INTEGER REFERENCES snapshots(id),
  diff_text TEXT NOT NULL CHECK(length(diff_text)<=20000),
  summary_status TEXT NOT NULL DEFAULT 'pending' CHECK(summary_status IN('pending','summarised','failed','no_model')),
  created_utc INTEGER NOT NULL, reviewed_utc INTEGER);
CREATE TABLE change_items(id INTEGER PRIMARY KEY, change_id INTEGER NOT NULL REFERENCES competitor_changes(id),
  category TEXT NOT NULL CHECK(category IN('pricing','product','hiring','positioning','other')),
  summary TEXT NOT NULL, quote TEXT, side TEXT NOT NULL CHECK(side IN('added','removed')),
  label TEXT NOT NULL CHECK(label IN('confirmed','unverified')),
  status TEXT NOT NULL DEFAULT 'proposed' CHECK(status IN('proposed','accepted','dismissed')),
  note_id INTEGER, task_id INTEGER, decided_utc INTEGER);
CREATE TABLE critiques(id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL REFERENCES application_items(id),
  answer_sha256 TEXT NOT NULL, payload_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'proposed' CHECK(status IN('proposed','accepted','dismissed')),
  llm_call_id INTEGER REFERENCES llm_calls(id), created_utc INTEGER NOT NULL, decided_utc INTEGER);

-- Proposal integrity: model output starts as proposed (leads may start as candidate); a decision is final.
CREATE TRIGGER trg_leads_start_proposed BEFORE INSERT ON leads
WHEN NEW.status NOT IN ('candidate','proposed') OR NEW.decided_utc IS NOT NULL
BEGIN SELECT RAISE(ABORT,'lead must start as candidate or proposed'); END;
CREATE TRIGGER trg_leads_decision_final BEFORE UPDATE OF status ON leads
WHEN OLD.status IN ('accepted','rejected','expired') AND NEW.status IS NOT OLD.status
BEGIN SELECT RAISE(ABORT,'lead decision is final'); END;
CREATE TRIGGER trg_critiques_start_proposed BEFORE INSERT ON critiques
WHEN NEW.status<>'proposed' OR NEW.decided_utc IS NOT NULL
BEGIN SELECT RAISE(ABORT,'critique must start as proposed'); END;
CREATE TRIGGER trg_critiques_decision_final BEFORE UPDATE OF status ON critiques
WHEN OLD.status<>'proposed' AND NEW.status IS NOT OLD.status
BEGIN SELECT RAISE(ABORT,'critique decision is final'); END;
CREATE TRIGGER trg_change_items_start_proposed BEFORE INSERT ON change_items
WHEN NEW.status<>'proposed' OR NEW.decided_utc IS NOT NULL
BEGIN SELECT RAISE(ABORT,'change item must start as proposed'); END;
CREATE TRIGGER trg_change_items_decision_final BEFORE UPDATE OF status ON change_items
WHEN OLD.status<>'proposed' AND NEW.status IS NOT OLD.status
BEGIN SELECT RAISE(ABORT,'change item decision is final'); END;
