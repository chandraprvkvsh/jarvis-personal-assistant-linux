CREATE TABLE api_writes(id INTEGER PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE,
  op TEXT NOT NULL CHECK(op IN('task_create','task_complete','interaction_create')),
  table_name TEXT NOT NULL, row_id INTEGER NOT NULL, response_json TEXT NOT NULL,
  created_utc INTEGER NOT NULL, undone_utc INTEGER);
