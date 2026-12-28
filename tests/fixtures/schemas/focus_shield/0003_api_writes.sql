-- Writes made through /api/assistant/v1: idempotency keys, the stored response, and the undo window (24 h).
CREATE TABLE api_writes(id INTEGER PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE,
  op TEXT NOT NULL CHECK(op IN('distraction_create','life_create')),
  table_name TEXT NOT NULL, row_id INTEGER NOT NULL, response_json TEXT NOT NULL,
  created_utc INTEGER NOT NULL, undone_utc INTEGER);
