"""`pa import`: copy the user's data from the older standalone installs into the suite's own app folders.

Safety model:
- A live app's database is never opened by SQLite. Its file (and -wal) are copied byte for byte with O_RDONLY, the copy
  is turned into a self-contained snapshot with the backup API, and the snapshot is read with `mode=ro&immutable=1`.
- Dry run is the default and changes nothing outside a private temp folder it deletes again.
- `--apply` backs the target folder up first, copies rows in short committed batches with a ledger in
  the same transaction (idempotent, resumable after a crash), then verifies counts and integrity.
- Reports hold table names, counts and fixed reasons only: never row content, never a secret.
"""
