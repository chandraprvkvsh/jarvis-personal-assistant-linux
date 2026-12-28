-- Desktop distraction minutes per local day and category, rolled up from ActivityWatch. Only counts: no URLs, titles or window names.
CREATE TABLE aw_minutes(local_date TEXT NOT NULL, category_id INTEGER NOT NULL REFERENCES distraction_categories(id) ON DELETE CASCADE,
  minutes INTEGER NOT NULL CHECK(minutes BETWEEN 0 AND 1440), updated_utc INTEGER NOT NULL,
  PRIMARY KEY(local_date, category_id));
