"""Built-in, read-only context sources (ordinary code, not plug-ins): an exported ICS calendar and a Markdown notes vault.

Each exposes an async callable `(query) -> [{"id", "text", "category", "ts"}]` (the context pack's per-item-category
source shape) and a `status()` dict for the console page. Neither has a tool, and neither ever writes to its files.
"""
