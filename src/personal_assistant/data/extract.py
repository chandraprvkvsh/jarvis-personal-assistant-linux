"""Text extraction, run in a CHILD process by data/ingest.py (60 s timeout, 1 GB address-space limit).

Usage: python -I -m personal_assistant.data.extract <kind> <path>   -> text on stdout
"""

from __future__ import annotations

import sys


def extract(kind: str, path: str) -> str:
    if kind in {"md", "txt"}:
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", errors="replace")
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    if kind == "docx":
        import docx

        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs)
    raise ValueError(f"unsupported kind {kind}")


if __name__ == "__main__":
    sys.stdout.write(extract(sys.argv[1], sys.argv[2]))
