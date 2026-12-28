import os

import pytest

from personal_assistant.data import db as dbmod
from personal_assistant.data.ingest import IngestServiceImpl, NotesSearch, chunk_text

pytestmark = pytest.mark.anyio


@pytest.fixture
def setup(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    notes = tmp_path / "notes"
    notes.mkdir()
    return conn, notes, IngestServiceImpl(conn), NotesSearch(conn)


def test_chunking_headings_and_overlap():
    text = "# A\n" + "x " * 3000 + "\n# B\nshort"
    chunks = chunk_text(text, "md")
    assert {c[0] for c in chunks} == {"A", "B"}
    assert len([c for c in chunks if c[0] == "A"]) >= 2


async def test_md_txt_docx_pdf_and_search(setup):
    conn, notes, svc, search = setup
    (notes / "a.md").write_text("# Pricing\nOur zebra pricing model is usage based.\n")
    (notes / "b.txt").write_text("Meeting with Alice about the quokka launch.")
    import docx

    d = docx.Document()
    d.add_paragraph("Quarterly narwhal review notes")
    d.save(notes / "c.docx")
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(200, 200)
    with open(notes / "scan.pdf", "wb") as fh:
        w.write(fh)
    src = await svc.add_source(str(notes))
    st = await svc.scan(src.id)
    assert st.documents == 3 and st.skipped == 1 and st.errors == 0
    skipped = conn.execute("SELECT error FROM documents WHERE status='skipped'").fetchone()[0]
    assert "OCR not supported" in skipped
    hits = await search.search("zebra pricing")
    assert hits and hits[0]["relpath"] == "a.md"
    assert (await search.search("narwhal"))[0]["relpath"] == "c.docx"
    assert await search.read(hits[0]["chunk_id"])
    # unchanged files are skipped on rescan; deleted ones are removed
    os.remove(notes / "b.txt")
    st = await svc.scan(src.id)
    assert st.documents == 2
    assert not await search.search("quokka")


async def test_symlinks_not_followed_and_share_flag(setup, tmp_path):
    conn, notes, svc, search = setup
    outside = tmp_path / "secret.md"
    outside.write_text("# S\nTopsecret platypus")
    (notes / "link.md").symlink_to(outside)
    (notes / "ok.md").write_text("# T\nvisible platypus facts platypus")
    src = await svc.add_source(str(notes))
    await svc.scan(src.id)
    hits = await search.search("platypus")
    assert [h["relpath"] for h in hits] == ["ok.md"]
    await svc.update_source(src.id, share_with_llm=False)
    assert await search.passages("platypus") == []  # not shared with the model
    assert await search.search("platypus")  # still searchable by the user's tool
    await svc.update_source(src.id, enabled=False)
    assert await search.search("platypus") == []


async def test_add_source_rejects_symlink(setup, tmp_path):
    _, notes, svc, _ = setup
    link = tmp_path / "ln"
    link.symlink_to(notes)
    with pytest.raises(ValueError):
        await svc.add_source(str(link))
