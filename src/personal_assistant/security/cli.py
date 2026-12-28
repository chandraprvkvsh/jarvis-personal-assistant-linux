"""`pa vault`, `pa consent`, `pa audit`: context safety commands. Output never contains item contents or key material."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

from personal_assistant import llm_host
from personal_assistant.security import advice_setup, model_audit
from personal_assistant.security import consent as consentmod
from personal_assistant.security import vault as vaultmod


def _db() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 1


def _vault_status(_a: argparse.Namespace) -> int:
    st = vaultmod.status(_db())
    print(f"vault: {'enabled' if st['enabled'] else 'disabled'}")
    print(f"sealed items: {st['sealed_items']}")
    print(f"plaintext items: {st['plaintext_items']}")
    if st["enabled"]:
        print(f"backend: {st.get('backend', 'unavailable')}")
        print(f"key check: {'ok' if st['key_ok'] else 'FAILED'}")
        if st.get("canary") in ("missing", "unavailable") and st["key_ok"]:
            print(
                "note: no key-check value stored yet; it is written on the next `pa vault seal` or app start"
            )
        if st["problem"]:
            print(f"problem: {st['problem']}")
    elif st["sealed_items"]:
        print(f"warning: sealed items exist but {vaultmod.ENV_KEY_FILE} is not set, so they cannot be read")
    return 0 if st["key_ok"] is not False else 1


def _vault_keygen(a: argparse.Namespace) -> int:
    try:
        p = vaultmod.generate_key_file(a.path)
    except FileExistsError:
        return _fail(f"{a.path} already exists; refusing to overwrite a key file")
    print(f"wrote a new key file (mode 0600): {p}")
    print("Back it up somewhere separate from the data. If it is lost, sealed items cannot be recovered.")
    return 0


def _vault_seal(_a: argparse.Namespace) -> int:
    try:
        vault = vaultmod.from_env()
        if vault is None:
            return _fail(f"{vaultmod.ENV_KEY_FILE} is not set")
        conn = _db()
        backup = vaultmod.default_backup_path(conn)
        n = vaultmod.seal_existing(conn, vault, backup_to=backup)
    except vaultmod.VaultError as e:
        return _fail(str(e))
    print(f"sealed {n} items")
    if backup is not None:
        print(f"WARNING: the pre-seal backup is a PLAINTEXT copy of your database (mode 0600): {backup}")
        print("Check the result with `pa vault status`, then delete it with `pa vault purge-backups`.")
    return 0


def _vault_purge_backups(a: argparse.Namespace) -> int:
    from personal_assistant import paths

    db = paths.db_path()
    files = vaultmod.find_backups(db)
    if not files:
        print("no vault backups found")
        return 0
    blocker = None if a.force else vaultmod.purge_blocker(db)
    if blocker:
        return _fail(f"backups kept: {blocker}. Fix that first, or pass --force to delete them anyway")
    for f in files:
        print(f"  {f}")
    if not a.yes:
        if not sys.stdin.isatty():
            return _fail("purging needs --yes (or an interactive confirmation)")
        if input(f"Overwrite and delete these {len(files)} backup file(s)? [y/N] ").strip().lower() not in {
            "y",
            "yes",
        }:
            print("unchanged")
            return 0
    removed = skipped = 0
    for f in files:
        if vaultmod.secure_remove(f):
            removed += 1
        else:
            skipped += 1
    print(
        f"purged {removed} backup file(s)"
        + (f"; skipped {skipped} (not a plain file you own)" if skipped else "")
    )
    print(
        "Note: on SSDs and copy-on-write filesystems an overwrite cannot guarantee the old blocks are gone."
    )
    return 0 if not skipped else 1


def _vault_rotate(a: argparse.Namespace) -> int:
    try:
        old = vaultmod.from_env()
        if old is None:
            return _fail(f"{vaultmod.ENV_KEY_FILE} must point at the CURRENT key file")
        if os.path.realpath(a.new_key_file) == os.path.realpath(os.environ[vaultmod.ENV_KEY_FILE]):
            return _fail("the new key file is the same file as the current one")
        new = vaultmod.Vault(vaultmod.load_key(a.new_key_file), old.backend)
        if new.key_id == old.key_id:
            return _fail("the new key is identical to the current one")
        conn = _db()
        backup = vaultmod.default_backup_path(conn)
        n = vaultmod.rotate(conn, old, new, backup_to=backup)
        stale = vaultmod.foreign_args(conn, new)
    except vaultmod.VaultError as e:
        return _fail(str(e))
    print(f"re-encrypted {n} items under the new key (backup: {backup})")
    print(
        "The backup holds the OLD-key ciphertext (and any still-plaintext memories). Delete it with `pa vault purge-backups` when sure."
    )
    print(
        f"Now point {vaultmod.ENV_KEY_FILE} at the new key file. Keep the old key until you have checked `pa vault status`."
    )
    if stale:
        print(
            f"WARNING: {stale} saved action(s) are still sealed under an older key from an earlier rotation. Keep that key."
        )
    return 0


def _consent_show(_a: argparse.Namespace) -> int:
    llm_host.load_from_config()
    cur = consentmod.ConsentStore(_db()).get_all()
    for cat in consentmod.CATEGORIES:
        print(f"{cat:13} {'allow' if cur[cat] else 'deny'}")
    return 0


def _consent_set(a: argparse.Namespace) -> int:
    llm_host.load_from_config()
    allow = a.state == "allow"
    if allow and a.category in consentmod.BOUND:
        return _grant_bound(a)
    store = consentmod.ConsentStore(_db())
    if allow and not a.yes:
        if not sys.stdin.isatty():
            return _fail("allowing a category needs --yes (or an interactive confirmation)")
        reply = input(f"Let the model see stored {a.category} items? [y/N] ").strip().lower()
        if reply not in {"y", "yes"}:
            print("unchanged")
            return 0
    try:
        store.set(a.category, allow, actor="user")
    except ValueError as e:
        return _fail(str(e))
    print(f"{a.category}: {a.state}")
    return 0


def _grant_bound(a: argparse.Namespace) -> int:
    """`pa consent set health|relationship allow` IS Advice setup: the same host-bound grant (the page, `pa
    advice setup` and the wizard call the same `apply_setup`), with the same typed model host name. Categories already
    allowed stay allowed; nothing else changes. Refused without a model host or without the matching host name."""
    from personal_assistant.security import advice_setup as adv

    host = llm_host.current()
    if host is None:
        return _fail("no model is configured (or its URL is refused), so there is no host to bind to")
    conn = _db()
    print(f"Model host: {host} ({adv.host_label(llm_host.current_class())})")
    warn = adv.clear_text_warning(llm_host.current_class())
    if warn:
        print(f"Warning: {warn}")
    confirm = a.confirm or ""
    if not confirm:
        if not sys.stdin.isatty():
            return _fail(
                f"allowing {a.category} binds it to this model host: pass --confirm with the full host name "
                "(or run `pa advice setup`)"
            )
        confirm = input(f"Type the host name {llm_host.confirm_word(host)!r} to confirm: ")
    eff = consentmod.ConsentStore(conn).get_all()
    chosen = {c for c in adv.ADVICE_CATEGORIES if eff.get(c)} | {a.category}
    try:
        res = adv.apply_setup(conn, chosen, confirm, actor="user")
    except adv.AdviceSetupError as e:
        return _fail(str(e))
    print(
        f"{a.category}: allow (Advice mode: {', '.join(res.categories)}, bound to this host, hash {res.host_sha8})"
    )
    return 0


def _consent_tag(a: argparse.Namespace) -> int:
    from personal_assistant.memory.store import MemoryStore

    try:
        MemoryStore(_db()).set_category(a.memory_id, a.category)
    except (KeyError, ValueError) as e:
        return _fail(f"cannot tag memory {a.memory_id}: {e}")
    print(f"memory {a.memory_id} is now category {a.category}")
    return 0


def _memory_purge_deleted(a: argparse.Namespace) -> int:
    from personal_assistant.memory.store import MemoryStore

    try:
        store = MemoryStore(_db())
        days = 0 if a.now else (a.days if a.days is not None else store.purge_days())
        if a.now and not a.yes:
            if not sys.stdin.isatty():
                return _fail("--now needs --yes (or an interactive confirmation)")
            if input(
                "Permanently erase the text of EVERY deleted memory now? [y/N] "
            ).strip().lower() not in {"y", "yes"}:
                print("unchanged")
                return 0
        n = store.purge_deleted(days)
    except vaultmod.VaultError as e:
        return _fail(str(e))
    print(f"purged {n} deleted memories (kept deletions newer than {days} days)")
    return 0


def _memory_purge_days(a: argparse.Namespace) -> int:
    from personal_assistant.memory.store import MemoryStore

    try:
        MemoryStore(_db()).set_purge_days(a.days)
    except (ValueError, vaultmod.VaultError) as e:
        return _fail(str(e))
    print(f"deleted memories are erased for good after {a.days} days" if a.days else "automatic purge is off")
    return 0


def _audit_model(a: argparse.Namespace) -> int:
    try:
        since = model_audit.parse_since(a.since)
    except ValueError:
        return _fail("--since takes 90m, 12h, 7d or an ISO date")
    print(model_audit.format_rows(model_audit.read_since(_db(), since)))
    return 0


def _audit_used(a: argparse.Namespace) -> int:
    from personal_assistant.memory import message_context

    ctx = message_context.context_for(_db(), a.message_id)
    if ctx is None:
        return _fail(f"no context was recorded for message {a.message_id}")
    print(ctx["owner_view"])
    for it in ctx["used"]:
        print(f"{it['cid']}: {it['source']}:{it['ref']} ({it['category']})")
    return 0


def _audit_crisis(a: argparse.Namespace) -> int:
    from personal_assistant.agent import crisis_audit

    if a.days < 1 or a.days > 3650:
        return _fail("--days takes 1 to 3650")
    print(crisis_audit.format_counts(crisis_audit.counts(_db(), crisis_audit.since_days(a.days))))
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    v = sub.add_parser("vault", help="encrypted-at-rest context: status, keygen, seal, rotate")
    vs = v.add_subparsers(dest="vault_cmd", required=True)
    vs.add_parser("status", help="enabled/disabled and item counts (never contents)").set_defaults(
        func=_vault_status
    )
    kg = vs.add_parser("keygen", help="create a new random key file (0600)")
    kg.add_argument("path")
    kg.set_defaults(func=_vault_keygen)
    vs.add_parser("seal", help="encrypt existing plaintext memories (backup first)").set_defaults(
        func=_vault_seal
    )
    pb = vs.add_parser("purge-backups", help="overwrite and delete the pre-seal/rotation backup copies")
    pb.add_argument("--yes", action="store_true", help="confirm (needed when not interactive)")
    pb.add_argument(
        "--force",
        action="store_true",
        help="purge even if the live database cannot be read with the current key",
    )
    pb.set_defaults(func=_vault_purge_backups)
    ro = vs.add_parser(
        "rotate", help="re-encrypt everything under a new key, in one transaction, backup first"
    )
    ro.add_argument("--new-key-file", required=True)
    ro.set_defaults(func=_vault_rotate)

    c = sub.add_parser("consent", help="which categories the model may see")
    cs = c.add_subparsers(dest="consent_cmd", required=True)
    cs.add_parser("show").set_defaults(func=_consent_show)
    st = cs.add_parser("set")
    st.add_argument("category", choices=consentmod.CATEGORIES)
    st.add_argument("state", choices=["allow", "deny"])
    st.add_argument("--yes", action="store_true", help="confirm allowing (needed when not interactive)")
    st.add_argument(
        "--confirm",
        default=None,
        help="health/relationship: the full model host name (same as `pa advice setup`)",
    )
    st.set_defaults(func=_consent_set)
    tg = cs.add_parser("tag", help="set the category of a stored memory")
    tg.add_argument("memory_id", type=int)
    tg.add_argument("category", choices=consentmod.CATEGORIES)
    tg.set_defaults(func=_consent_tag)

    advice_setup.register(sub)  # `pa advice setup|show|revoke`

    me = sub.add_parser("memory", help="memory housekeeping")
    ms = me.add_subparsers(dest="memory_cmd", required=True)
    pd = ms.add_parser("purge-deleted", help="erase the text of deleted memories past the retention period")
    pd.add_argument("--days", type=int, default=None, help="override the retention period for this run")
    pd.add_argument("--now", action="store_true", help="erase every deleted memory immediately")
    pd.add_argument("--yes", action="store_true", help="confirm --now when not interactive")
    pd.set_defaults(func=_memory_purge_deleted)
    pdays = ms.add_parser(
        "purge-days", help="set the retention period in days (default 30; 0 = automatic purge off)"
    )
    pdays.add_argument("days", type=int)
    pdays.set_defaults(func=_memory_purge_days)

    au = sub.add_parser("audit", help="audit views")
    aus = au.add_subparsers(dest="audit_cmd", required=True)
    am = aus.add_parser("model", help="what each model call was shown (ids and categories only)")
    am.add_argument("--since", default="24h")
    am.set_defaults(func=_audit_model)
    ad = aus.add_parser("used", help="which context items an advice answer used (ids only)")
    ad.add_argument("message_id", type=int)
    ad.set_defaults(func=_audit_used)
    ac = aus.add_parser(
        "crisis", help="how often the crisis card was shown: counts per day and surface (never the text)"
    )
    ac.add_argument("--days", type=int, default=30)
    ac.set_defaults(func=_audit_crisis)
