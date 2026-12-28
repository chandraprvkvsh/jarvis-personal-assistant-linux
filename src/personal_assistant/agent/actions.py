"""ActionRecord storage, execution (approve flow) and undo. CONFIRM never runs without `approve()`."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import suppress
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel

from personal_assistant.agent.policy import decide
from personal_assistant.contracts.tools import ActionRecord, RiskTier, ToolResult, UndoToken
from personal_assistant.data.db import args_hash, audit, now
from personal_assistant.memory.store import SettingsStore
from personal_assistant.security import history_scrub
from personal_assistant.tools.base import Ctx, ToolEnv, ToolRegistry
from personal_assistant.tools.errors import describe_failure

PROPOSAL_TTL_S = 24 * 3600
_SENSITIVE = {"health", "mental_health"}
# Tools whose free-text argument must not sit in plaintext in the actions table while the vault is on.
VAULT_SEALED_ARGS = {"memory.remember"}
_ARGS_AAD = "pa-vault:actions.args:{}"
# conversation id of every action a routine makes; approving one never triggers another routine
ROUTINES_CID = "routines"

# What an action says when the app stopped (or the call was cancelled) around it. It is never run again by itself.
NOT_STARTED = "The app stopped before this ran. Nothing was done; ask again if you still want it."
INTERRUPTED = "Interrupted while running, so I can't tell if it went through. Check before asking again."
ARGS_LOST = "The details of this action are no longer available, so it was not run. Ask again."
_UNDOING, UNDO_INTERRUPTED = "undo started", "undo interrupted, outcome unknown"


def _redacted(args: dict[str, Any]) -> tuple[dict[str, Any], str]:
    n = len(str(args.get("text", "")))
    return {"withheld": True, "chars": n}, f"Remember: <text withheld, {n} chars>"


class ActionError(Exception):
    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


HIDDEN_PREVIEW = (
    "(health data hidden)"  # what a card for a health or wellbeing tool shows instead of its words
)


def _unseal(r: sqlite3.Row, vault: Any) -> dict[str, Any] | None:
    """Decrypt-on-read for local display. None (so the redacted columns are shown) when locked or damaged."""
    if r["args_enc"] is None or vault is None:
        return None
    try:
        out = json.loads(vault.open(r["args_enc"], _ARGS_AAD.format(r["id"]).encode()))
    except Exception:  # locked, wrong key or damaged: fail closed to the redacted view
        return None
    return out if isinstance(out, dict) else None


def _row_to_record(r: sqlite3.Row, vault: Any = None) -> ActionRecord:
    result = ToolResult.model_validate_json(r["result_json"]) if r["result_json"] else None
    real = _unseal(r, vault)
    return ActionRecord(
        id=UUID(r["id"]),
        turn_id=UUID(r["turn_id"]),
        tool=r["tool"],
        args=real["args"] if real else json.loads(r["args_json"]),
        preview=real["preview"] if real else r["preview"],
        tier=RiskTier(r["tier"]),
        status=r["status"],
        result=result,
        created_utc=r["created_utc"],
        decided_utc=r["decided_utc"],
    )


class ActionStore:
    def __init__(
        self, conn: sqlite3.Connection, registry: ToolRegistry, settings: SettingsStore, env: ToolEnv
    ) -> None:
        self.conn, self.registry, self.settings, self.env = conn, registry, settings, env
        self.on_event: Any = None  # routines engine hook
        self._pending_args: dict[str, dict[str, Any]] = {}
        self.turn_remembered: list[
            str
        ] = []  # texts remembered in the current turn, vault on: kept out of the transcript

    def _remembered(self, tool_name: str, args: Any, ok: bool) -> None:
        """With the vault on, the remembered sentence is scrubbed from the transcript the moment it is saved (D-B2)."""
        if not ok or tool_name not in VAULT_SEALED_ARGS or self._vault() is None:
            return
        text = str(args.get("text", "") if isinstance(args, dict) else getattr(args, "text", "")).strip()
        if len(text) < history_scrub.MIN_LEN:
            return
        self.turn_remembered.append(text)
        history_scrub.scrub_text(self.conn, text)
        history_scrub.finalize(self.conn)

    def scrub(self, content: str) -> str:
        for t in self.turn_remembered:
            content = content.replace(t, history_scrub.REDACTION)
        return content

    def _vault(self) -> Any:
        return getattr(getattr(self.env, "memory", None), "vault", None)

    # ---- records
    def create(
        self,
        turn_id: UUID,
        conversation_id: str | None,
        tool: str,
        args: dict[str, Any],
        preview: str,
        tier: RiskTier,
        status: str,
    ) -> ActionRecord:
        aid = uuid4()
        spec = self.registry.get(tool)
        sensitive = spec is not None and spec.spec.data_class.value in _SENSITIVE
        stored_args = {"sha256": args_hash(args)} if sensitive else args  # health args stored only as a hash
        shown = HIDDEN_PREVIEW if sensitive else preview
        args_enc: bytes | None = None
        vault = self._vault()
        if vault is not None and tool in VAULT_SEALED_ARGS:  # real text only in an encrypted column
            args_enc = vault.seal(
                json.dumps({"args": args, "preview": preview}), _ARGS_AAD.format(aid).encode()
            )
            stored_args, shown = _redacted(args)
        self.conn.execute(
            "INSERT INTO actions(id,turn_id,conversation_id,tool,args_json,preview,tier,status,idempotency_key,created_utc,args_enc) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(aid),
                str(turn_id),
                conversation_id,
                tool,
                json.dumps(stored_args),
                shown,
                tier.value,
                status,
                str(aid),
                now(),
                args_enc,
            ),
        )
        # keep real args in memory only for proposed sensitive actions
        if sensitive:
            self._pending_args[str(aid)] = args
        if status == "proposed" and self.on_event:
            self.on_event("approval_proposed", {"tool": tool})
        return self.get(aid)

    def get(self, aid: UUID | str) -> ActionRecord:
        r = self.conn.execute("SELECT * FROM actions WHERE id=?", (str(aid),)).fetchone()
        if r is None:
            raise ActionError("no such action", 404)
        return _row_to_record(r, self._vault())

    def _update(self, aid: UUID | str, **cols: Any) -> None:
        sets = ", ".join(f"{k}=?" for k in cols)
        self.conn.execute(f"UPDATE actions SET {sets} WHERE id=?", (*cols.values(), str(aid)))  # noqa: S608

    def expire_old(self) -> None:
        for r in self.conn.execute(
            "UPDATE actions SET status='expired' WHERE status='proposed' AND created_utc<? RETURNING id",
            (now() - PROPOSAL_TTL_S,),
        ).fetchall():
            self._pending_args.pop(r["id"], None)

    def fail_interrupted(self) -> int:
        """At start: actions a previous run left `approved` or `running` end as failed. Nothing is ever run again
        here: whether a `running` one took effect is unknown, so the user decides. Returns how many were closed."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            stuck = self.conn.execute(
                "SELECT id, tool, status FROM actions WHERE status IN ('approved','running')"
            ).fetchall()
            for r in stuck:
                self._fail(r["id"], r["tool"], NOT_STARTED if r["status"] == "approved" else INTERRUPTED)
            for r in self.conn.execute("SELECT id, tool FROM actions WHERE error=?", (_UNDOING,)).fetchall():
                self._undo_interrupted(r["id"], r["tool"])
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        return len(stuck)

    def _fail(self, aid: UUID | str, tool: str, why: str) -> None:
        res = ToolResult(ok=False, summary=why)
        self._update(aid, status="failed", error=why, result_json=res.model_dump_json(), executed_utc=now())
        audit(
            self.conn,
            "system",
            "execute",
            tool=tool,
            action_id=str(aid),
            outcome="failed",
            detail={"reason": why},
        )

    def pending_twin(self, tool: str, args: dict[str, Any]) -> sqlite3.Row | None:
        """The waiting proposal with exactly these arguments, if any. Sealed arguments are compared decrypted."""
        want = args_hash(args)
        vault = self._vault()
        for r in self.conn.execute("SELECT * FROM actions WHERE tool=? AND status='proposed'", (tool,)):
            real = _unseal(r, vault)
            try:
                if args_hash(real["args"] if real else json.loads(r["args_json"])) == want:
                    return r  # type: ignore[no-any-return]
            except ValueError:
                continue
        return None

    def _undo_interrupted(self, aid: UUID | str, tool: str) -> None:
        """The undo token stays spent: a second undo could reverse something twice."""
        self._update(aid, error=UNDO_INTERRUPTED)
        audit(
            self.conn, "system", "undo", tool=tool, action_id=str(aid), outcome="failed",
            detail={"reason": UNDO_INTERRUPTED},
        )  # fmt: skip

    def pending(self) -> list[ActionRecord]:
        self.expire_old()
        return [
            _row_to_record(r, self._vault())
            for r in self.conn.execute("SELECT * FROM actions WHERE status='proposed' ORDER BY created_utc")
        ]

    def recent(self, limit: int = 100) -> list[ActionRecord]:
        self.expire_old()
        return [
            _row_to_record(r, self._vault())
            for r in self.conn.execute(
                "SELECT * FROM actions ORDER BY created_utc DESC, rowid DESC LIMIT ?", (limit,)
            )
        ]

    def decided_in(self, conversation_id: str, limit: int = 50) -> list[ActionRecord]:
        """Actions of one conversation that asked for an approval (still waiting, or decided since), oldest first.
        the Console redraws their cards with the outcome after a reload."""
        self.expire_old()
        rows = self.conn.execute(
            "SELECT * FROM (SELECT *, rowid AS rid FROM actions WHERE conversation_id=? AND (decided_utc IS NOT NULL "
            "OR status IN ('proposed','rejected','expired')) ORDER BY created_utc DESC, rowid DESC LIMIT ?) "
            "ORDER BY created_utc, rid",
            (conversation_id, limit),
        ).fetchall()
        return [_row_to_record(r, self._vault()) for r in rows]

    # ---- execution
    async def execute(self, aid: UUID | str, *, tainted: bool = False) -> ActionRecord:
        r = self.conn.execute("SELECT * FROM actions WHERE id=?", (str(aid),)).fetchone()
        rec = _row_to_record(r, self._vault())
        if (
            rec.status != "approved"
        ):  # only mark_approved may lead here: a rejected, withdrawn or expired action never runs
            raise ActionError(f"action is {rec.status}")
        tool = self.registry.get(rec.tool)
        if tool is None:
            raise ActionError("unknown tool")
        s = self.settings.get_sync()
        d = decide(tool.spec, kill_switch=s.kill_switch, sources=s.sources, tainted=tainted)
        if d.refused:
            self._update(aid, status="failed", error=d.reason, executed_utc=now())
            audit(
                self.conn,
                "system",
                "refused",
                tool=rec.tool,
                action_id=str(aid),
                outcome="refused",
                detail={"reason": d.reason},
            )
            res = ToolResult(ok=False, summary=f"Refused: {d.reason}")
            self._update(aid, result_json=res.model_dump_json())
            return self.get(aid)
        args_raw = self._pending_args.pop(str(aid), None)
        if args_raw is None:
            # after a restart a health row holds only a hash, and a sealed one is unreadable while the vault is locked
            if set(rec.args) == {"sha256"} or (
                r["args_enc"] is not None and rec.args.get("withheld") is True
            ):
                self._fail(aid, rec.tool, ARGS_LOST)
                return self.get(aid)
            args_raw = rec.args
        claim = self.conn.execute(
            "UPDATE actions SET status='running' WHERE id=? AND status='approved'", (str(aid),)
        )
        if claim.rowcount != 1:  # someone else ran or closed it since the read above
            raise ActionError(f"action is {self.get(aid).status}")
        ctx = Ctx(turn_id=rec.turn_id, idempotency_key=r["idempotency_key"], tainted=False, env=self.env)
        try:
            args = tool.spec.args_model.model_validate(args_raw)
            res = await asyncio.wait_for(tool.run(args, ctx), tool.spec.timeout_s)
        except TimeoutError:
            res = ToolResult(ok=False, summary=describe_failure(TimeoutError(), tool.spec.source, rec.tool))
        except Exception as exc:
            res = ToolResult(ok=False, summary=describe_failure(exc, tool.spec.source, rec.tool))
        except BaseException:  # cancelled (shutdown, a dropped request): the outcome is unknown
            with suppress(sqlite3.Error):  # database already closed: the next start closes the row
                self._fail(aid, rec.tool, INTERRUPTED)
            raise
        undo = res.undo.model_dump_json() if res.undo else None
        # health results are not persisted beyond the summary
        stored = res.model_copy(update={"data": None})
        if rec.tool in VAULT_SEALED_ARGS and self._vault() is not None and res.ok:
            stored = stored.model_copy(
                update={"summary": f"Remembered (text withheld, {len(str(args_raw.get('text', '')))} chars)"}
            )
        self._update(
            aid,
            status="succeeded" if res.ok else "failed",
            result_json=stored.model_dump_json(),
            undo_json=undo,
            executed_utc=now(),
            error=None if res.ok else res.summary[:200],
        )
        audit(
            self.conn,
            "assistant",
            "execute",
            tool=rec.tool,
            action_id=str(aid),
            outcome="ok" if res.ok else "failed",
        )
        self._remembered(rec.tool, args_raw, res.ok)
        if res.ok and self.on_event and r["conversation_id"] != ROUTINES_CID:
            self.on_event("action_succeeded", {"tool": rec.tool})
        return self.get(aid)

    async def run_now(
        self,
        turn_id: UUID,
        conversation_id: str | None,
        tool_name: str,
        args: BaseModel,
        *,
        tainted: bool,
        actor: str = "assistant",
    ) -> tuple[ActionRecord, ToolResult]:
        """LOW tier: record, run, log. Returns the record and the full result (with data) for the model."""
        tool = self.registry.get(tool_name)
        assert tool is not None
        rec = self.create(
            turn_id,
            conversation_id,
            tool_name,
            args.model_dump(),
            tool.preview(args),
            RiskTier.LOW,
            "running",
        )
        ctx = Ctx(turn_id=turn_id, idempotency_key=str(rec.id), tainted=tainted, env=self.env)
        try:
            res = await asyncio.wait_for(tool.run(args, ctx), tool.spec.timeout_s)
        except TimeoutError:
            res = ToolResult(ok=False, summary=describe_failure(TimeoutError(), tool.spec.source, rec.tool))
        except Exception as exc:
            res = ToolResult(ok=False, summary=describe_failure(exc, tool.spec.source, rec.tool))
        except BaseException:
            with suppress(sqlite3.Error):  # database already closed: the next start closes the row
                self._fail(rec.id, tool_name, INTERRUPTED)
            raise
        undo = res.undo.model_dump_json() if res.undo else None
        stored_res = res.model_copy(update={"data": None})
        if tool_name in VAULT_SEALED_ARGS and self._vault() is not None and res.ok:
            stored_res = stored_res.model_copy(
                update={
                    "summary": f"Remembered (text withheld, {len(str(args.model_dump().get('text', '')))} chars)"
                }
            )
        self._update(
            rec.id,
            status="succeeded" if res.ok else "failed",
            result_json=stored_res.model_dump_json(),
            undo_json=undo,
            executed_utc=now(),
            error=None if res.ok else res.summary[:200],
        )
        audit(
            self.conn,
            actor,
            "execute",
            tool=tool_name,
            action_id=str(rec.id),
            outcome="ok" if res.ok else "failed",
        )
        self._remembered(tool_name, args.model_dump(), res.ok)
        if res.ok and self.on_event:
            self.on_event("action_succeeded", {"tool": tool_name})
        return self.get(rec.id), res

    def reject(self, aid: UUID, *, actor: str = "user", event: str = "reject") -> ActionRecord:
        rec = self.get(aid)
        if rec.status != "proposed":
            raise ActionError(f"action is {rec.status}")
        cur = self.conn.execute(  # conditional: an approval that won a race (another process) must not be overwritten
            "UPDATE actions SET status='rejected', decided_utc=? WHERE id=? AND status='proposed'",
            (now(), str(aid)),
        )
        if cur.rowcount != 1:
            raise ActionError(f"action is {self.get(aid).status}")
        self._pending_args.pop(str(aid), None)
        audit(self.conn, actor, event, tool=rec.tool, action_id=str(aid), outcome="rejected")
        return self.get(aid)

    def mark_approved(self, aid: UUID | str, challenge_id: str | None = None) -> None:
        """proposed -> approved with a conditional UPDATE; with `challenge_id` the voice challenge goes open ->
        approved in the same transaction. Whoever loses the race gets an ActionError and nothing runs."""
        self.expire_old()
        rec = self.get(aid)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "UPDATE actions SET status='approved', decided_utc=? WHERE id=? AND status='proposed'",
                (now(), str(aid)),
            )
            if cur.rowcount != 1:
                raise ActionError(f"action is {self.get(aid).status}")
            if challenge_id is not None:
                ch = self.conn.execute(
                    "UPDATE approval_challenges SET state='approved' WHERE id=? AND state='open'",
                    (challenge_id,),
                )
                if ch.rowcount != 1:
                    raise ActionError("the voice challenge is no longer open")
            audit(self.conn, "user", "approve", tool=rec.tool, action_id=str(aid), outcome="approved")
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    async def undo(self, aid: UUID) -> ActionRecord:
        """Undo one action; ActionError when it was not (fully) undone."""
        rec, res = await self.undo_result(aid)
        if not res.ok:
            raise ActionError(res.summary)
        return rec

    async def undo_result(self, aid: UUID) -> tuple[ActionRecord, ToolResult]:
        """The same with the tool's own result, which says what was really undone. When it is not ok, the action can be
        undone again: with the token the tool returned (only the steps that are left), else with the same one."""
        r = self.conn.execute("SELECT * FROM actions WHERE id=?", (str(aid),)).fetchone()
        if r is None:
            raise ActionError("no such action", 404)
        if r["status"] != "succeeded" or not r["undo_json"]:
            raise ActionError("this action cannot be undone")
        token = UndoToken.model_validate_json(r["undo_json"])
        if token.expires_utc < now():
            raise ActionError("undo window has expired", 410)
        tool = self.registry.get(r["tool"])
        if tool is None:
            raise ActionError("unknown tool")
        ctx = Ctx(turn_id=UUID(r["turn_id"]), idempotency_key=str(uuid4()), tainted=False, env=self.env)
        # claim the undo atomically: only one concurrent caller sees rowcount 1
        claim = self.conn.execute(
            "UPDATE actions SET undo_json=NULL, error=? WHERE id=? AND status='succeeded' AND undo_json=?",
            (_UNDOING, str(aid), r["undo_json"]),
        )
        if claim.rowcount != 1:
            raise ActionError("undo already in progress or done", 409)
        try:
            res = await tool.undo(token, ctx)
        except Exception as exc:
            self.conn.execute(
                "UPDATE actions SET undo_json=?, error=NULL WHERE id=?", (r["undo_json"], str(aid))
            )
            raise ActionError(f"undo failed: {type(exc).__name__}", 502) from exc
        except BaseException:
            with suppress(sqlite3.Error):  # database already closed: the next start closes the row
                self._undo_interrupted(aid, r["tool"])
            raise
        if res.ok:
            self._update(aid, status="undone", undo_json=None, error=None)
        else:
            again = res.undo.model_dump_json() if res.undo is not None else r["undo_json"]
            self.conn.execute("UPDATE actions SET undo_json=?, error=NULL WHERE id=?", (again, str(aid)))
        audit(
            self.conn,
            "user",
            "undo",
            tool=r["tool"],
            action_id=str(aid),
            outcome="ok" if res.ok else "failed",
        )
        return self.get(aid), res


class ApprovalsImpl:
    def __init__(self, store: ActionStore) -> None:
        self.store = store
        self.on_decided: Any = None  # voice approvals: a decision by any channel ends that action's challenge

    async def pending(self) -> list[ActionRecord]:
        return self.store.pending()

    async def approve(
        self, action_id: UUID, *, via: str = "click", challenge_id: str | None = None
    ) -> ActionRecord:
        self.store.mark_approved(action_id, challenge_id)
        audit(
            self.store.conn, "user", "approval.decided", action_id=str(action_id), outcome="approved",
            detail={"via": via},
        )  # fmt: skip
        if self.on_decided is not None:
            self.on_decided(str(action_id))
        return await self.store.execute(action_id)

    async def reject(self, action_id: UUID, *, actor: str = "user", event: str = "reject") -> ActionRecord:
        rec = self.store.reject(action_id, actor=actor, event=event)
        if self.on_decided is not None:
            self.on_decided(str(action_id))
        return rec


class ActionLogImpl:
    def __init__(self, store: ActionStore) -> None:
        self.store = store

    async def recent(self, limit: int = 100) -> list[ActionRecord]:
        return self.store.recent(limit)

    async def undo(self, action_id: UUID) -> ActionRecord:
        return await self.store.undo(action_id)
