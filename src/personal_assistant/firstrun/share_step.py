"""Wizard step "share": the explicit consent to give the Planner, Work and (asked separately) Vitalis the same model
host as the assistant (fresh-install E2E, D2). The files and the rules live in share_model.py."""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import urlsplit

from personal_assistant.firstrun import share_model
from personal_assistant.firstrun.steps import Ctx, StepResult, load_cfg
from personal_assistant.llm_url import check_llm_endpoint
from personal_assistant.security import advice_setup


def _config_root(env: Mapping[str, str]) -> object:
    from personal_assistant import paths

    return paths.user_config_home(env=env)


def step_share(ctx: Ctx) -> StepResult:
    ui, deps = ctx.ui, ctx.deps
    cfg, err = load_cfg(deps)
    if cfg is None:
        ui.say(
            "No model is set up for the assistant yet, so there is nothing to share (`pa setup --step model` first)."
        )
        return StepResult("skipped", "no model")
    host = urlsplit(cfg.base_url).hostname or "?"
    label = advice_setup.host_label(check_llm_endpoint(cfg.base_url))
    ui.say(
        "The Planner, Work and Vitalis use a model of their own to turn your notes into tasks and reminders. On a new "
        "install they have none, so notes are saved but not structured."
    )
    ui.say(
        f"I can give them the same model you chose for the assistant: {host} ({label}), model {cfg.model or '(default)'}. "
        "Each app then sends its own prompts (your notes, task titles) to that host. I write a private copy of the "
        "settings (mode 0600) into each app's own config folder; the key is never shown."
    )
    chosen: set[str] = set()
    if ui.confirm(f"Share the same model host ({host}) with the Planner and Work?", default=False):
        chosen |= {"planner", "work"}
    if ui.confirm(
        f"Share it with Vitalis too? Its prompts carry your health notes, which would then go to {host}.",
        default=False,
    ):
        chosen.add("vitalis")
    if not chosen:
        share_model.save_consent(set(), cfg)
        ui.say("Not shared. Change it later with `pa setup --step share`.")
        return StepResult("skipped", "not shared")
    share_model.save_consent(chosen, cfg)
    root = _config_root(deps.env)
    names = {"planner": "Planner", "work": "Work", "vitalis": "Vitalis"}
    for sid in sorted(chosen):
        res = share_model.write_for(sid, root, cfg)  # type: ignore[arg-type]
        if res == "own":
            ui.say(f"{names[sid]} already has its own model settings; I left them alone.")
        elif res in {"shared", "same"}:
            ui.say(f"{names[sid]}: shared (restart it to pick it up; `pa console up` keeps it in step).")
        else:
            ui.say(f"{names[sid]}: not written ({res}).")
    return StepResult("done")
