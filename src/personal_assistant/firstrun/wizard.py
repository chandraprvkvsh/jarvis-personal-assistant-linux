"""Runs the steps in order, remembers progress, stops cleanly on Ctrl-C or end of input."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from personal_assistant.firstrun import files, share_step, steps
from personal_assistant.firstrun.deps import Deps
from personal_assistant.firstrun.ui import UI, Aborted


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    fn: Callable[[steps.Ctx], steps.StepResult]
    interactive: bool  # needs the keyboard: refused when there is no terminal
    remember: bool  # a finished run is not asked again


STEPS: list[Step] = [
    Step("environment", "Check Python, the database and the vault", steps.step_environment, False, False),
    Step("model", "Choose the model endpoint", steps.step_model, True, False),
    Step("share", "Share the model with the Planner, Work and Vitalis", share_step.step_share, True, True),
    Step("region", "Helpline region", steps.step_region, True, False),
    Step("login", "Sign in to the console", steps.step_login, False, False),
    Step("advice", "Advice setup (health and relationship context)", steps.step_advice, True, True),
    Step("services", "Which services run in the background", steps.step_services, False, False),
    Step("voice", "Voice", steps.step_voice, True, True),
    Step("autostart", "Start at login", steps.step_autostart, False, False),
    Step("summary", "Summary", steps.step_summary, False, False),
]
STEP_IDS = [s.id for s in STEPS]


@dataclass
class WizardReport:
    results: dict[str, steps.StepResult] = field(default_factory=dict)
    exit_code: int = 0


def run_wizard(ui: UI, deps: Deps, *, only: str | None = None, again: bool = False) -> WizardReport:
    if only is not None and only not in STEP_IDS:
        raise ValueError(f"unknown step {only!r}; steps are: {', '.join(STEP_IDS)}")
    rep = WizardReport()
    state = files.load_state()
    ctx = steps.Ctx(ui, deps, explicit=only is not None)
    selected = [s for s in STEPS if only in (None, s.id)]
    if not ui.interactive and any(s.interactive for s in selected):
        ui.say(
            "pa setup needs a terminal to ask you questions (model, region, consent, voice), so those steps are refused "
            "and nothing is changed for them. Run `pa setup` in a terminal, or use `pa setup --check` to see what is ready."
        )
    try:
        for step in selected:
            ui.say()
            ui.say(f"Step {STEP_IDS.index(step.id) + 1} of {len(STEPS)}: {step.title}")
            if step.interactive and not ui.interactive:
                res = steps.StepResult("refused", "needs a terminal")
                ui.say("Refused: this step needs a terminal.")
            elif step.remember and not again and only is None and state["steps"].get(step.id) == "done":
                res = steps.StepResult("already", "decided earlier")
                ui.say("Already decided earlier (run `pa setup --step " + step.id + "` to change it).")
            else:
                try:
                    res = step.fn(ctx)
                except (KeyboardInterrupt, Aborted):
                    raise
                except AssertionError:
                    raise
                except Exception as exc:  # noqa: BLE001 - one step failing must not hide the rest; type only, never the message
                    res = steps.StepResult("failed", type(exc).__name__)
                    ui.say(
                        f"This step failed ({type(exc).__name__}). Nothing secret was logged; run `pa setup --step {step.id}` to retry."
                    )
            rep.results[step.id] = res
            if res.status in {"done", "already"}:
                state["steps"][step.id] = "done"
            files.save_state(state)
    except (KeyboardInterrupt, Aborted):
        ui.say()
        ui.say("Stopped. Your progress is saved; run `pa setup` again to resume where you left off.")
        files.save_state(state)
        rep.exit_code = 130
        return rep
    if any(r.status == "refused" for r in rep.results.values()):
        rep.exit_code = 2
    elif any(r.status == "failed" for r in rep.results.values()):
        rep.exit_code = 1
    return rep
