# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import argparse

import pytest

from personal_assistant.data.db import connect
from personal_assistant.rituals import cli as rituals_cli


def main(argv):
    """The `pa rituals` subcommands on their own parser (same registration `pa` uses), so these tests do not depend
    on the rest of the CLI importing cleanly."""
    parser = argparse.ArgumentParser(prog="pa")
    rituals_cli.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args))


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))


def test_cli_roundtrip_and_one_command_deletion(cli_env, capsys):
    assert main(["rituals", "date", "Mum", "birthday", "12", "24"]) == 0
    assert main(["rituals", "pref", "Mum", "likes", "marigolds"]) == 0
    assert main(["rituals", "appreciate", "thanks for calling", "--name", "Mum"]) == 0
    assert main(["rituals", "moment", "called Mum", "--name", "Mum"]) == 0
    assert main(["rituals", "ifthen", "when home", "call Mum", "--name", "Mum"]) == 0
    capsys.readouterr()
    assert main(["rituals", "people"]) == 0
    assert "Mum" in capsys.readouterr().out
    assert main(["rituals", "forget", "Mum"]) == 1  # needs --yes
    assert "--yes" in capsys.readouterr().err
    assert main(["rituals", "forget", "Mum", "--yes"]) == 0
    from personal_assistant import paths

    conn = connect(paths.db_path())
    for t in ("rel_people", "rel_dates", "rel_prefs", "rel_appreciations", "rel_moments", "rel_ifthen"):
        assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0


def test_cli_decision_and_calibration(cli_env, capsys):
    assert (
        main(
            [
                "rituals",
                "decide",
                "Hire now",
                "--options",
                "hire,wait",
                "--confidence",
                "70",
                "--check-back",
                "2027-06-10",
            ]
        )
        == 0
    )
    assert main(["rituals", "calibration"]) == 0
    assert "too few decisions yet" in capsys.readouterr().out
    assert (
        main(
            ["rituals", "decide", "x", "--options", "a", "--confidence", "100", "--check-back", "2027-06-10"]
        )
        == 1
    )


def test_cli_recovery_stays_off_without_thresholds(cli_env, capsys):
    assert main(["rituals", "recovery", "on"]) == 1
    assert "threshold" in capsys.readouterr().err.lower()
    assert main(["rituals", "recovery", "on", "--after-hour", "20", "--max-days", "5"]) == 0
    assert main(["rituals", "recovery", "off"]) == 0


def test_cli_due_lists_prompts(cli_env, capsys):
    assert main(["rituals", "due"]) == 0
