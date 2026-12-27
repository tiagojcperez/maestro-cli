"""Model catalogue refresh (2026-12-27): Claude 5.x aliases and IDs, GPT-6 family,
new effort levels, pricing rows and the CLI version probe in ``maestro doctor``."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from maestro_cli.doctor import _check_engine_cli_versions, _probe_cli_version
from maestro_cli.eval import _collect_judge_warnings
from maestro_cli.loader import load_plan
from maestro_cli.models import JudgeSpec
from maestro_cli.runners import (
    _estimate_cost_from_tokens,
    _load_claude_pricing_table,
    _resolve_claude_pricing_model,
)
from maestro_cli.suggest import _downgrade_model, _upgrade_model


def _plan(tmp_path: Path, task_yaml: str) -> Path:
    path = tmp_path / "plan.yaml"
    path.write_text(
        "version: 1\nname: catalogue\ntasks:\n" + task_yaml,
        encoding="utf-8",
    )
    return path


def _model_warnings(tmp_path: Path, engine: str, model: str) -> list[str]:
    plan = load_plan(_plan(
        tmp_path,
        f"  - id: t1\n    engine: {engine}\n    model: \"{model}\"\n"
        f"    prompt: hi\n    timeout_sec: 60\n",
    ))
    return [w for w in plan.validation_warnings if "may not be valid" in w]


class TestClaudeModelValidation:
    @pytest.mark.parametrize("model", [
        "fable", "best", "default", "opus[1m]", "sonnet[1m]", "opusplan[1m]",
        "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2",
        "claude-opus-4-8",
    ])
    def test_current_aliases_and_full_ids_do_not_warn(self, tmp_path: Path, model: str) -> None:
        assert _model_warnings(tmp_path, "claude", model) == []

    @pytest.mark.parametrize("engine", ["claude", "codex"])
    def test_model_auto_does_not_warn(self, tmp_path: Path, engine: str) -> None:
        # `auto` is resolved by routing.py at dispatch; it used to trip the
        # "may not be valid" warning on both engines.
        assert _model_warnings(tmp_path, engine, "auto") == []

    def test_unknown_model_still_warns(self, tmp_path: Path) -> None:
        warnings = _model_warnings(tmp_path, "claude", "gpt-6.2-sol")
        assert len(warnings) == 1
        assert "full model ID" in warnings[0]

    def test_judge_with_full_id_does_not_warn(self) -> None:
        warnings: list[str] = []
        _collect_judge_warnings(JudgeSpec(criteria=["ok"], model="claude-sonnet-5-6"), "judge", warnings)
        assert not any("not in known Claude models" in w for w in warnings)

    def test_judge_with_unknown_model_warns(self) -> None:
        warnings: list[str] = []
        _collect_judge_warnings(JudgeSpec(criteria=["ok"], model="gemini-pro"), "judge", warnings)
        assert any("not in known Claude models" in w for w in warnings)


class TestCodexCatalogue:
    @pytest.mark.parametrize("model", ["astra", "sol", "terra", "luna", "gpt-6.3-astra"])
    def test_gpt6_models_do_not_warn(self, tmp_path: Path, model: str) -> None:
        assert _model_warnings(tmp_path, "codex", model) == []

    @pytest.mark.parametrize("effort", ["max", "ultra", "persistent"])
    def test_gpt6_effort_levels_load(self, tmp_path: Path, effort: str) -> None:
        plan = load_plan(_plan(
            tmp_path,
            f"  - id: t1\n    engine: codex\n    model: sol\n    reasoning_effort: {effort}\n"
            f"    prompt: hi\n    timeout_sec: 60\n",
        ))
        assert plan.tasks[0].reasoning_effort == effort


class TestClaudePricing:
    @pytest.mark.parametrize("task_model,expected", [
        (None, None),
        ("", None),
        ("opus", "opus"),
        ("opus[1m]", "opus"),
        ("sonnet[1m]", "sonnet"),
        ("best", "opus"),
        ("default", "opus"),
        ("claude-opus-5-6", "claude-opus-5-6"),
    ])
    def test_resolve_pricing_model(self, task_model: str | None, expected: str | None) -> None:
        assert _resolve_claude_pricing_model(task_model, []) == expected

    @pytest.mark.parametrize("model,rates", [
        ("opus", (4.0, 0.20, 20.0)),
        ("sonnet", (2.0, 0.10, 10.0)),
        ("haiku", (0.10, 0.01, 0.50)),
        ("fable", (8.0, 0.20, 40.0)),
        ("claude-opus-4-8", (5.0, 0.50, 25.0)),
        ("claude-sonnet-4-6", (3.0, 0.30, 15.0)),
        ("claude-haiku-4-5", (1.0, 0.10, 5.0)),
    ])
    def test_table_rates(self, model: str, rates: tuple[float, float, float]) -> None:
        assert _load_claude_pricing_table()[model] == rates

    def test_full_id_gets_an_estimate(self) -> None:
        cost = _estimate_cost_from_tokens(
            model="claude-opus-5-6",
            input_tokens=1_000_000, cached_tokens=0, output_tokens=1_000_000,
            pricing=_load_claude_pricing_table(),
        )
        assert cost == pytest.approx(24.0)


class TestModelLadders:
    @pytest.mark.parametrize("model,expected", [
        ("fable", "opus"),
        ("claude-fable-5-2", "opus"),
        ("opus", "sonnet"),
        ("astra", "sol"),
        ("gpt-6.2-sol", "luna"),
        ("luna", None),
    ])
    def test_downgrade(self, model: str, expected: str | None) -> None:
        assert _downgrade_model(model) == expected

    @pytest.mark.parametrize("model,expected", [
        ("haiku", "sonnet"),
        ("luna", "sol"),
        ("sol", "astra"),
        ("astra", None),
        ("fable", None),
    ])
    def test_upgrade(self, model: str, expected: str | None) -> None:
        assert _upgrade_model(model) == expected


def _fake_cli(
    monkeypatch: Any,
    outputs: dict[str, str],
    *,
    raise_for: set[str] | None = None,
) -> None:
    """Pretend ``outputs`` keys are on PATH and print the given ``--version``."""
    raise_for = raise_for or set()
    monkeypatch.setattr(
        "maestro_cli.doctor.shutil.which",
        lambda name: f"/bin/{name}" if name in outputs or name in raise_for else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        name = Path(cmd[0]).name
        if name in raise_for:
            raise subprocess.TimeoutExpired(cmd, 15)
        return subprocess.CompletedProcess(cmd, 0, stdout=outputs[name], stderr="")

    monkeypatch.setattr("maestro_cli.doctor.subprocess.run", fake_run)


class TestDoctorCliVersions:
    def test_old_codex_warns(self, monkeypatch: Any) -> None:
        _fake_cli(monkeypatch, {"codex": "codex-cli 0.118.0\n"})
        [result] = _check_engine_cli_versions()
        assert result["check"] == "engine_codex_version"
        assert result["status"] == "warn"
        assert "0.159.0" in result["detail"]
        assert "npm install -g @openai/codex@latest" in result["detail"]

    def test_current_codex_and_claude(self, monkeypatch: Any) -> None:
        _fake_cli(monkeypatch, {
            "codex": "codex-cli 0.180.0\n",
            "claude": "2.1.358 (Claude Code)\n",
        })
        results = _check_engine_cli_versions()
        assert [(r["check"], r["status"]) for r in results] == [
            ("engine_codex_version", "ok"),
            ("engine_claude_version", "info"),
        ]
        assert results[1]["detail"] == "Claude Code 2.1.358"

    def test_missing_clis_report_nothing(self, monkeypatch: Any) -> None:
        _fake_cli(monkeypatch, {})
        assert _check_engine_cli_versions() == []

    def test_unparseable_version_is_skipped(self, monkeypatch: Any) -> None:
        _fake_cli(monkeypatch, {"codex": "codex (dev build)\n"})
        assert _probe_cli_version("codex") is None

    def test_probe_failure_is_skipped(self, monkeypatch: Any) -> None:
        _fake_cli(monkeypatch, {}, raise_for={"codex"})
        assert _probe_cli_version("codex") is None
