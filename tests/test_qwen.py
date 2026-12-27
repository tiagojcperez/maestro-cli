from __future__ import annotations

from pathlib import Path

import pytest

from maestro_cli.doctor import run_doctor
from maestro_cli.loader import load_plan
from maestro_cli.models import EngineName, PlanDefaults, PlanSpec, QWEN_MODELS, TaskSpec
from maestro_cli.runners import (
    _ENV_ALLOWLIST,
    _CostAndTokens,
    _estimate_cost_from_tokens,
    _extract_cost_from_log,
    _load_qwen_pricing_table,
    _resolve_model_for_pricing,
    build_command,
)


def _write_plan(tmp_path: Path, content: str) -> Path:
    plan_file = tmp_path / "plan.yaml"
    plan_file.write_text(content, encoding="utf-8")
    return plan_file


class TestQwenModels:
    def test_qwen_in_engine_name(self) -> None:
        assert "qwen" in EngineName.__args__

    def test_qwen_models_aliases(self) -> None:
        assert "coder" in QWEN_MODELS
        assert "coder-turbo" in QWEN_MODELS
        assert "max" in QWEN_MODELS
        assert "plus" in QWEN_MODELS
        assert "qwq" in QWEN_MODELS

    def test_plan_defaults_has_qwen(self) -> None:
        defaults = PlanDefaults()
        assert hasattr(defaults, "qwen")


class TestQwenLoader:
    def test_qwen_engine_valid(self, tmp_path: Path) -> None:
        plan_file = _write_plan(
            tmp_path,
            """\
version: 1
name: test-plan
tasks:
  - id: t1
    engine: qwen
    prompt: "Do something"
""",
        )
        plan = load_plan(plan_file)
        assert plan.tasks[0].engine == "qwen"

    def test_qwen_defaults_parsed(self, tmp_path: Path) -> None:
        plan_file = _write_plan(
            tmp_path,
            """\
version: 1
name: test-plan
defaults:
  qwen:
    model: coder
tasks:
  - id: t1
    engine: qwen
    prompt: "Do something"
""",
        )
        plan = load_plan(plan_file)
        assert plan.defaults.qwen.model == "coder"

    def test_qwen_defaults_args(self, tmp_path: Path) -> None:
        plan_file = _write_plan(
            tmp_path,
            """\
version: 1
name: test-plan
defaults:
  qwen:
    args: ["--yolo", "--foo"]
tasks:
  - id: t1
    engine: qwen
    prompt: "Do something"
""",
        )
        plan = load_plan(plan_file)
        assert isinstance(plan.defaults.qwen.args, list)
        assert plan.defaults.qwen.args == ["--yolo", "--foo"]


class TestQwenRunner:
    def _make_plan(self, **kwargs) -> PlanSpec:
        return PlanSpec(version=1, name="p", defaults=PlanDefaults(**kwargs), tasks=[])

    def test_build_command_qwen(self, monkeypatch) -> None:
        monkeypatch.setattr("maestro_cli.runners._resolve_executable", lambda x: [x])
        plan = self._make_plan()
        task = TaskSpec(id="t", engine="qwen", prompt="Do stuff")
        cmd, shell = build_command(plan, task, Path("/tmp"))
        assert cmd[0] == "qwen"
        assert "--prompt" in cmd
        assert not shell

    def test_qwen_model_alias_resolved(self, monkeypatch) -> None:
        monkeypatch.setattr("maestro_cli.runners._resolve_executable", lambda x: [x])
        plan = self._make_plan()
        task = TaskSpec(id="t", engine="qwen", model="coder", prompt="Do stuff")
        cmd, _ = build_command(plan, task, Path("/tmp"))
        idx = cmd.index("--model")
        assert cmd[idx + 1] == "qwen3.7-plus"

    def test_qwen_plus_alias_resolved(self, monkeypatch) -> None:
        monkeypatch.setattr("maestro_cli.runners._resolve_executable", lambda x: [x])
        plan = self._make_plan()
        task = TaskSpec(id="t", engine="qwen", model="plus", prompt="Do stuff")
        cmd, _ = build_command(plan, task, Path("/tmp"))
        idx = cmd.index("--model")
        assert cmd[idx + 1] == "qwen3.7-plus"

    def test_qwen_yolo_profile(self, monkeypatch) -> None:
        monkeypatch.setattr("maestro_cli.runners._resolve_executable", lambda x: [x])
        plan = self._make_plan()
        task = TaskSpec(id="t", engine="qwen", prompt="Do stuff")
        cmd, _ = build_command(plan, task, Path("/tmp"), execution_profile="yolo")
        assert "--yolo" in cmd

    def test_qwen_env_allowlist(self) -> None:
        assert "DASHSCOPE_API_KEY" in _ENV_ALLOWLIST


class TestQwenDoctor:
    def test_doctor_checks_qwen(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("maestro_cli.doctor.shutil.which", lambda _name: None)
        results = run_doctor(run_dir=str(tmp_path / "runs"), json_output=False)
        check_names = [name for name, _, _ in results]
        assert any("qwen" in name for name in check_names)

    def test_doctor_probes_the_qwen_executable(self, tmp_path: Path, monkeypatch) -> None:
        # The Qwen Code npm package installs `qwen`; it has never shipped `qwen-code`.
        monkeypatch.setattr(
            "maestro_cli.doctor.shutil.which",
            lambda name: "/usr/bin/qwen" if name == "qwen" else None,
        )
        results = run_doctor(run_dir=str(tmp_path / "runs"), json_output=False)
        qwen = [result for result in results if result[0] == "engine_qwen"]
        assert qwen == [("engine_qwen", "found: /usr/bin/qwen", "ok")]


class TestQwenPricing:
    @pytest.mark.parametrize("alias, model", [
        ("coder", "qwen3.7-plus"),
        ("coder-turbo", "qwen3.8-flash"),
        ("flash", "qwen3.8-flash"),
        ("max", "qwen4-max"),
        ("plus", "qwen3.7-plus"),
        ("qwq", "qwen3.8-max"),
    ])
    def test_every_alias_has_a_price(self, alias: str, model: str) -> None:
        assert _resolve_model_for_pricing("qwen", alias, []) == model
        assert model in _load_qwen_pricing_table()

    def test_cache_hits_bill_at_a_tenth_of_input(self) -> None:
        for model, (input_rate, cached_rate, _output) in _load_qwen_pricing_table().items():
            if model != "default":
                assert cached_rate == pytest.approx(input_rate / 10)

    def test_alias_cost_uses_its_own_row(self) -> None:
        cost = _estimate_cost_from_tokens(
            model=_resolve_model_for_pricing("qwen", "max", []) or "",
            input_tokens=1_000_000,
            cached_tokens=0,
            output_tokens=1_000_000,
            pricing=_load_qwen_pricing_table(),
        )
        assert cost == pytest.approx(1.5 + 4.5)


class TestQwenLogDetection:
    @staticmethod
    def _detected_engine(tmp_path: Path, monkeypatch, command: str) -> str | None:
        seen: list[str | None] = []

        def _fake(_path: Path, engine: str | None = None) -> _CostAndTokens:
            seen.append(engine)
            return _CostAndTokens()

        monkeypatch.setattr("maestro_cli.runners._extract_cost_and_tokens_from_log", _fake)
        log = tmp_path / "t.log"
        log.write_text(f"{command}\n", encoding="utf-8")
        _extract_cost_from_log(log)
        return seen[0]

    @pytest.mark.parametrize("command", [
        "command=qwen --model coder --prompt hi",
        "command=/usr/local/bin/qwen --prompt hi",
        "command=C:\\npm\\qwen.cmd --prompt hi",
        "command=node C:/npm/node_modules/@qwen-code/qwen-code/cli-entry.js --prompt hi",
        "command=qwen-code --prompt hi",
    ])
    def test_qwen_commands_are_detected(self, tmp_path: Path, monkeypatch, command: str) -> None:
        assert self._detected_engine(tmp_path, monkeypatch, command) == "qwen"

    @pytest.mark.parametrize("command, engine", [
        ("command=ollama run qwen3", "ollama"),
        ("command=qwen3 --prompt hi", None),
        ("command=", None),
    ])
    def test_other_commands_are_not_qwen(
        self, tmp_path: Path, monkeypatch, command: str, engine: str | None,
    ) -> None:
        assert self._detected_engine(tmp_path, monkeypatch, command) == engine
