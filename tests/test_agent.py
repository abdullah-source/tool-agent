import pytest

from agent.config import Settings
from agent.loop import Agent
from agent.models import AgentAction, ToolCall
from agent.tools import build_registry, safe_calculate


def make_settings(tmp_path, **kw):
    kw.setdefault("max_steps", 8)
    return Settings(provider="stub", sandbox_dir=tmp_path, **kw)


# --- the safety boundary --------------------------------------------------- #


def test_path_allowlist_blocks_escape(tmp_path):
    reg = build_registry(tmp_path)
    obs = reg.run("read_file", {"path": "../../etc/passwd"})
    assert obs.ok is False
    assert "escape" in obs.content.lower() or "refused" in obs.content.lower()


def test_unknown_tool_is_refused(tmp_path):
    reg = build_registry(tmp_path)
    obs = reg.run("delete_everything", {})
    assert obs.ok is False
    assert "unknown tool" in obs.content.lower()


def test_calculator_is_not_code_execution():
    # Arithmetic works...
    assert safe_calculate("12 * (3 + 4)") == 84.0
    # ...but anything that is not pure arithmetic is rejected, so "calculate"
    # can never become "run Python".
    for bad in ["__import__('os')", "open('x')", "1 if True else 2", "a + 1"]:
        with pytest.raises(Exception):
            safe_calculate(bad)


def test_bad_arguments_become_an_error_observation_not_a_crash(tmp_path):
    reg = build_registry(tmp_path)
    obs = reg.run("calculator", {"wrong_field": "1+1"})  # missing 'expression'
    assert obs.ok is False
    assert "invalid arguments" in obs.content.lower()


# --- the loop -------------------------------------------------------------- #


def test_agent_solves_arithmetic_end_to_end(tmp_path):
    agent = Agent(make_settings(tmp_path))
    result = agent.run("what is 12 * (3 + 4)?")
    assert result.stopped_reason == "final"
    assert result.answer.strip() == "84"
    # It actually used the calculator tool, not guesswork.
    assert any(s.action.tool_call and s.action.tool_call.tool == "calculator" for s in result.steps)


def test_agent_reads_a_file_in_the_sandbox(tmp_path):
    (tmp_path / "notes.txt").write_text("hello from the sandbox", encoding="utf-8")
    agent = Agent(make_settings(tmp_path))
    result = agent.run("read the file notes.txt")
    assert result.stopped_reason == "final"
    assert "hello from the sandbox" in result.answer


def test_step_cap_guarantees_termination(tmp_path):
    # An adversarial provider that never finalizes must still terminate at the cap.
    class NeverFinishes:
        name = "never"

        def decide(self, task, registry, history) -> AgentAction:
            return AgentAction(
                kind="act",
                thought="loop forever",
                tool_call=ToolCall(tool="calculator", args={"expression": "1+1"}),
            )

    agent = Agent(make_settings(tmp_path, max_steps=5), provider=NeverFinishes())
    result = agent.run("spin")
    assert result.stopped_reason == "step_cap"
    assert len(result.steps) == 5
