"""The model-provider abstraction: how the agent gets its next decision.

The runtime does not know or care which model is behind the wheel. It hands the
provider the task, the tool catalog, and the transcript so far, and gets back
one `AgentAction` (either "run this tool with these args" or "here is the final
answer"). Two implementations live behind that one interface:

* StubProvider     - no API key, fully offline, deterministic. It follows a
  scripted policy good enough to solve the sample task, so the whole test suite
  runs free and reproducibly. This is the default.
* AnthropicProvider - calls Claude's Messages API over httpx. The key is read
  from the environment, never hardcoded. It asks the model to reply with a
  single JSON object describing its next action, then parses that.

This mirrors anchor-rag's provider abstraction: pick the provider with one env
var, and the runtime is unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from .models import AgentAction, Step, ToolCall
from .tools import Registry


class Provider(Protocol):
    name: str

    def decide(self, task: str, registry: Registry, history: list[Step]) -> AgentAction:
        """Return the next action given the task, tools, and transcript."""
        ...


# --------------------------------------------------------------------------- #
# The shared prompt. Both real and (conceptually) stub providers agree on this
# contract: think, then either act with one tool call or give the final answer,
# expressed as one JSON object.
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """You are a tool-using agent. You solve the task by reasoning \
one step at a time and calling tools. On each turn reply with EXACTLY one JSON \
object and nothing else, in one of these two shapes:

  {{"thought": "...", "action": "tool", "tool": "<name>", "args": {{...}}}}
  {{"thought": "...", "action": "final", "answer": "..."}}

Only use tools from this list:
{tools}

Rules:
- Use one tool per turn, then wait for its observation before the next step.
- When you have enough information, return action "final" with the answer.
- Do not invent tool names or file contents; rely on observations.
"""


def render_transcript(task: str, history: list[Step]) -> str:
    """Format the task and prior steps as the running user message."""
    lines = [f"Task: {task}", ""]
    for step in history:
        if step.action.tool_call:
            call = step.action.tool_call
            lines.append(f"Step {step.index}: called {call.tool} with {json.dumps(call.args)}")
        if step.observation:
            status = "ok" if step.observation.ok else "error"
            lines.append(f"  observation ({status}): {step.observation.content}")
    lines.append("")
    lines.append("What is your next step? Reply with one JSON object.")
    return "\n".join(lines)


def parse_action(text: str) -> AgentAction:
    """Pull the first JSON object out of the model's reply and type it.

    Real models sometimes wrap JSON in prose or code fences, so we extract the
    first balanced-looking object rather than assuming the whole reply is JSON.
    A parse failure raises, and the runtime turns that into a retry observation.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in model reply: {text!r}")
    data = json.loads(match.group(0))
    if data.get("action") == "final":
        return AgentAction(kind="final", thought=data.get("thought", ""), final=data.get("answer", ""))
    return AgentAction(
        kind="act",
        thought=data.get("thought", ""),
        tool_call=ToolCall(tool=data.get("tool", ""), args=data.get("args", {}) or {}),
    )


# --------------------------------------------------------------------------- #
# The offline stub policy.
# --------------------------------------------------------------------------- #


class StubProvider:
    """A deterministic, scripted policy. No model, no network, no key.

    It is intentionally simple: it reads the task text and picks the obvious
    tool, then reads the resulting observation to produce a final answer. It is
    not a general agent. Its job is to exercise the *whole loop* end to end
    (think -> act -> observe -> finish) so the tests are real and free.

    The policy:
    * if the task asks to read/show a file -> list_dir if no path is obvious,
      else read_file, then return the file's contents as the final answer;
    * if the task looks like arithmetic -> calculator, then return the result;
    * if the task asks to search/look up -> search, then return the stub result;
    * once it has any successful observation, it finalizes using it.
    """

    name = "stub"

    _FILENAME_RE = re.compile(r"[\w./-]+\.(?:txt|md|json|csv|py|log)")
    _MATH_RE = re.compile(r"^[\s\d+\-*/().%]+$")

    def decide(self, task: str, registry: Registry, history: list[Step]) -> AgentAction:
        last = history[-1] if history else None

        # If our previous tool call produced a usable observation, finalize.
        if last and last.observation and last.observation.ok:
            return AgentAction(
                kind="final",
                thought="I have the observation I need; answering.",
                final=last.observation.content,
            )

        lower = task.lower()

        # Arithmetic: pull the expression out of the task and compute it.
        expr = self._extract_expression(task)
        if expr is not None:
            return AgentAction(
                kind="act",
                thought="This is arithmetic; use the calculator.",
                tool_call=ToolCall(tool="calculator", args={"expression": expr}),
            )

        # File reading: prefer an explicit filename, else list the sandbox.
        if any(word in lower for word in ("read", "file", "contents", "show")):
            filename = self._FILENAME_RE.search(task)
            if filename:
                return AgentAction(
                    kind="act",
                    thought="The task names a file; read it.",
                    tool_call=ToolCall(tool="read_file", args={"path": filename.group(0)}),
                )
            return AgentAction(
                kind="act",
                thought="No filename given; list the sandbox first.",
                tool_call=ToolCall(tool="list_dir", args={"path": "."}),
            )

        if any(word in lower for word in ("list", "directory", "dir", "folder")):
            return AgentAction(
                kind="act",
                thought="List the sandbox directory.",
                tool_call=ToolCall(tool="list_dir", args={"path": "."}),
            )

        if any(word in lower for word in ("search", "look up", "find out", "who", "what is")):
            return AgentAction(
                kind="act",
                thought="Use the search tool.",
                tool_call=ToolCall(tool="search", args={"query": task}),
            )

        # Nothing matched and we have no observation: be honest.
        return AgentAction(
            kind="final",
            thought="No tool fits this task.",
            final="I do not have a tool that can handle this task.",
        )

    def _extract_expression(self, task: str) -> str | None:
        """Find an arithmetic sub-expression in the task, if any."""
        if self._MATH_RE.match(task.strip()) and any(c.isdigit() for c in task):
            return task.strip()
        # e.g. "what is 12 * (3 + 4)?" -> grab the math span.
        match = re.search(r"[\d][\d\s+\-*/().%]*[\d)]", task)
        if match and any(op in match.group(0) for op in "+-*/%"):
            return match.group(0).strip()
        return None


# --------------------------------------------------------------------------- #
# The real Anthropic provider (optional, needs a key).
# --------------------------------------------------------------------------- #


class AnthropicProvider:
    """Drive the loop with a real Claude model over httpx.

    We deliberately call the HTTP API directly rather than via an SDK: it is a
    smaller dependency surface and it makes the exact request visible. The key
    comes from settings (which read it from the environment); it is never in the
    source. Selecting this provider without a key raises immediately.
    """

    def __init__(self, api_key: str, model: str, max_tokens: int) -> None:
        if not api_key:
            raise ValueError("anthropic provider selected but AGENT_ANTHROPIC_API_KEY is unset")
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    def decide(self, task: str, registry: Registry, history: list[Step]) -> AgentAction:
        import httpx

        system = SYSTEM_PROMPT.format(tools=registry.describe())
        user = render_transcript(task, history)
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"]
        return parse_action(text)


def build_provider(settings) -> Provider:
    """Factory mirroring anchor-rag: provider chosen by config, not by code."""
    if settings.provider == "anthropic":
        return AnthropicProvider(
            settings.anthropic_api_key or "",
            settings.anthropic_model,
            settings.anthropic_max_tokens,
        )
    return StubProvider()
