"""The typed objects that flow through the agent loop.

Keeping these as pydantic models (not loose dicts) means every boundary in the
system is validated. A malformed tool call from the model becomes a clean
validation error we can feed back as an observation, not a crash deep in the
runtime.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """The model's request to run one tool with some arguments.

    `args` is left as a free-form dict here; the registry validates it against
    the specific tool's typed schema before the tool ever runs. That two-step
    (parse the call, then validate the args) is deliberate: it lets us return a
    helpful error for a bad-arguments case instead of refusing the call wholesale.
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class AgentAction(BaseModel):
    """One decision from the model on a single step.

    Exactly one of two things happens each step:
    * the model emits a `tool_call` (kind="act"), or
    * the model emits a `final` answer (kind="final") and the loop stops.
    """

    kind: Literal["act", "final"]
    thought: str = ""
    tool_call: ToolCall | None = None
    final: str | None = None


class Observation(BaseModel):
    """The result of running a tool, fed back to the model on the next step."""

    tool: str
    ok: bool
    content: str


class Step(BaseModel):
    """A single think-act-observe cycle, recorded for the transcript.

    The full list of steps is the agent's audit trail: what it thought, what it
    did, and what it saw. Being able to print this is most of what makes an
    agent debuggable.
    """

    index: int
    thought: str
    action: AgentAction
    observation: Observation | None = None


class AgentResult(BaseModel):
    """What the runtime returns when the loop ends."""

    task: str
    answer: str
    steps: list[Step]
    stopped_reason: Literal["final", "step_cap"]
