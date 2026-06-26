"""The agent runtime: the plan/act/observe (ReAct) loop.

This is the heart of the project. The pattern is ReAct (Reason + Act):

  1. The provider looks at the task + transcript and decides one thing:
     either call a tool (with args) or give a final answer.
  2. If it called a tool, the runtime runs it through the registry (which
     validates args and enforces the sandbox) and records the observation.
  3. The observation is appended to the transcript and we go back to step 1.

The loop ends when the model emits a final answer OR we hit `max_steps`. The
step cap is non-negotiable: it guarantees termination no matter how confused or
adversarial the model is. The runtime is the *trusted* code; the model's output
is *untrusted* input that we validate at every boundary.
"""

from __future__ import annotations

from .config import Settings
from .models import AgentResult, Step
from .providers import Provider, build_provider
from .tools import Registry, build_registry


class Agent:
    def __init__(
        self,
        settings: Settings,
        registry: Registry | None = None,
        provider: Provider | None = None,
    ) -> None:
        self.settings = settings
        # Dependency injection: tests pass their own registry/provider. By
        # default we build them from config, the same swap-by-env-var idea used
        # throughout the project.
        self.registry = registry or build_registry(settings.sandbox_dir)
        self.provider = provider or build_provider(settings)

    def run(self, task: str) -> AgentResult:
        history: list[Step] = []

        for index in range(self.settings.max_steps):
            action = self.provider.decide(task, self.registry, history)

            # The model decided it is done.
            if action.kind == "final":
                history.append(Step(index=index, thought=action.thought, action=action))
                return AgentResult(
                    task=task,
                    answer=action.final or "",
                    steps=history,
                    stopped_reason="final",
                )

            # Otherwise it asked to run a tool. The registry validates the tool
            # name (allowlist) and the arguments (typed schema), and enforces the
            # path sandbox, returning an Observation either way. A bad call is
            # never fatal: the error observation is fed back and the model can
            # adjust on the next step.
            call = action.tool_call
            assert call is not None  # kind == "act" guarantees this
            observation = self.registry.run(call.tool, call.args)
            history.append(
                Step(
                    index=index,
                    thought=action.thought,
                    action=action,
                    observation=observation,
                )
            )

        # We never returned a final answer within the budget. Stop cleanly and
        # report why, rather than looping forever.
        return AgentResult(
            task=task,
            answer="Step limit reached before a final answer was produced.",
            steps=history,
            stopped_reason="step_cap",
        )
