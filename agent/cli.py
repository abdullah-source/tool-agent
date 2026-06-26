"""Run the agent on a task and print its reasoning transcript.

Examples:
  python -m agent.cli "what is 12 * (3 + 4)?"
  python -m agent.cli "read the file notes.txt"
  python -m agent.cli "list the sandbox"
"""

from __future__ import annotations

import argparse

from .config import get_settings
from .loop import Agent


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tool-using agent (ReAct loop)")
    p.add_argument("task", help="the task to solve")
    p.add_argument("--verbose", action="store_true", help="print the full step transcript")
    args = p.parse_args(argv)

    agent = Agent(get_settings())
    result = agent.run(args.task)

    if args.verbose:
        for step in result.steps:
            if step.action.tool_call:
                c = step.action.tool_call
                print(f"[{step.index}] think: {step.thought}")
                print(f"      act:   {c.tool}({c.args})")
            if step.observation:
                status = "ok" if step.observation.ok else "ERROR"
                print(f"      obs ({status}): {step.observation.content.strip()[:200]}")
        print("-" * 50)

    print(f"answer: {result.answer.strip()}")
    print(f"(stopped: {result.stopped_reason}, steps: {len(result.steps)}, model: {agent.provider.name})")


if __name__ == "__main__":
    main()
