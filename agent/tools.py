"""The tool registry: the only things the agent is allowed to do.

An agent is just an LLM that can take actions in the world. The *world* here is
this file. Each tool declares three things:

* a `name`     - how the model refers to it,
* a `description` - what the model is told it does (this is prompt text), and
* an `args_schema` - a pydantic model defining the typed arguments it accepts.

The typed schema is the contract. The model proposes arguments as loose JSON;
we validate them against the schema before the tool runs. Bad arguments become
a clean error observation, never an exception.

SAFETY lives here too:

* Only tools registered in the `Registry` can run. A request for any other name
  is refused. This is the allowlist for *capabilities*.
* The file tools (`read_file`, `list_dir`) resolve every path and refuse
  anything that escapes the sandbox directory, including via "..". This is the
  allowlist for *paths*. It is the trust boundary between what the model asks
  for and the real filesystem.

The calculator uses a parsed-AST evaluator, not `eval`, so "calculate" can never
become "run arbitrary Python".
"""

from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ValidationError

from .models import Observation

# --------------------------------------------------------------------------- #
# Tool argument schemas. One pydantic model per tool = one typed contract.
# --------------------------------------------------------------------------- #


class ReadFileArgs(BaseModel):
    path: str


class ListDirArgs(BaseModel):
    # Default "." means "the sandbox root". The model can list subdirectories
    # by passing a relative path; the allowlist still applies.
    path: str = "."


class CalculatorArgs(BaseModel):
    expression: str


class SearchArgs(BaseModel):
    query: str


# --------------------------------------------------------------------------- #
# The safe calculator. We evaluate a math expression by walking its AST and
# only honouring a tiny whitelist of node types and operators. There is no path
# from here to function calls, attribute access, or names, so it cannot be
# turned into code execution.
# --------------------------------------------------------------------------- #

_BIN_OPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):  # numeric literal
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numbers are allowed")
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def safe_calculate(expression: str) -> float:
    """Evaluate an arithmetic expression with no access to Python itself."""
    tree = ast.parse(expression, mode="eval")
    return _safe_eval(tree)


# --------------------------------------------------------------------------- #
# The path sandbox. Every file tool routes through this.
# --------------------------------------------------------------------------- #


class SandboxError(Exception):
    """Raised when a tool tries to touch a path outside the sandbox."""


def resolve_in_sandbox(sandbox_dir: Path, requested: str) -> Path:
    """Resolve `requested` and prove it stays inside `sandbox_dir`.

    `.resolve()` collapses "..", symlinks, and "." into a single canonical
    absolute path. We then check that the result is the sandbox itself or a
    descendant of it. Doing the check *after* resolution is what defeats
    "../../etc/passwd": the traversal is normalized away first, then rejected.
    """
    root = sandbox_dir.resolve()
    target = (root / requested).resolve()
    if target != root and root not in target.parents:
        raise SandboxError(f"path {requested!r} escapes the sandbox")
    return target


# --------------------------------------------------------------------------- #
# The Tool object and the Registry.
# --------------------------------------------------------------------------- #


class Tool(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    args_schema: type[BaseModel]
    # The function takes (validated_args_model, sandbox_dir) and returns text.
    fn: Callable[[BaseModel, Path], str]

    def run(self, raw_args: dict, sandbox_dir: Path) -> Observation:
        """Validate the model's args against this tool's schema, then run it.

        Any failure (bad args, sandbox escape, runtime error) is captured as a
        non-ok Observation so it can be fed back to the model rather than
        crashing the loop. The agent often recovers by trying again.
        """
        try:
            args = self.args_schema(**raw_args)
        except ValidationError as exc:
            return Observation(
                tool=self.name,
                ok=False,
                content=f"invalid arguments for {self.name}: {exc.errors()}",
            )
        try:
            content = self.fn(args, sandbox_dir)
        except SandboxError as exc:
            return Observation(tool=self.name, ok=False, content=f"refused: {exc}")
        except Exception as exc:  # noqa: BLE001 - surface any tool error as text
            return Observation(tool=self.name, ok=False, content=f"error: {exc}")
        return Observation(tool=self.name, ok=True, content=content)


class Registry:
    """The allowlist of runnable tools.

    A tool the model names that is not in here is refused with a clear message.
    That single check is the difference between "the model can ask for anything"
    and "the model can only do the four things we vetted".
    """

    def __init__(self, sandbox_dir: Path) -> None:
        self.sandbox_dir = sandbox_dir
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def run(self, name: str, raw_args: dict) -> Observation:
        tool = self._tools.get(name)
        if tool is None:
            return Observation(
                tool=name,
                ok=False,
                content=(
                    f"unknown tool {name!r}. available tools: "
                    f"{', '.join(self._tools) or 'none'}"
                ),
            )
        return tool.run(raw_args, self.sandbox_dir)

    def describe(self) -> str:
        """Human/LLM-readable catalog used in the system prompt."""
        lines = []
        for tool in self._tools.values():
            fields = ", ".join(
                f"{name}: {info.annotation.__name__ if hasattr(info.annotation, '__name__') else info.annotation}"
                for name, info in tool.args_schema.model_fields.items()
            )
            lines.append(f"- {tool.name}({fields}): {tool.description}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The concrete tool implementations.
# --------------------------------------------------------------------------- #


def _read_file(args: ReadFileArgs, sandbox_dir: Path) -> str:
    path = resolve_in_sandbox(sandbox_dir, args.path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {args.path}")
    return path.read_text(encoding="utf-8")


def _list_dir(args: ListDirArgs, sandbox_dir: Path) -> str:
    path = resolve_in_sandbox(sandbox_dir, args.path)
    if not path.is_dir():
        raise NotADirectoryError(f"no such directory: {args.path}")
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())
    return "\n".join(entries) if entries else "(empty)"


def _calculator(args: CalculatorArgs, sandbox_dir: Path) -> str:
    result = safe_calculate(args.expression)
    # Render whole numbers without a trailing ".0" for cleaner observations.
    if result == int(result):
        return str(int(result))
    return str(result)


def _search(args: SearchArgs, sandbox_dir: Path) -> str:
    """A deterministic search *stub*.

    A real implementation would call a web/search API. This offline stub returns
    a canned, clearly-labelled result so the loop and the tests work with no
    network. It is honest about being a stub rather than inventing facts.
    """
    return (
        f"[search stub] no live index configured. The query was: {args.query!r}. "
        "Wire a real search backend into agent/tools.py to enable this tool."
    )


def build_registry(sandbox_dir: Path) -> Registry:
    """Construct the default registry. Add new tools here (see README)."""
    registry = Registry(sandbox_dir)
    registry.register(
        Tool(
            name="read_file",
            description="Read a UTF-8 text file inside the sandbox. Args: path (relative to sandbox).",
            args_schema=ReadFileArgs,
            fn=_read_file,
        )
    )
    registry.register(
        Tool(
            name="list_dir",
            description="List the entries of a directory inside the sandbox. Args: path (default '.').",
            args_schema=ListDirArgs,
            fn=_list_dir,
        )
    )
    registry.register(
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression safely (+ - * / // % **). Args: expression.",
            args_schema=CalculatorArgs,
            fn=_calculator,
        )
    )
    registry.register(
        Tool(
            name="search",
            description="Look up information (offline stub; returns a placeholder). Args: query.",
            args_schema=SearchArgs,
            fn=_search,
        )
    )
    return registry
