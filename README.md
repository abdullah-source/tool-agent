# tool-agent

A tool-using LLM agent in Python: a ReAct (reason + act) loop with a typed tool
registry and real safety guardrails. It runs **fully offline with no API key**
(a scripted stub policy drives the loop), and switches to Claude by changing one
environment variable, mirroring the provider abstraction in
[anchor-rag](https://github.com/abdullah-source/anchor-rag).

Built by Abdullah Ali.

## What it does

Give it a task; it reasons one step at a time, calls a tool, observes the result,
and repeats until it has an answer. The interesting part is the safety design:
the model's output is untrusted, so every boundary is validated.

- **ReAct loop**: think → act (one tool) → observe → repeat, until a final answer
  or the step cap.
- **Typed tool registry**: each tool has a pydantic args schema; bad arguments
  become a clean error observation, not a crash.
- **Guardrails**: a capability allowlist (only registered tools run), a path
  sandbox (file tools cannot escape a directory, even via `..`), an AST-based
  calculator (no `eval`, so it can never run arbitrary Python), and a step cap
  (guaranteed termination).
- **Tools**: `read_file`, `list_dir`, `calculator`, `search` (offline stub).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                       # 7 tests, fully offline

python -m agent.cli "what is 12 * (3 + 4)?"          # -> 84
python -m agent.cli "read the file notes.txt" --verbose
```

Switch to Claude:

```bash
AGENT_PROVIDER=anthropic
AGENT_ANTHROPIC_API_KEY=sk-ant-...
```

## What I learned building this

See [`docs/EXPLAINER.md`](docs/EXPLAINER.md): the ReAct loop and why the step cap
is non-negotiable, the trust boundary (model output is untrusted input),
capability vs path allowlists, why the calculator parses an AST instead of using
`eval`, typed tool schemas, and the provider abstraction.
