# tool-agent — the explainer

The "teach me" doc. After this you can explain how an LLM agent works and, more
importantly, how to make one safe, which is exactly what the agentic-AI roles
(and the FDE pitch) care about.

---

## 1. What an "agent" actually is

Strip the hype and an agent is simple: an LLM that can take actions. By itself a
model can only emit text. You make it an agent by giving it a list of tools and a
loop: show it the task and the tools, let it pick one tool with arguments, run
that tool, show it the result, and repeat until it says it is done. The model
supplies the reasoning; your code supplies the hands and the rules.

---

## 2. The ReAct loop

ReAct = Reason + Act. Each turn the model returns exactly one of two things:
- **act**: "run tool X with these args" (with a short thought), or
- **final**: "here is the answer".

The runtime (`loop.py`):
1. asks the provider to decide,
2. if it is an act, runs the tool through the registry and records the
   observation,
3. appends the observation to the transcript and loops,
4. stops on a final answer OR when it hits `max_steps`.

The transcript (the list of think/act/observe steps) is the agent's audit trail.
Being able to print it is most of what makes an agent debuggable.

---

## 3. The single most important idea: the model is untrusted input

This is the mental shift that makes agents safe. The runtime is *trusted* code
you wrote. Everything the model emits is *untrusted input*, exactly like a form
field from the internet. So you validate at every boundary and never let model
output reach anything dangerous directly. Concretely:

### The step cap (guaranteed termination)
The loop runs at most `max_steps` cycles, full stop. A confused or adversarial
model cannot spin forever or run up unbounded API cost. A test injects a provider
that *never* finalizes and asserts the loop still terminates at the cap. This is
non-negotiable in any real agent.

### The capability allowlist
Only tools registered in the `Registry` can run. If the model names anything else
("delete_everything"), it gets a clear error observation, not execution. The
model can ask for anything; it can only *do* the handful of things you vetted.

### The path sandbox
File tools resolve every requested path and refuse anything that escapes the
sandbox directory, including via `..`. The trick is to resolve first (which
collapses `..`, `.`, and symlinks into one canonical absolute path) and *then*
check containment. Checking before resolution is the classic bug that
`../../etc/passwd` walks right through. A test asserts that exact attack is
refused.

### The calculator parses, it does not eval
A naive "calculator" tool implemented with `eval()` is a remote-code-execution
hole: `__import__('os').system('rm -rf ~')` is "just math" to `eval`. Instead we
parse the expression to an AST and walk it, honoring only number literals and a
whitelist of arithmetic operators. There is no AST path to function calls,
attribute access, or names, so "calculate" can never become "run Python". A test
feeds it `__import__('os')` and friends and asserts each is rejected.

### Typed tool arguments
Each tool declares a pydantic args schema. The model proposes loose JSON; we
validate it against the schema before the tool runs. Bad arguments become a clean
error observation the model can recover from, never an exception that crashes the
loop.

---

## 4. The provider abstraction

The runtime does not know which model is behind the wheel. A `Provider` takes the
task, the tool catalog, and the transcript, and returns one `AgentAction`. Two
implementations:
- **StubProvider**: no key, deterministic, offline. It follows a scripted policy
  good enough to solve the sample tasks, so the whole loop (think → act → observe
  → finish) is exercised by the test suite for free and reproducibly.
- **AnthropicProvider**: calls Claude's Messages API over httpx, asks for one JSON
  action per turn, and parses it (tolerant of prose or code fences around the
  JSON). The key is read from the environment, never hardcoded.

Selecting the provider is one env var, with no change to the runtime, the same
swap-by-config pattern as anchor-rag.

---

## 5. Data structures and concepts recap

- **ReAct loop**: the reason/act/observe control loop, the core agent pattern.
- **Typed messages** (`ToolCall`, `AgentAction`, `Observation`, `Step`): validated
  boundaries instead of loose dicts.
- **Registry as an allowlist**: a dict of vetted capabilities.
- **AST evaluation with a node whitelist**: safe expression evaluation.
- **Path canonicalization + containment check**: the file-sandbox technique.
- **Dependency injection**: the loop takes a registry and provider, so tests pass
  fakes (the never-finishing provider drives the step-cap test).

---

## 6. Honest limitations

- The stub policy is a scripted demo, not a general reasoner; the real
  intelligence comes from plugging in Claude. The point of the stub is testable,
  free plumbing.
- No multi-tool-per-turn, no parallel tool calls, no long-term memory or
  retrieval beyond the transcript.
- The `search` tool is an offline stub; a real one would call a web/search API.
- An MCP-style server interface is described but not built, to keep scope tight.

The loop, the typed boundaries, and especially the four guardrails are the
substance and are correct; the real model and richer tools are the named next
steps.
