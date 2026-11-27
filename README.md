# Agent Skills Platform

A learning project inspired by Uber's engineering write-up on evaluating and
optimizing agent skills.

- Stage 1: filesystem-based Skill Registry (`internal/skill`)
- Stage 2: read-only REST API (`internal/httpapi`, `cmd/api`)
- Stage 3: agent orchestration (`internal/agent`)
- Stage 4: evaluation engine (`internal/eval`, suites in `evals/`)
- Stage 5: Anthropic provider (`internal/anthropic`) and eval CLI (`cmd/eval`)

## Layout

```text
cmd/api/main.go            # HTTP server: wiring, timeouts, graceful shutdown
internal/httpapi/          # routes, error mapping, middleware
internal/agent/            # Model/Tool interfaces, Toolbox, Orchestrator
internal/eval/             # eval suites, runner, grading, report
internal/anthropic/        # agent.Model on the Anthropic Messages API (net/http only)
internal/mockmodel/        # deterministic offline agent.Model
cmd/eval/main.go           # eval CLI
evals/*.yaml               # evaluation suites; evals/tools.yaml = tool fixtures
internal/skill/model.go    # Skill domain model + ValidateName
internal/skill/registry.go # SkillRegistry interface + sentinel errors
internal/skill/filesystem.go       # FileSystemSkillRegistry
internal/skill/*_test.go           # unit tests
skills/<name>/SKILL.md     # YAML frontmatter + Markdown instructions
```

## Requirements

Go **1.24+**, because the registry relies on `os.Root`.

```sh
go test ./...
go test -race ./...
go vet ./...
go run ./cmd/api -addr :8080 -skills-dir skills -request-timeout 5s
```

## Running an evaluation

Offline and free, with the deterministic mock model:

```sh
go run ./cmd/eval -provider mock -suite evals/smoke.yaml
```

There are two suites:
- **`evals/smoke.yaml`** checks the pipeline only: routing and tool usage. It
  is meant for the mock and for CI.
- **`evals/payments.yaml`** checks quality, using output checks grounded in
  the fixture data (for example, amounts are minor units, so `4999` must
  never appear in an answer). It is meant for a real model.

The mock *fails* the quality suite on purpose: it copies raw tool JSON into
its answers, exactly like an agent that never converts units.

The mock routes by word overlap between the request and each skill's name
and description, calls every offered tool once, and then summarizes the tool
results. It checks that the pipeline works end to end. It says **nothing**
about model quality, and it can never be flaky.

Against Claude, or any server that speaks the Anthropic Messages API, such as
Ollama 0.14+ with `-base-url http://localhost:11434`:

```sh
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
go run ./cmd/eval -suite evals/payments.yaml -repetitions 3 -out report.json
```

| Flag | Default | Meaning |
|---|---|---|
| `-suite` | (required) | the suite to run |
| `-provider` | `anthropic` | `anthropic` or `mock` |
| `-tools` | `evals/tools.yaml` | tool fixtures with canned responses (no real backends) |
| `-skills-dir` | `skills` | where the skills live |
| `-model` | `claude-sonnet-5-5` | model ID, e.g. `claude-haiku-5-5` for cheap routing runs |
| `-repetitions` | 1 | runs per case; use 3 or more to detect flaky cases |
| `-concurrency` | 2 | parallel runs, kept low to respect rate limits |
| `-max-steps` | 10 | model-call budget per run |
| `-out` | | path for the JSON report |

The exit code is 0 when everything passes, 1 when any run failed or errored,
and 2 on a setup error. This lets the command act as a CI gate.

**Cost:** each run makes roughly 2 to 6 model calls, and the total is
cases × repetitions × calls. Start with `-repetitions 1`.

## REST API

| Method & path | Result |
|---|---|
| `GET /healthz` | `200 {"status":"ok"}` (liveness only) |
| `GET /api/v1/skills` | `200 {"skills":[...]}`, sorted by name |
| `GET /api/v1/skills?q=pay` | `200 {"skills":[...]}`: case-insensitive match on name, description and tags; `q` may be at most 256 characters |
| `GET /api/v1/skills/{name}` | `200` with the skill object |

Errors have the form `{"error":{"code":"...","message":"..."}}`. `code` is
stable; `message` is for humans.

| Condition | Status | code |
|---|---|---|
| bad name (including `..%2F` traversal) | 400 | `invalid_skill_name` |
| `q` too long | 400 | `invalid_query` |
| unknown skill | 404 | `skill_not_found` |
| request deadline hit | 503 | `request_timeout` |
| client disconnected (logged only) | 499 | `client_closed_request` |
| malformed skill, I/O error, panic | 500 | `internal_error` (details only in logs) |

Unknown routes and wrong methods get `net/http`'s plain-text 404 and 405
(with an `Allow` header).

## SKILL.md format

```markdown
---
name: payment-analysis          # required, must equal the directory name
description: Analyze payments.  # required
version: 1.0.0                  # required
tags: [payments, analytics]     # optional
required_tools: [payment_search] # optional
---
# Markdown instructions...
```

Names follow `^[a-z0-9]+(-[a-z0-9]+)*$` and can be at most 64 characters long.
Unknown frontmatter keys are ignored. A UTF-8 BOM and CRLF line endings are
accepted. Files larger than 1 MiB are rejected.

## Design notes

### Errors
The sentinels are `ErrSkillNotFound`, `ErrInvalidSkillName`, `ErrMalformedSkill`
(which umbrellas `ErrMissingSkillFile` and `ErrInvalidMetadata`) and
`ErrInvalidRegistryRoot`. Everything is wrapped with `%w`, so callers use
`errors.Is`. Low-level causes such as `fs.ErrPermission` stay in the chain for
diagnosis, but they are not part of the interface contract. The planned HTTP
mapping is: invalid name → 400, not found → 404, everything else → 500.

### How List handles malformed skills
- Dot-entries (`.git`) and regular files at the root are ignored silently.
- Invalid directory names and malformed skills (no SKILL.md, bad YAML, a name
  mismatch, a symlink, an oversized file) are **skipped and logged with WARN**.
- Unexpected filesystem errors (permission denied, I/O errors, a missing root)
  and context errors **fail the whole call**.

The reasoning: one author's broken skill must not take down discovery for
everyone else. An environment problem, however, must not look like a
legitimately shorter list.

### Security
- **Trusted:** the root path (operator config) and the authors of the files.
- **Untrusted:** names passed to `Get`.

The registry uses two independent layers:
1. **An allowlist name regex.** It cannot match separators, dots, NUL bytes,
   drive letters or `..`.
2. **`os.Root`.** Every open is resolved relative to the root directory handle,
   and the kernel-level walk refuses to escape it, whether through `..` or
   through symlinks. That differs from `Clean` + `HasPrefix`, which is
   defeated by symlinks and by check-then-use races.

On top of these, symlinked skill directories and symlinked SKILL.md files are
rejected outright. The root path itself may be a symlink.

### Concurrency
The registry is immutable after construction and has no cache and no
long-lived file handles. Each call opens and closes its own handles, so **no
mutex is needed**. Concurrent `open`/`read` calls on separate descriptors are
safe, and `*slog.Logger` is safe for concurrent use. This is verified with
`go test -race`.

### Context
`ctx.Err()` is checked at the start of each method, once per directory entry
during List, and before each file operation. A blocking `read(2)` cannot be
interrupted by a context, so cancellation takes effect at the next checkpoint
rather than instantly. On a slow network filesystem, a single stuck read can
outlive the deadline.

### HTTP layer
- **Standard library only.** Go 1.22+ `ServeMux` method and wildcard
  patterns cover the routing, so no framework is needed.
- **Package name.** The package is `httpapi` rather than `http`, so it does
  not shadow `net/http`.
- **Dependencies.** Handlers depend on the `skill.SkillRegistry` interface,
  not on the filesystem type.
- **Middleware** runs in this order: access log → panic recovery → request
  timeout. The timeout is cooperative: it sets a context deadline that the
  registry honours. `http.TimeoutHandler` was rejected because it buffers
  responses and forces its own response format.
- **Server timeouts.** `ReadHeader`, `Read`, `Write` and `Idle` timeouts are
  all set. Graceful shutdown on SIGINT/SIGTERM uses `Server.Shutdown`. Request
  contexts are deliberately not derived from the signal context, so in-flight
  requests can drain.

### Agent orchestration
`Orchestrator.Run(ctx, Task{Input, Skill})` works in three phases.

1. **Select a skill.** If `Skill` is set, it is used directly. Otherwise the
   model is shown only the catalog of names and descriptions and asked for
   one name or `none`. Its answer is accepted only if it exactly matches a
   catalog entry.
2. **Prepare.** The orchestrator loads the skill document (metadata and
   instructions in a single read, via `GetDocument`). It fails fast with
   `ErrMissingTools` if any required tool is absent.
3. **Execute.** The instructions become the system prompt, and the model sees
   **only the skill's `required_tools`**. Each tool it calls is run and the
   result is fed back, until the model answers without tool calls. The loop
   stops after `WithMaxSteps` model calls (default 10).

Tool failures (unknown or disallowed tool, invalid JSON, an error, a panic,
the per-call timeout) are reported to the model as `error: ...` results
instead of aborting the run. Tool output is capped at 64 KiB. The
`Result` (skill, selection method, output, model calls, every tool
invocation) is returned even for runs that fail after the skill is resolved,
which feeds the planned evaluation engine.

### Evaluation engine
A suite (`evals/*.yaml`) lists cases: an `input`, an optional forced `skill`,
and `expect` checks.

| Check | Passes when |
|---|---|
| `skill` | the selected skill matches; `none` means selection must find no skill |
| `tools_called` | each listed tool was executed **successfully** at least once |
| `tools_not_called` | a listed tool was never even **requested** |
| `output_contains` / `output_not_contains` | case-insensitive substring match |
| `max_model_calls` / `max_tool_calls` | the efficiency budget was respected |

Unknown YAML keys are rejected, so a typo cannot silently disable a check.
Contradictory or check-less cases are also rejected, and all problems are
reported at once.

Each run gets one of three outcomes:
- **pass**: every check passed.
- **fail**: the skill or model behaved wrongly (a wrong check result, a
  hallucinated selection, or the step limit).
- **error**: an environment problem (provider error, timeout, missing tools,
  broken SKILL.md).

Errors are excluded from pass rate, selection accuracy and the mean values,
so an outage never looks like a skill regression.

`WithRepetitions(k)` runs every case k times. Each case then reports
`pass_any` (pass@k), `pass_all` (pass^k) and `flaky`, and flaky cases are the
first thing to fix. Runs execute in parallel, bounded by
`WithConcurrency(n)`. The JSON `Report` includes per-skill summaries, so runs
can be stored and compared before and after editing a skill.

### Anthropic provider
- **Plain `net/http`, no SDK.** The client implements exactly what the
  orchestrator needs: text and client-side tool use, without streaming. It
  sends `anthropic-version: 2026-10-21`.
- **Tool results are merged.** The orchestrator uses one `RoleTool` message
  per result, but the API requires all `tool_result` blocks for one assistant
  turn in a single user message, so the adapter merges them. Failed tools are
  sent with `is_error: true`.
- **Retries follow the API documentation:**
  - `x-should-retry` wins when present.
  - Otherwise connection errors, 408, 409, 429 and 5xx are retried.
  - A spend-cap 429 (`enforced_spend_limit_reached`) is never retried.
  - The wait is `retry-after` when given, otherwise exponential backoff from
    0.5 s to 8 s with jitter.
  - At most 2 retries. Cancellation is honoured during the wait.
- **Unusable stop reasons are errors:** `max_tokens`, `refusal`,
  `model_context_window_exceeded` and `pause_turn` are not passed off as
  answers.
- **Safe errors.** Errors carry the status, error type and `request-id`. They
  never contain the API key, and a non-JSON error body is not echoed.
- **Token usage** is summed per run and reported as mean tokens in eval
  summaries.

## Known limitations
- The Markdown body is not loaded yet; only the metadata is.
- Every call re-reads the disk, which costs O(number of skills) file reads per
  List or Search. There is no cache by design at this stage.
- Search is substring matching with no ranking.
- `version` is required but is not validated as semver.
- A warning is the only signal that a skill was skipped; there is no metric yet.
- There is no pagination, authentication, rate limiting, request IDs, CORS or
  metrics endpoint yet.
- `/healthz` is liveness only; it does not check that the registry is readable.
- 404 and 405 responses for unknown routes are plain text, not JSON.
- There is no streaming, prompt caching or extended thinking support yet.
- Tool calls within one step run sequentially, and the conversation is not
  trimmed if it outgrows the context window.
- Evals use deterministic checks only; there is no LLM-as-judge yet.
- Tool fixtures return the same response whatever the arguments.
