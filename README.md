# Agent Skills Platform

A learning project inspired by Uber's engineering write-up on evaluating and
optimizing agent skills.

- Stage 1: filesystem-based Skill Registry (`internal/skill`)
- Stage 2: read-only REST API (`internal/httpapi`, `cmd/api`)

## Layout

```text
cmd/api/main.go            # HTTP server: wiring, timeouts, graceful shutdown
internal/httpapi/          # routes, error mapping, middleware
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
