// Package httpapi exposes the skill registry as a read-only HTTP/JSON API.
//
// Routes:
//
//	GET /healthz                 liveness probe
//	GET /api/v1/skills           list all skills
//	GET /api/v1/skills?q=<text>  search skills (name, description, tags)
//	GET /api/v1/skills/{name}    get one skill
//
// The package depends only on the skill.SkillRegistry interface, never on a
// concrete registry, so the storage backend can change without touching it.
package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"time"
	"unicode/utf8"

	"agent-skills-platform/internal/skill"
)

const (
	// MaxQueryLength is the maximum length, in characters, of the q parameter.
	MaxQueryLength = 256

	defaultRequestTimeout = 5 * time.Second

	// statusClientClosedRequest is the non-standard 499 status (nginx
	// convention) recorded when the client went away. The client never sees
	// it; it keeps logs and metrics from counting aborted requests as 200 or
	// 500.
	statusClientClosedRequest = 499
)

// Option configures the handler returned by NewHandler.
type Option func(*config)

type config struct {
	requestTimeout time.Duration
}

// WithRequestTimeout sets the per-request deadline propagated to the
// registry through the request context. A value <= 0 disables it.
// The default is 5s.
func WithRequestTimeout(d time.Duration) Option {
	return func(c *config) { c.requestTimeout = d }
}

// api holds the dependencies of the route handlers. It is immutable after
// construction and therefore safe for concurrent requests.
type api struct {
	registry skill.SkillRegistry
	logger   *slog.Logger
}

// NewHandler returns the API's root http.Handler: the routes wrapped in
// logging, panic recovery and request-timeout middleware.
//
// It panics if registry is nil, which is a wiring bug, not a runtime error.
// A nil logger means slog.Default().
func NewHandler(registry skill.SkillRegistry, logger *slog.Logger, opts ...Option) http.Handler {
	if registry == nil {
		panic("httpapi: nil SkillRegistry")
	}
	if logger == nil {
		logger = slog.Default()
	}
	cfg := config{requestTimeout: defaultRequestTimeout}
	for _, opt := range opts {
		opt(&cfg)
	}

	a := &api{registry: registry, logger: logger}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", a.health)
	mux.HandleFunc("GET /api/v1/skills", a.listSkills)
	mux.HandleFunc("GET /api/v1/skills/{name}", a.getSkill)

	// Outermost first: log -> recover -> timeout -> routes.
	var h http.Handler = mux
	h = withTimeout(h, cfg.requestTimeout)
	h = withRecovery(h, logger)
	h = withLogging(h, logger)
	return h
}

// listResponse wraps collections in an object rather than a bare array, so
// fields such as pagination cursors can be added later without breaking
// clients.
type listResponse struct {
	Skills []skill.Skill `json:"skills"`
}

type errorResponse struct {
	Error errorBody `json:"error"`
}

// errorBody is the stable error contract: Code is machine-readable and
// stable; Message is for humans and may change.
type errorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func (a *api) health(w http.ResponseWriter, r *http.Request) {
	a.writeJSON(w, r, http.StatusOK, map[string]string{"status": "ok"})
}

// listSkills serves both List and Search: a q parameter (even an empty one)
// selects Search, which treats a blank query as "match everything".
func (a *api) listSkills(w http.ResponseWriter, r *http.Request) {
	params := r.URL.Query()

	var (
		skills []skill.Skill
		err    error
	)
	if params.Has("q") {
		query := params.Get("q")
		if utf8.RuneCountInString(query) > MaxQueryLength {
			a.writeError(w, r, http.StatusBadRequest, "invalid_query",
				fmt.Sprintf("query must be at most %d characters", MaxQueryLength))
			return
		}
		skills, err = a.registry.Search(r.Context(), query)
	} else {
		skills, err = a.registry.List(r.Context())
	}
	if err != nil {
		a.writeRegistryError(w, r, err)
		return
	}

	if skills == nil {
		skills = []skill.Skill{} // always encode [] rather than null
	}
	a.writeJSON(w, r, http.StatusOK, listResponse{Skills: skills})
}

func (a *api) getSkill(w http.ResponseWriter, r *http.Request) {
	// PathValue is already URL-decoded, so "..%2Fx" arrives as "../x".
	// Validation is left to the registry, the single source of truth for
	// what a valid name is; its ErrInvalidSkillName maps to 400 below.
	s, err := a.registry.Get(r.Context(), r.PathValue("name"))
	if err != nil {
		a.writeRegistryError(w, r, err)
		return
	}
	a.writeJSON(w, r, http.StatusOK, s)
}

// writeRegistryError maps registry errors to HTTP responses.
//
// Client-facing messages are fixed strings. err.Error() is never echoed,
// because it can contain filesystem paths, YAML parser output or other
// internals. The full error goes to the log instead.
func (a *api) writeRegistryError(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(err, skill.ErrInvalidSkillName):
		a.writeError(w, r, http.StatusBadRequest, "invalid_skill_name",
			fmt.Sprintf("skill name must be 1-%d lowercase letters, digits and single hyphens", skill.MaxNameLength))
	case errors.Is(err, skill.ErrSkillNotFound):
		a.writeError(w, r, http.StatusNotFound, "skill_not_found", "skill not found")
	case errors.Is(err, context.DeadlineExceeded):
		a.logger.WarnContext(r.Context(), "request timed out", "error", err)
		a.writeError(w, r, http.StatusServiceUnavailable, "request_timeout", "request timed out")
	case errors.Is(err, context.Canceled):
		a.logger.DebugContext(r.Context(), "client closed request", "error", err)
		a.writeError(w, r, statusClientClosedRequest, "client_closed_request", "client closed request")
	default:
		// Includes ErrMalformedSkill: the stored skill is broken, which
		// is a server-side problem, not something the client can fix.
		a.logger.ErrorContext(r.Context(), "registry error", "error", err)
		a.writeError(w, r, http.StatusInternalServerError, "internal_error", "internal server error")
	}
}

func (a *api) writeError(w http.ResponseWriter, r *http.Request, status int, code, message string) {
	a.writeJSON(w, r, status, errorResponse{Error: errorBody{Code: code, Message: message}})
}

// writeJSON marshals v fully before writing anything, so an encoding failure
// still produces a clean 500 instead of a 200 with a truncated body.
func (a *api) writeJSON(w http.ResponseWriter, r *http.Request, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		a.logger.ErrorContext(r.Context(), "encode response", "error", err)
		status = http.StatusInternalServerError
		body = []byte(`{"error":{"code":"internal_error","message":"internal server error"}}`)
	}

	h := w.Header()
	h.Set("Content-Type", "application/json")
	h.Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	if _, err := w.Write(append(body, '\n')); err != nil {
		// The client has most likely disconnected; nothing left to do.
		a.logger.DebugContext(r.Context(), "write response", "error", err)
	}
}
