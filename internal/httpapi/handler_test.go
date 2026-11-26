package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"agent-skills-platform/internal/skill"
)

// --- helpers ----------------------------------------------------------------

// stubRegistry lets each test control exactly what the registry returns.
type stubRegistry struct {
	get    func(ctx context.Context, name string) (*skill.Skill, error)
	list   func(ctx context.Context) ([]skill.Skill, error)
	search func(ctx context.Context, query string) ([]skill.Skill, error)
}

var errNotStubbed = errors.New("stub: method not configured")

func (s *stubRegistry) Get(ctx context.Context, name string) (*skill.Skill, error) {
	if s.get == nil {
		return nil, errNotStubbed
	}
	return s.get(ctx, name)
}

func (s *stubRegistry) List(ctx context.Context) ([]skill.Skill, error) {
	if s.list == nil {
		return nil, errNotStubbed
	}
	return s.list(ctx)
}

func (s *stubRegistry) Search(ctx context.Context, query string) ([]skill.Skill, error) {
	if s.search == nil {
		return nil, errNotStubbed
	}
	return s.search(ctx, query)
}

func newTestHandler(t *testing.T, reg skill.SkillRegistry, opts ...Option) (http.Handler, *bytes.Buffer) {
	t.Helper()
	var logs bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug}))
	return NewHandler(reg, logger, opts...), &logs
}

func serve(t *testing.T, h http.Handler, method, target string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(method, target, nil))
	return rec
}

// assertJSON checks the status and JSON headers and decodes the body into v.
func assertJSON(t *testing.T, rec *httptest.ResponseRecorder, wantStatus int, v any) {
	t.Helper()
	if rec.Code != wantStatus {
		t.Fatalf("status = %d, want %d; body: %s", rec.Code, wantStatus, rec.Body)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Fatalf("Content-Type = %q, want application/json", ct)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("X-Content-Type-Options = %q, want nosniff", got)
	}
	dec := json.NewDecoder(rec.Body)
	dec.DisallowUnknownFields() // the contract must not grow fields silently
	if err := dec.Decode(v); err != nil {
		t.Fatalf("decode body: %v", err)
	}
}

func assertErrorCode(t *testing.T, rec *httptest.ResponseRecorder, wantStatus int, wantCode string) errorBody {
	t.Helper()
	var resp errorResponse
	assertJSON(t, rec, wantStatus, &resp)
	if resp.Error.Code != wantCode {
		t.Fatalf("error code = %q, want %q", resp.Error.Code, wantCode)
	}
	if resp.Error.Message == "" {
		t.Fatal("error message is empty")
	}
	return resp.Error
}

func skillNames(skills []skill.Skill) []string {
	out := make([]string, 0, len(skills))
	for _, s := range skills {
		out = append(out, s.Name)
	}
	return out
}

// --- filesystem-backed fixture ---------------------------------------------

const paymentAnalysisMD = `---
name: payment-analysis
description: Analyze payment transactions and identify failures.
version: 1.0.0
tags: [payments, analytics]
required_tools: [payment_search, payment_details]
---
# Payment Analysis
`

const refundProcessingMD = `---
name: refund-processing
description: Validate and process customer refund requests.
version: 1.0.0
tags: [payments, refunds]
required_tools: [refund_create]
---
# Refund Processing
`

func newFilesystemHandler(t *testing.T) http.Handler {
	t.Helper()
	root := t.TempDir()
	for name, content := range map[string]string{
		"payment-analysis":  paymentAnalysisMD,
		"refund-processing": refundProcessingMD,
	} {
		dir := filepath.Join(root, name)
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, skill.SkillFileName), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	reg, err := skill.NewFileSystemSkillRegistry(root, skill.WithLogger(quiet))
	if err != nil {
		t.Fatal(err)
	}
	h, _ := newTestHandler(t, reg)
	return h
}

// --- end-to-end with the real registry ---------------------------------------

func TestGetSkill_FilesystemRegistry(t *testing.T) {
	h := newFilesystemHandler(t)

	rec := serve(t, h, http.MethodGet, "/api/v1/skills/payment-analysis")

	var got skill.Skill
	assertJSON(t, rec, http.StatusOK, &got)
	want := skill.Skill{
		Name:          "payment-analysis",
		Description:   "Analyze payment transactions and identify failures.",
		Version:       "1.0.0",
		Tags:          []string{"payments", "analytics"},
		RequiredTools: []string{"payment_search", "payment_details"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("skill = %+v, want %+v", got, want)
	}
}

func TestResponsesNeverExposePath(t *testing.T) {
	h := newFilesystemHandler(t)

	for _, target := range []string{
		"/api/v1/skills",
		"/api/v1/skills?q=pay",
		"/api/v1/skills/payment-analysis",
	} {
		rec := serve(t, h, http.MethodGet, target)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status %d", target, rec.Code)
		}
		if strings.Contains(rec.Body.String(), `"path"`) || strings.Contains(rec.Body.String(), "SKILL.md") {
			t.Fatalf("%s leaks filesystem details: %s", target, rec.Body)
		}
	}
}

func TestListAndSearch_FilesystemRegistry(t *testing.T) {
	h := newFilesystemHandler(t)

	tests := []struct {
		target string
		want   []string
	}{
		{"/api/v1/skills", []string{"payment-analysis", "refund-processing"}},
		{"/api/v1/skills?q=", []string{"payment-analysis", "refund-processing"}},
		{"/api/v1/skills?q=REFUND", []string{"refund-processing"}},
		{"/api/v1/skills?q=analytics", []string{"payment-analysis"}},
		{"/api/v1/skills?q=identify+failures", []string{"payment-analysis"}},
		{"/api/v1/skills?q=kubernetes", []string{}},
	}
	for _, tt := range tests {
		t.Run(tt.target, func(t *testing.T) {
			var resp listResponse
			assertJSON(t, serve(t, h, http.MethodGet, tt.target), http.StatusOK, &resp)
			if resp.Skills == nil {
				t.Fatal("skills is null, want array")
			}
			if got := skillNames(resp.Skills); !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("skills = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestGetSkill_ClientErrors_FilesystemRegistry(t *testing.T) {
	h := newFilesystemHandler(t)

	tests := []struct {
		name       string
		target     string
		wantStatus int
		wantCode   string
	}{
		{"unknown skill", "/api/v1/skills/does-not-exist", http.StatusNotFound, "skill_not_found"},
		{"uppercase name", "/api/v1/skills/Payment-Analysis", http.StatusBadRequest, "invalid_skill_name"},
		{"encoded traversal", "/api/v1/skills/..%2F..%2Fetc%2Fpasswd", http.StatusBadRequest, "invalid_skill_name"},
		{"encoded backslash traversal", "/api/v1/skills/..%5Csecret", http.StatusBadRequest, "invalid_skill_name"},
		{"encoded dot dot", "/api/v1/skills/%2E%2E", http.StatusBadRequest, "invalid_skill_name"},
		{"encoded NUL", "/api/v1/skills/a%00b", http.StatusBadRequest, "invalid_skill_name"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assertErrorCode(t, serve(t, h, http.MethodGet, tt.target), tt.wantStatus, tt.wantCode)
		})
	}
}

func TestRouting(t *testing.T) {
	h := newFilesystemHandler(t)

	t.Run("literal dot-dot is cleaned and redirected by the mux", func(t *testing.T) {
		rec := serve(t, h, http.MethodGet, "/api/v1/skills/../../etc/passwd")
		// The exact redirect status is a net/http detail that differs
		// between Go releases (301 in Go 1.25, 307 in Go 1.27), so only
		// assert that it is a redirect and where it points.
		if rec.Code < 300 || rec.Code > 399 {
			t.Fatalf("status = %d, want a 3xx redirect", rec.Code)
		}
		loc := rec.Header().Get("Location")
		if loc != "/api/etc/passwd" {
			t.Fatalf("Location = %q, want /api/etc/passwd", loc)
		}
		// Following the redirect must not reach any handler.
		if rec := serve(t, h, http.MethodGet, loc); rec.Code != http.StatusNotFound {
			t.Fatalf("GET %s: status = %d, want 404", loc, rec.Code)
		}
	})
	t.Run("nested path is not routed", func(t *testing.T) {
		if rec := serve(t, h, http.MethodGet, "/api/v1/skills/payment-analysis/SKILL.md"); rec.Code != http.StatusNotFound {
			t.Fatalf("status = %d, want 404", rec.Code)
		}
	})
	t.Run("write methods are rejected", func(t *testing.T) {
		for _, method := range []string{http.MethodPost, http.MethodPut, http.MethodDelete} {
			rec := serve(t, h, method, "/api/v1/skills/payment-analysis")
			if rec.Code != http.StatusMethodNotAllowed {
				t.Fatalf("%s: status = %d, want 405", method, rec.Code)
			}
			if allow := rec.Header().Get("Allow"); !strings.Contains(allow, http.MethodGet) {
				t.Fatalf("%s: Allow = %q, want it to include GET", method, allow)
			}
		}
	})
	t.Run("healthz", func(t *testing.T) {
		var body map[string]string
		assertJSON(t, serve(t, h, http.MethodGet, "/healthz"), http.StatusOK, &body)
		if body["status"] != "ok" {
			t.Fatalf("body = %v", body)
		}
	})
}

// --- error mapping with a stub registry --------------------------------------

func TestGetSkill_ErrorMapping(t *testing.T) {
	tests := []struct {
		name       string
		err        error
		wantStatus int
		wantCode   string
	}{
		{"invalid name", fmt.Errorf("get skill: %w", skill.ErrInvalidSkillName), http.StatusBadRequest, "invalid_skill_name"},
		{"not found", fmt.Errorf("get skill: %w", skill.ErrSkillNotFound), http.StatusNotFound, "skill_not_found"},
		{"malformed skill", fmt.Errorf("%w: %w", skill.ErrMalformedSkill, skill.ErrInvalidMetadata), http.StatusInternalServerError, "internal_error"},
		{"invalid root", fmt.Errorf("%w: gone", skill.ErrInvalidRegistryRoot), http.StatusInternalServerError, "internal_error"},
		{"unknown error", errors.New("disk on fire"), http.StatusInternalServerError, "internal_error"},
		{"deadline", fmt.Errorf("get skill: %w", context.DeadlineExceeded), http.StatusServiceUnavailable, "request_timeout"},
		{"cancelled", fmt.Errorf("get skill: %w", context.Canceled), statusClientClosedRequest, "client_closed_request"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := &stubRegistry{get: func(context.Context, string) (*skill.Skill, error) { return nil, tt.err }}
			h, _ := newTestHandler(t, reg)
			assertErrorCode(t, serve(t, h, http.MethodGet, "/api/v1/skills/x"), tt.wantStatus, tt.wantCode)
		})
	}
}

func TestInternalErrorsAreLoggedNotLeaked(t *testing.T) {
	const secret = "/srv/private/skills/x/SKILL.md: yaml: line 3: did not find expected key"
	reg := &stubRegistry{get: func(context.Context, string) (*skill.Skill, error) {
		return nil, fmt.Errorf("%w: %s", skill.ErrMalformedSkill, secret)
	}}
	h, logs := newTestHandler(t, reg)

	rec := serve(t, h, http.MethodGet, "/api/v1/skills/x")
	body := assertErrorCode(t, rec, http.StatusInternalServerError, "internal_error")

	if strings.Contains(body.Message, "/srv/private") || strings.Contains(body.Message, "yaml") {
		t.Fatalf("response leaks internals: %q", body.Message)
	}
	if !strings.Contains(logs.String(), "/srv/private") {
		t.Fatalf("internal error was not logged; logs:\n%s", logs)
	}
}

func TestListSkills_DispatchesToListOrSearch(t *testing.T) {
	tests := []struct {
		target    string
		wantCall  string
		wantQuery string
	}{
		{"/api/v1/skills", "list", ""},
		{"/api/v1/skills?q=", "search", ""},
		{"/api/v1/skills?q=Pay", "search", "Pay"},
		{"/api/v1/skills?q=%C3%B6deme+iade", "search", "ödeme iade"},
	}
	for _, tt := range tests {
		t.Run(tt.target, func(t *testing.T) {
			var gotCall, gotQuery string
			reg := &stubRegistry{
				list: func(context.Context) ([]skill.Skill, error) {
					gotCall = "list"
					return nil, nil
				},
				search: func(_ context.Context, q string) ([]skill.Skill, error) {
					gotCall, gotQuery = "search", q
					return nil, nil
				},
			}
			h, _ := newTestHandler(t, reg)

			var resp listResponse
			assertJSON(t, serve(t, h, http.MethodGet, tt.target), http.StatusOK, &resp)
			if gotCall != tt.wantCall || gotQuery != tt.wantQuery {
				t.Fatalf("called %s(%q), want %s(%q)", gotCall, gotQuery, tt.wantCall, tt.wantQuery)
			}
			if resp.Skills == nil {
				t.Fatal("nil registry result must encode as []")
			}
		})
	}
}

func TestListSkills_QueryLength(t *testing.T) {
	reg := &stubRegistry{search: func(context.Context, string) ([]skill.Skill, error) { return nil, nil }}
	h, _ := newTestHandler(t, reg)

	atLimit := strings.Repeat("ö", MaxQueryLength) // counted in characters, not bytes
	var ok listResponse
	assertJSON(t, serve(t, h, http.MethodGet, "/api/v1/skills?q="+url.QueryEscape(atLimit)), http.StatusOK, &ok)

	overLimit := strings.Repeat("a", MaxQueryLength+1)
	assertErrorCode(t, serve(t, h, http.MethodGet, "/api/v1/skills?q="+overLimit), http.StatusBadRequest, "invalid_query")
}

func TestListSkills_RegistryErrors(t *testing.T) {
	reg := &stubRegistry{
		list:   func(context.Context) ([]skill.Skill, error) { return nil, errors.New("boom") },
		search: func(context.Context, string) ([]skill.Skill, error) { return nil, errors.New("boom") },
	}
	h, _ := newTestHandler(t, reg)

	for _, target := range []string{"/api/v1/skills", "/api/v1/skills?q=x"} {
		assertErrorCode(t, serve(t, h, http.MethodGet, target), http.StatusInternalServerError, "internal_error")
	}
}

// --- middleware ---------------------------------------------------------------

func TestRequestTimeoutReachesRegistry(t *testing.T) {
	reg := &stubRegistry{list: func(ctx context.Context) ([]skill.Skill, error) {
		if _, ok := ctx.Deadline(); !ok {
			return nil, errors.New("registry context has no deadline")
		}
		<-ctx.Done() // simulate a slow backend that honours cancellation
		return nil, fmt.Errorf("list skills: %w", ctx.Err())
	}}
	h, _ := newTestHandler(t, reg, WithRequestTimeout(20*time.Millisecond))

	start := time.Now()
	rec := serve(t, h, http.MethodGet, "/api/v1/skills")
	assertErrorCode(t, rec, http.StatusServiceUnavailable, "request_timeout")
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("request took %v; timeout not applied", elapsed)
	}
}

func TestRequestTimeoutDisabled(t *testing.T) {
	reg := &stubRegistry{list: func(ctx context.Context) ([]skill.Skill, error) {
		if _, ok := ctx.Deadline(); ok {
			return nil, errors.New("unexpected deadline")
		}
		return nil, nil
	}}
	h, _ := newTestHandler(t, reg, WithRequestTimeout(0))
	var resp listResponse
	assertJSON(t, serve(t, h, http.MethodGet, "/api/v1/skills"), http.StatusOK, &resp)
}

func TestClientCancellationIsPropagated(t *testing.T) {
	reg := &stubRegistry{get: func(ctx context.Context, _ string) (*skill.Skill, error) {
		return nil, fmt.Errorf("get skill: %w", ctx.Err())
	}}
	h, logs := newTestHandler(t, reg)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/skills/x", nil).WithContext(ctx))

	assertErrorCode(t, rec, statusClientClosedRequest, "client_closed_request")
	if !strings.Contains(logs.String(), "status=499") {
		t.Fatalf("access log should record 499; logs:\n%s", logs)
	}
}

func TestPanicRecovery(t *testing.T) {
	reg := &stubRegistry{get: func(context.Context, string) (*skill.Skill, error) {
		panic("unexpected nil map")
	}}
	h, logs := newTestHandler(t, reg)

	assertErrorCode(t, serve(t, h, http.MethodGet, "/api/v1/skills/x"), http.StatusInternalServerError, "internal_error")
	for _, want := range []string{"panic in handler", "unexpected nil map", "status=500"} {
		if !strings.Contains(logs.String(), want) {
			t.Errorf("logs missing %q:\n%s", want, logs)
		}
	}
}

func TestPanicAbortHandlerIsRepanicked(t *testing.T) {
	reg := &stubRegistry{get: func(context.Context, string) (*skill.Skill, error) {
		panic(http.ErrAbortHandler)
	}}
	h, _ := newTestHandler(t, reg)

	defer func() {
		if v := recover(); v != http.ErrAbortHandler {
			t.Fatalf("recovered %v, want http.ErrAbortHandler", v)
		}
	}()
	serve(t, h, http.MethodGet, "/api/v1/skills/x")
	t.Fatal("expected panic to propagate")
}

func TestAccessLog(t *testing.T) {
	reg := &stubRegistry{get: func(context.Context, string) (*skill.Skill, error) {
		return nil, skill.ErrSkillNotFound
	}}
	h, logs := newTestHandler(t, reg)
	serve(t, h, http.MethodGet, "/api/v1/skills/missing")

	line := logs.String()
	for _, want := range []string{"msg=\"http request\"", "method=GET", "path=/api/v1/skills/missing", "status=404", "duration="} {
		if !strings.Contains(line, want) {
			t.Errorf("access log missing %q:\n%s", want, line)
		}
	}
}

func TestNewHandlerPanicsOnNilRegistry(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	NewHandler(nil, nil)
}
