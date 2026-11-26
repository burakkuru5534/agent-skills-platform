package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"agent-skills-platform/internal/agent"
)

// --- fake API ---------------------------------------------------------------

type fakeAPI struct {
	t      *testing.T
	server *httptest.Server

	mu       sync.Mutex
	requests []recordedRequest
	// handler returns status, headers and body for the n-th request (0-based).
	handler func(n int) (int, map[string]string, string)
}

type recordedRequest struct {
	header http.Header
	body   map[string]any
	raw    string
}

func newFakeAPI(t *testing.T, handler func(n int) (int, map[string]string, string)) *fakeAPI {
	t.Helper()
	f := &fakeAPI{t: t, handler: handler}
	f.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/messages" {
			t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		}
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("request body is not JSON: %v", err)
		}
		f.mu.Lock()
		n := len(f.requests)
		f.requests = append(f.requests, recordedRequest{header: r.Header.Clone(), body: body, raw: string(raw)})
		f.mu.Unlock()

		status, headers, respBody := f.handler(n)
		for k, v := range headers {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, respBody)
	}))
	t.Cleanup(f.server.Close)
	return f
}

func (f *fakeAPI) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.requests)
}

func (f *fakeAPI) client(t *testing.T, opts ...Option) *Client {
	t.Helper()
	opts = append([]Option{WithBaseURL(f.server.URL)}, opts...)
	c, err := New("sk-test-secret", "claude-haiku-5-5", opts...)
	if err != nil {
		t.Fatal(err)
	}
	c.backoff = func(int) time.Duration { return time.Millisecond } // keep tests fast
	return c
}

const endTurn = `{"id":"msg_1","type":"message","role":"assistant",
 "content":[{"type":"text","text":"Hello!"}],
 "stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":3}}`

func respond(status int, body string) func(int) (int, map[string]string, string) {
	return func(int) (int, map[string]string, string) { return status, nil, body }
}

func apiErrorBody(typ, msg string) string {
	return `{"type":"error","error":{"type":"` + typ + `","message":"` + msg + `"},"request_id":"req_body"}`
}

// --- request encoding ----------------------------------------------------------

func TestGenerate_RequestShape(t *testing.T) {
	api := newFakeAPI(t, respond(200, endTurn))
	c := api.client(t, WithMaxTokens(1000))

	_, err := c.Generate(context.Background(), agent.ModelRequest{
		System: "You are a test.",
		Messages: []agent.Message{
			{Role: agent.RoleUser, Content: "Find failed payments"},
			{Role: agent.RoleAssistant, Content: "Searching.", ToolCalls: []agent.ToolCall{
				{ID: "toolu_1", Name: "payment_search", Arguments: json.RawMessage(`{"status":"failed"}`)},
				{ID: "toolu_2", Name: "payment_details", Arguments: nil},
			}},
			{Role: agent.RoleTool, ToolCallID: "toolu_1", Content: "[pay_1]"},
			{Role: agent.RoleTool, ToolCallID: "toolu_2", Content: "error: not found", IsError: true},
			{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{ID: "toolu_3", Name: "payment_search", Arguments: json.RawMessage(`"not an object"`)}}},
			{Role: agent.RoleTool, ToolCallID: "toolu_3", Content: "[]"},
		},
		Tools: []agent.ToolSpec{
			{Name: "payment_search", Description: "Search payments.", InputSchema: json.RawMessage(`{"type":"object","properties":{"status":{"type":"string"}}}`)},
			{Name: "payment_details", Description: "Get one payment."},
		},
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}

	req := api.requests[0]
	for header, want := range map[string]string{
		"X-Api-Key":         "sk-test-secret",
		"Anthropic-Version": "2026-10-21",
		"Content-Type":      "application/json",
	} {
		if got := req.header.Get(header); got != want {
			t.Errorf("header %s = %q, want %q", header, got, want)
		}
	}

	want := `{
	  "model": "claude-haiku-5-5",
	  "max_tokens": 1000,
	  "system": "You are a test.",
	  "messages": [
	    {"role": "user", "content": [{"type": "text", "text": "Find failed payments"}]},
	    {"role": "assistant", "content": [
	      {"type": "text", "text": "Searching."},
	      {"type": "tool_use", "id": "toolu_1", "name": "payment_search", "input": {"status": "failed"}},
	      {"type": "tool_use", "id": "toolu_2", "name": "payment_details", "input": {}}
	    ]},
	    {"role": "user", "content": [
	      {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[pay_1]"},
	      {"type": "tool_result", "tool_use_id": "toolu_2", "content": "error: not found", "is_error": true}
	    ]},
	    {"role": "assistant", "content": [
	      {"type": "tool_use", "id": "toolu_3", "name": "payment_search", "input": {}}
	    ]},
	    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_3", "content": "[]"}]}
	  ],
	  "tools": [
	    {"name": "payment_search", "description": "Search payments.",
	     "input_schema": {"type": "object", "properties": {"status": {"type": "string"}}}},
	    {"name": "payment_details", "description": "Get one payment.", "input_schema": {"type": "object"}}
	  ]
	}`
	var wantBody map[string]any
	if err := json.Unmarshal([]byte(want), &wantBody); err != nil {
		t.Fatal(err)
	}
	gotJSON, _ := json.MarshalIndent(req.body, "", "  ")
	wantJSON, _ := json.MarshalIndent(wantBody, "", "  ")
	if string(gotJSON) != string(wantJSON) {
		t.Fatalf("request body =\n%s\nwant\n%s", gotJSON, wantJSON)
	}
}

func TestGenerate_InvalidConversation(t *testing.T) {
	api := newFakeAPI(t, respond(200, endTurn))
	c := api.client(t)

	tests := map[string][]agent.Message{
		"empty user message":      {{Role: agent.RoleUser}},
		"empty assistant message": {{Role: agent.RoleUser, Content: "x"}, {Role: agent.RoleAssistant}},
		"unknown role":            {{Role: "system", Content: "x"}},
	}
	for name, msgs := range tests {
		t.Run(name, func(t *testing.T) {
			if _, err := c.Generate(context.Background(), agent.ModelRequest{Messages: msgs}); err == nil {
				t.Fatal("expected error")
			}
		})
	}
	if api.count() != 0 {
		t.Fatalf("invalid conversations must not be sent; got %d requests", api.count())
	}
}

// --- response decoding -----------------------------------------------------------

func TestGenerate_ResponseDecoding(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		want    agent.ModelResponse
		wantErr error
	}{
		{
			name: "final text",
			body: endTurn,
			want: agent.ModelResponse{Content: "Hello!", Usage: agent.Usage{InputTokens: 12, OutputTokens: 3}},
		},
		{
			name: "text plus parallel tool calls, unknown blocks ignored",
			body: `{"content":[
				{"type":"thinking","thinking":"..."},
				{"type":"text","text":"Let me check."},
				{"type":"tool_use","id":"toolu_a","name":"payment_search","input":{"q":"failed"}},
				{"type":"tool_use","id":"toolu_b","name":"payment_details","input":{"id":"pay_1"}}],
				"stop_reason":"tool_use","usage":{"input_tokens":50,"output_tokens":20}}`,
			want: agent.ModelResponse{
				Content: "Let me check.",
				ToolCalls: []agent.ToolCall{
					{ID: "toolu_a", Name: "payment_search", Arguments: json.RawMessage(`{"q":"failed"}`)},
					{ID: "toolu_b", Name: "payment_details", Arguments: json.RawMessage(`{"id":"pay_1"}`)},
				},
				Usage: agent.Usage{InputTokens: 50, OutputTokens: 20},
			},
		},
		{
			name: "multiple text blocks are joined",
			body: `{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}],"stop_reason":"stop_sequence"}`,
			want: agent.ModelResponse{Content: "a\n\nb"},
		},
		{name: "max_tokens", body: `{"content":[{"type":"text","text":"cut"}],"stop_reason":"max_tokens"}`, wantErr: ErrMaxTokens},
		{name: "refusal", body: `{"content":[],"stop_reason":"refusal"}`, wantErr: ErrRefusal},
		{name: "context window", body: `{"content":[],"stop_reason":"model_context_window_exceeded"}`, wantErr: ErrContextWindowExceeded},
		{name: "pause_turn unsupported", body: `{"content":[],"stop_reason":"pause_turn"}`, wantErr: ErrUnexpectedResponse},
		{name: "tool_use stop without blocks", body: `{"content":[],"stop_reason":"tool_use"}`, wantErr: ErrUnexpectedResponse},
		{name: "end_turn with tool blocks", body: `{"content":[{"type":"tool_use","id":"x","name":"t","input":{}}],"stop_reason":"end_turn"}`, wantErr: ErrUnexpectedResponse},
		{name: "not JSON", body: `<html>oops</html>`, wantErr: ErrUnexpectedResponse},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			api := newFakeAPI(t, respond(200, tt.body))
			got, err := api.client(t).Generate(context.Background(), agent.ModelRequest{
				Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}},
			})
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("err = %v, want %v", err, tt.wantErr)
				}
				if api.count() != 1 {
					t.Fatalf("requests = %d; decoding errors must not be retried", api.count())
				}
				return
			}
			if err != nil {
				t.Fatalf("Generate: %v", err)
			}
			gotJSON, _ := json.Marshal(got)
			wantJSON, _ := json.Marshal(tt.want)
			if string(gotJSON) != string(wantJSON) {
				t.Fatalf("response = %s, want %s", gotJSON, wantJSON)
			}
		})
	}
}

// --- errors and retries ------------------------------------------------------------

func TestGenerate_APIErrorDetails(t *testing.T) {
	api := newFakeAPI(t, func(int) (int, map[string]string, string) {
		return 401, map[string]string{"request-id": "req_header"}, apiErrorBody("authentication_error", "invalid x-api-key")
	})
	_, err := api.client(t).Generate(context.Background(), agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})

	var ae *APIError
	if !errors.As(err, &ae) {
		t.Fatalf("err = %v, want *APIError", err)
	}
	if ae.StatusCode != 401 || ae.Type != "authentication_error" || ae.Message != "invalid x-api-key" || ae.RequestID != "req_header" {
		t.Fatalf("APIError = %+v", ae)
	}
	if strings.Contains(err.Error(), "sk-test-secret") {
		t.Fatalf("error leaks the API key: %v", err)
	}
	if api.count() != 1 {
		t.Fatalf("401 must not be retried; requests = %d", api.count())
	}
}

func TestGenerate_NonJSONErrorBodyIsNotEchoed(t *testing.T) {
	api := newFakeAPI(t, respond(502, "<html><body>secret proxy page</body></html>"))
	_, err := api.client(t, WithMaxRetries(0)).Generate(context.Background(),
		agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})

	var ae *APIError
	if !errors.As(err, &ae) || ae.Message != "Bad Gateway" || strings.Contains(err.Error(), "secret proxy") {
		t.Fatalf("err = %v", err)
	}
}

func TestGenerate_RetryPolicy(t *testing.T) {
	type reply struct {
		status  int
		headers map[string]string
		body    string
	}
	overloaded := reply{529, nil, apiErrorBody("overloaded_error", "Overloaded")}
	ok := reply{200, nil, endTurn}

	tests := []struct {
		name         string
		replies      []reply
		maxRetries   int
		wantRequests int
		wantOK       bool
	}{
		{"529 then success", []reply{overloaded, ok}, 2, 2, true},
		{"429 then 500 then success", []reply{{429, nil, apiErrorBody("rate_limit_error", "slow down")}, {500, nil, apiErrorBody("api_error", "boom")}, ok}, 2, 3, true},
		{"gives up after max retries", []reply{overloaded, overloaded, overloaded, ok}, 2, 3, false},
		{"retries disabled", []reply{overloaded, ok}, 0, 1, false},
		{"400 is not retried", []reply{{400, nil, apiErrorBody("invalid_request_error", "bad")}, ok}, 2, 1, false},
		{"x-should-retry false overrides 500", []reply{{500, map[string]string{"x-should-retry": "false"}, apiErrorBody("api_error", "no")}, ok}, 2, 1, false},
		{"x-should-retry true overrides 400", []reply{{400, map[string]string{"x-should-retry": "true"}, apiErrorBody("invalid_request_error", "try again")}, ok}, 2, 2, true},
		{"spend-cap 429 is not retried", []reply{{429, nil, `{"type":"error","error":{"type":"rate_limit_error","message":"cap","details":{"error_code":"enforced_spend_limit_reached"}}}`}, ok}, 2, 1, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			api := newFakeAPI(t, func(n int) (int, map[string]string, string) {
				r := tt.replies[n]
				return r.status, r.headers, r.body
			})
			_, err := api.client(t, WithMaxRetries(tt.maxRetries)).Generate(context.Background(),
				agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})

			if (err == nil) != tt.wantOK {
				t.Fatalf("err = %v, wantOK %v", err, tt.wantOK)
			}
			if api.count() != tt.wantRequests {
				t.Fatalf("requests = %d, want %d", api.count(), tt.wantRequests)
			}
			// Every attempt must send the identical body.
			for i := 1; i < api.count(); i++ {
				if api.requests[i].raw != api.requests[0].raw {
					t.Fatalf("retry %d sent a different body", i)
				}
			}
		})
	}
}

func TestGenerate_HonoursRetryAfter(t *testing.T) {
	api := newFakeAPI(t, func(n int) (int, map[string]string, string) {
		if n == 0 {
			return 429, map[string]string{"retry-after": "0.05"}, apiErrorBody("rate_limit_error", "wait")
		}
		return 200, nil, endTurn
	})
	c := api.client(t)
	c.backoff = func(int) time.Duration { return time.Hour } // must not be used

	start := time.Now()
	if _, err := c.Generate(context.Background(), agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}}); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if elapsed := time.Since(start); elapsed < 40*time.Millisecond || elapsed > 5*time.Second {
		t.Fatalf("elapsed %v, want about 50ms from retry-after", elapsed)
	}
}

func TestGenerate_TransportErrorIsRetried(t *testing.T) {
	var calls atomic.Int32
	c, err := New("sk-test", "claude-haiku-5-5", WithBaseURL("http://example.invalid"),
		WithHTTPClient(&http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if calls.Add(1) == 1 {
				return nil, errors.New("connection reset by peer")
			}
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(endTurn)), Header: http.Header{}}, nil
		})}))
	if err != nil {
		t.Fatal(err)
	}
	c.backoff = func(int) time.Duration { return time.Millisecond }

	got, err := c.Generate(context.Background(), agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})
	if err != nil || got.Content != "Hello!" || calls.Load() != 2 {
		t.Fatalf("Generate = (%+v, %v) after %d calls", got, err, calls.Load())
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestGenerate_ContextCancellation(t *testing.T) {
	t.Run("during backoff", func(t *testing.T) {
		api := newFakeAPI(t, respond(529, apiErrorBody("overloaded_error", "busy")))
		c := api.client(t)
		c.backoff = func(int) time.Duration { return time.Hour }

		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
		defer cancel()
		_, err := c.Generate(ctx, agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want context.DeadlineExceeded", err)
		}
		if api.count() != 1 {
			t.Fatalf("requests = %d, want 1", api.count())
		}
	})
	t.Run("already cancelled", func(t *testing.T) {
		api := newFakeAPI(t, respond(200, endTurn))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := api.client(t).Generate(ctx, agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}})
		if !errors.Is(err, context.Canceled) || api.count() != 0 {
			t.Fatalf("err = %v, requests = %d; want context.Canceled and no request", err, api.count())
		}
	})
}

func TestParseRetryAfter(t *testing.T) {
	future := time.Now().Add(3 * time.Second).UTC().Format(http.TimeFormat)
	tests := []struct {
		in       string
		min, max time.Duration
	}{
		{"", 0, 0},
		{"2", 2 * time.Second, 2 * time.Second},
		{"0.5", 500 * time.Millisecond, 500 * time.Millisecond},
		{"-1", 0, 0},
		{"soon", 0, 0},
		{future, time.Second, 3 * time.Second},
		{"Mon, 01 Jan 2001 00:00:00 GMT", 0, 0},
	}
	for _, tt := range tests {
		if got := parseRetryAfter(tt.in); got < tt.min || got > tt.max {
			t.Errorf("parseRetryAfter(%q) = %v, want in [%v, %v]", tt.in, got, tt.min, tt.max)
		}
	}
}

func TestExponentialBackoff(t *testing.T) {
	for attempt, base := range []time.Duration{500 * time.Millisecond, time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 8 * time.Second} {
		got := exponentialBackoff(attempt)
		if got < base || got > base+base/4 {
			t.Errorf("attempt %d: %v, want [%v, %v]", attempt, got, base, base+base/4)
		}
	}
}

func TestNew_Validation(t *testing.T) {
	if _, err := New("  ", "claude-haiku-5-5"); err == nil {
		t.Error("empty key accepted")
	}
	if _, err := New("sk", ""); err == nil {
		t.Error("empty model accepted")
	}
}

func TestGenerate_ConcurrentUse(t *testing.T) {
	api := newFakeAPI(t, respond(200, endTurn))
	c := api.client(t)

	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := c.Generate(context.Background(), agent.ModelRequest{Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}}); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if api.count() != 16 {
		t.Fatalf("requests = %d, want 16", api.count())
	}
}
