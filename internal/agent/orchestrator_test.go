package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"agent-skills-platform/internal/skill"
)

// The real registry must satisfy the orchestrator's consumer interface.
var _ SkillSource = (*skill.FileSystemSkillRegistry)(nil)

// --- fakes ------------------------------------------------------------------

// fakeSkills is an in-memory SkillSource.
type fakeSkills struct {
	docs    map[string]skill.Document
	listErr error
}

func (f *fakeSkills) List(ctx context.Context) ([]skill.Skill, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if f.listErr != nil {
		return nil, f.listErr
	}
	out := make([]skill.Skill, 0, len(f.docs))
	for _, name := range []string{"payment-analysis", "refund-processing", "no-instructions"} {
		if d, ok := f.docs[name]; ok {
			out = append(out, d.Skill)
		}
	}
	return out, nil
}

func (f *fakeSkills) GetDocument(ctx context.Context, name string) (*skill.Document, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d, ok := f.docs[name]
	if !ok {
		return nil, fmt.Errorf("get skill document: %q: %w", name, skill.ErrSkillNotFound)
	}
	return &d, nil
}

func newFakeSkills() *fakeSkills {
	return &fakeSkills{docs: map[string]skill.Document{
		"payment-analysis": {
			Skill: skill.Skill{
				Name: "payment-analysis", Description: "Analyze payment failures.", Version: "1.0.0",
				RequiredTools: []string{"payment_search"},
			},
			Instructions: "1. Search payments.\n2. Summarize failures.",
		},
		"refund-processing": {
			Skill: skill.Skill{
				Name: "refund-processing", Description: "Process refund requests.", Version: "1.0.0",
				RequiredTools: []string{"payment_search", "refund_create"},
			},
			Instructions: "Check the payment, then create the refund.",
		},
		"no-instructions": {
			Skill: skill.Skill{Name: "no-instructions", Description: "Broken.", Version: "1.0.0"},
		},
	}}
}

// scriptedModel replays responses in order and records every request.
// Safe for concurrent use.
type scriptedModel struct {
	mu        sync.Mutex
	responses []ModelResponse
	err       error
	requests  []ModelRequest
	// respond, if set, overrides responses (used by concurrent tests).
	respond func(req ModelRequest) (ModelResponse, error)
}

func (m *scriptedModel) Generate(ctx context.Context, req ModelRequest) (ModelResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.requests = append(m.requests, req)
	if m.respond != nil {
		return m.respond(req)
	}
	if m.err != nil {
		return ModelResponse{}, m.err
	}
	if len(m.responses) == 0 {
		return ModelResponse{}, errors.New("scriptedModel: no responses left")
	}
	r := m.responses[0]
	m.responses = m.responses[1:]
	return r, nil
}

func (m *scriptedModel) calls() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.requests)
}

func final(text string) ModelResponse { return ModelResponse{Content: text} }

func callTool(id, name, args string) ModelResponse {
	return ModelResponse{ToolCalls: []ToolCall{{ID: id, Name: name, Arguments: json.RawMessage(args)}}}
}

// recordingTool counts calls and returns a fixed output.
type recordingTool struct {
	name  string
	calls atomic.Int32
	fn    func(ctx context.Context, args json.RawMessage) (string, error)

	mu       sync.Mutex
	lastArgs json.RawMessage
}

func (t *recordingTool) Spec() ToolSpec {
	return ToolSpec{Name: t.name, Description: t.name + " tool", InputSchema: json.RawMessage(`{"type":"object"}`)}
}

func (t *recordingTool) Call(ctx context.Context, args json.RawMessage) (string, error) {
	t.calls.Add(1)
	t.mu.Lock()
	t.lastArgs = args
	t.mu.Unlock()
	if t.fn != nil {
		return t.fn(ctx, args)
	}
	return t.name + " ok", nil
}

type fixture struct {
	orch   *Orchestrator
	model  *scriptedModel
	search *recordingTool
	refund *recordingTool
	skills *fakeSkills
}

func newFixture(t *testing.T, responses []ModelResponse, opts ...Option) *fixture {
	t.Helper()
	f := &fixture{
		model:  &scriptedModel{responses: responses},
		search: &recordingTool{name: "payment_search"},
		refund: &recordingTool{name: "refund_create"},
		skills: newFakeSkills(),
	}
	box, err := NewToolbox(f.search, f.refund)
	if err != nil {
		t.Fatal(err)
	}
	f.orch, err = New(f.skills, f.model, box, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func specNames(specs []ToolSpec) []string {
	out := []string{}
	for _, s := range specs {
		out = append(out, s.Name)
	}
	return out
}

// --- explicit skill, happy paths --------------------------------------------

func TestRun_ExplicitSkillDirectAnswer(t *testing.T) {
	f := newFixture(t, []ModelResponse{final("No failures today.")})

	res, err := f.orch.Run(context.Background(), Task{Input: "  Any failed payments?  ", Skill: "payment-analysis"})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Output != "No failures today." || res.SelectedBy != SelectedExplicitly ||
		res.ModelCalls != 1 || res.Skill.Name != "payment-analysis" || len(res.ToolCalls) != 0 {
		t.Fatalf("unexpected result: %+v", res)
	}

	req := f.model.requests[0]
	for _, want := range []string{`"payment-analysis"`, "Analyze payment failures.", "1. Search payments."} {
		if !strings.Contains(req.System, want) {
			t.Errorf("system prompt missing %q:\n%s", want, req.System)
		}
	}
	if want := []Message{{Role: RoleUser, Content: "Any failed payments?"}}; !reflect.DeepEqual(req.Messages, want) {
		t.Errorf("messages = %+v, want %+v (trimmed input)", req.Messages, want)
	}
	// Least privilege: refund_create is in the toolbox but not required by the skill.
	if got := specNames(req.Tools); !reflect.DeepEqual(got, []string{"payment_search"}) {
		t.Errorf("tools offered = %v, want [payment_search]", got)
	}
}

func TestRun_ToolLoop(t *testing.T) {
	f := newFixture(t, []ModelResponse{
		callTool("call-1", "payment_search", `{"status":"failed"}`),
		final("2 payments failed: card declined."),
	})

	res, err := f.orch.Run(context.Background(), Task{Input: "Analyze failures", Skill: "payment-analysis"})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Output != "2 payments failed: card declined." || res.ModelCalls != 2 {
		t.Fatalf("unexpected result: %+v", res)
	}
	if got := string(f.search.lastArgs); got != `{"status":"failed"}` {
		t.Fatalf("tool args = %s", got)
	}

	if len(res.ToolCalls) != 1 {
		t.Fatalf("ToolCalls = %+v, want 1", res.ToolCalls)
	}
	inv := res.ToolCalls[0]
	if inv.Step != 1 || inv.ID != "call-1" || inv.Name != "payment_search" ||
		inv.Output != "payment_search ok" || inv.Error != "" || inv.Duration < 0 {
		t.Fatalf("invocation = %+v", inv)
	}

	// The second request must carry the assistant tool call and its result.
	second := f.model.requests[1].Messages
	if len(second) != 3 {
		t.Fatalf("second request has %d messages, want 3: %+v", len(second), second)
	}
	if second[1].Role != RoleAssistant || len(second[1].ToolCalls) != 1 || second[1].ToolCalls[0].ID != "call-1" {
		t.Errorf("assistant message = %+v", second[1])
	}
	if want := (Message{Role: RoleTool, ToolCallID: "call-1", Content: "payment_search ok"}); !reflect.DeepEqual(second[2], want) {
		t.Errorf("tool message = %+v, want %+v", second[2], want)
	}
	// Earlier requests must not be mutated by later appends.
	if n := len(f.model.requests[0].Messages); n != 1 {
		t.Errorf("first request now has %d messages, want 1", n)
	}
}

func TestRun_MultipleToolCallsInOneStepRunInOrder(t *testing.T) {
	f := newFixture(t, []ModelResponse{
		{ToolCalls: []ToolCall{
			{ID: "a", Name: "payment_search", Arguments: json.RawMessage(`{"id":1}`)},
			{ID: "b", Name: "refund_create", Arguments: json.RawMessage(`{"id":1}`)},
		}},
		final("Refunded."),
	})

	res, err := f.orch.Run(context.Background(), Task{Input: "Refund payment 1", Skill: "refund-processing"})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if got := []string{res.ToolCalls[0].ID, res.ToolCalls[1].ID}; !reflect.DeepEqual(got, []string{"a", "b"}) {
		t.Fatalf("invocation order = %v", got)
	}
	msgs := f.model.requests[1].Messages
	if msgs[2].ToolCallID != "a" || msgs[3].ToolCallID != "b" {
		t.Fatalf("tool result order = %q, %q", msgs[2].ToolCallID, msgs[3].ToolCallID)
	}
}

// --- tool failures are reported to the model, not fatal -------------------------

func TestRun_ToolFailuresAreFedBackToModel(t *testing.T) {
	tests := []struct {
		name        string
		call        ModelResponse
		toolFn      func(context.Context, json.RawMessage) (string, error)
		opts        []Option
		wantErrPart string
		wantExec    bool
	}{
		{
			name:        "tool not allowed for skill",
			call:        callTool("1", "refund_create", `{}`), // exists in toolbox, not required by payment-analysis
			wantErrPart: `tool "refund_create" is not available`,
		},
		{
			name:        "unknown tool",
			call:        callTool("1", "rm_rf", `{}`),
			wantErrPart: `tool "rm_rf" is not available`,
		},
		{
			name:        "invalid JSON arguments",
			call:        callTool("1", "payment_search", `{not json`),
			wantErrPart: "not valid JSON",
		},
		{
			name:        "tool returns error",
			call:        callTool("1", "payment_search", `{}`),
			toolFn:      func(context.Context, json.RawMessage) (string, error) { return "", errors.New("upstream 503") },
			wantErrPart: "upstream 503",
			wantExec:    true,
		},
		{
			name:        "tool panics",
			call:        callTool("1", "payment_search", `{}`),
			toolFn:      func(context.Context, json.RawMessage) (string, error) { panic("nil pointer") },
			wantErrPart: "tool panicked: nil pointer",
			wantExec:    true,
		},
		{
			name: "tool exceeds per-call timeout",
			call: callTool("1", "payment_search", `{}`),
			toolFn: func(ctx context.Context, _ json.RawMessage) (string, error) {
				<-ctx.Done()
				return "", ctx.Err()
			},
			opts:        []Option{WithToolTimeout(10 * time.Millisecond)},
			wantErrPart: "deadline exceeded",
			wantExec:    true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t, []ModelResponse{tt.call, final("recovered")}, tt.opts...)
			f.search.fn = tt.toolFn

			res, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"})
			if err != nil {
				t.Fatalf("Run: %v (tool failures must not abort the run)", err)
			}
			if res.Output != "recovered" {
				t.Fatalf("Output = %q", res.Output)
			}
			inv := res.ToolCalls[0]
			if !strings.Contains(inv.Error, tt.wantErrPart) || inv.Output != "" {
				t.Fatalf("invocation = %+v, want Error containing %q", inv, tt.wantErrPart)
			}
			toolMsg := f.model.requests[1].Messages[2]
			if toolMsg.Role != RoleTool || !toolMsg.IsError || !strings.HasPrefix(toolMsg.Content, "error: ") ||
				!strings.Contains(toolMsg.Content, tt.wantErrPart) {
				t.Fatalf("tool message = %+v", toolMsg)
			}
			executed := f.search.calls.Load()+f.refund.calls.Load() > 0
			if executed != tt.wantExec {
				t.Fatalf("tool executed = %v, want %v", executed, tt.wantExec)
			}
		})
	}
}

func TestRun_EmptyArgumentsDefaultToObject(t *testing.T) {
	f := newFixture(t, []ModelResponse{callTool("1", "payment_search", ""), final("done")})

	if _, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"}); err != nil {
		t.Fatal(err)
	}
	if got := string(f.search.lastArgs); got != "{}" {
		t.Fatalf("args = %q, want {}", got)
	}
}

func TestRun_ToolOutputIsTruncated(t *testing.T) {
	f := newFixture(t, []ModelResponse{callTool("1", "payment_search", `{}`), final("done")})
	f.search.fn = func(context.Context, json.RawMessage) (string, error) {
		return strings.Repeat("ö", maxToolOutputBytes), nil // 2 bytes per rune
	}

	res, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"})
	if err != nil {
		t.Fatal(err)
	}
	out := res.ToolCalls[0].Output
	if !strings.HasSuffix(out, "…[truncated]") {
		t.Fatalf("output not marked as truncated (len %d)", len(out))
	}
	body := strings.TrimSuffix(out, "…[truncated]")
	if len(body) > maxToolOutputBytes || !strings.HasSuffix(body, "ö") {
		t.Fatalf("truncated body has %d bytes or splits a rune", len(body))
	}
}

// --- run-level failures ----------------------------------------------------------

func TestRun_MaxStepsExceeded(t *testing.T) {
	loop := callTool("x", "payment_search", `{}`)
	f := newFixture(t, []ModelResponse{loop, loop, loop, loop}, WithMaxSteps(3))

	res, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"})
	if !errors.Is(err, ErrMaxStepsExceeded) {
		t.Fatalf("err = %v, want ErrMaxStepsExceeded", err)
	}
	if res == nil || res.ModelCalls != 3 || len(res.ToolCalls) != 3 || res.Output != "" {
		t.Fatalf("partial result = %+v, want 3 model and 3 tool calls", res)
	}
}

func TestRun_FailsBeforeCallingModel(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	tests := []struct {
		name       string
		ctx        context.Context
		task       Task
		wantErr    error
		wantResult bool
	}{
		{"empty input", context.Background(), Task{Input: " \n ", Skill: "payment-analysis"}, ErrEmptyTask, false},
		{"unknown skill", context.Background(), Task{Input: "go", Skill: "nope"}, skill.ErrSkillNotFound, true},
		{"skill without instructions", context.Background(), Task{Input: "go", Skill: "no-instructions"}, skill.ErrMalformedSkill, true},
		{"cancelled context", cancelled, Task{Input: "go", Skill: "payment-analysis"}, context.Canceled, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t, []ModelResponse{final("should not be used")})
			res, err := f.orch.Run(tt.ctx, tt.task)
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("err = %v, want %v", err, tt.wantErr)
			}
			if (res != nil) != tt.wantResult {
				t.Fatalf("result = %+v, want non-nil: %v", res, tt.wantResult)
			}
			if n := f.model.calls(); n != 0 {
				t.Fatalf("model called %d times, want 0", n)
			}
		})
	}
}

func TestRun_MissingRequiredTools(t *testing.T) {
	model := &scriptedModel{responses: []ModelResponse{final("x")}}
	box, err := NewToolbox(&recordingTool{name: "payment_search"}) // refund_create missing
	if err != nil {
		t.Fatal(err)
	}
	orch, err := New(newFakeSkills(), model, box)
	if err != nil {
		t.Fatal(err)
	}

	res, err := orch.Run(context.Background(), Task{Input: "refund it", Skill: "refund-processing"})
	if !errors.Is(err, ErrMissingTools) {
		t.Fatalf("err = %v, want ErrMissingTools", err)
	}
	if !strings.Contains(err.Error(), "refund_create") || strings.Contains(err.Error(), `"payment_search"`) {
		t.Fatalf("error should name exactly the missing tools: %v", err)
	}
	if res == nil || res.Skill.Name != "refund-processing" {
		t.Fatalf("result = %+v, want skill recorded", res)
	}
	if model.calls() != 0 {
		t.Fatal("model must not be called when tools are missing")
	}
}

func TestRun_ModelErrorIsWrapped(t *testing.T) {
	errProvider := errors.New("provider rate limited")
	f := newFixture(t, nil)
	f.model.err = errProvider

	res, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"})
	if !errors.Is(err, errProvider) {
		t.Fatalf("err = %v, want wrapped provider error", err)
	}
	if res == nil || res.ModelCalls != 1 {
		t.Fatalf("partial result = %+v", res)
	}
}

func TestRun_CancellationDuringToolStopsRun(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f := newFixture(t, []ModelResponse{
		{ToolCalls: []ToolCall{
			{ID: "1", Name: "payment_search", Arguments: json.RawMessage(`{}`)},
			{ID: "2", Name: "payment_search", Arguments: json.RawMessage(`{}`)},
		}},
		final("unreachable"),
	})
	f.search.fn = func(context.Context, json.RawMessage) (string, error) {
		cancel() // e.g. the HTTP client disconnected mid-run
		return "partial", nil
	}

	res, err := f.orch.Run(ctx, Task{Input: "go", Skill: "payment-analysis"})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if n := f.search.calls.Load(); n != 1 {
		t.Fatalf("tool called %d times, want 1 (stop after cancellation)", n)
	}
	if f.model.calls() != 1 || len(res.ToolCalls) != 1 {
		t.Fatalf("model calls = %d, invocations = %d; want 1 and 1", f.model.calls(), len(res.ToolCalls))
	}
}

// --- automatic skill selection ----------------------------------------------------

func TestRun_ModelSelectsSkill(t *testing.T) {
	for _, answer := range []string{"refund-processing", "`refund-processing`\n", ` "Refund-Processing". `} {
		t.Run(answer, func(t *testing.T) {
			f := newFixture(t, []ModelResponse{final(answer), final("Refund created.")})

			res, err := f.orch.Run(context.Background(), Task{Input: "Please refund order 42"})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if res.Skill.Name != "refund-processing" || res.SelectedBy != SelectedByModel ||
				res.ModelCalls != 2 || res.Output != "Refund created." {
				t.Fatalf("unexpected result: %+v", res)
			}

			sel := f.model.requests[0]
			if len(sel.Tools) != 0 {
				t.Errorf("selection request offered tools: %v", specNames(sel.Tools))
			}
			for _, want := range []string{"- payment-analysis: Analyze payment failures.", "- refund-processing: Process refund requests."} {
				if !strings.Contains(sel.System, want) {
					t.Errorf("selection prompt missing %q:\n%s", want, sel.System)
				}
			}
			// Progressive disclosure: no instructions in the selection prompt.
			if strings.Contains(sel.System, "create the refund") {
				t.Errorf("selection prompt leaks instructions:\n%s", sel.System)
			}
			if !strings.Contains(f.model.requests[1].System, "Check the payment, then create the refund.") {
				t.Errorf("execution prompt missing instructions")
			}
		})
	}
}

func TestRun_SelectionFailures(t *testing.T) {
	errList := errors.New("registry unavailable")
	tests := []struct {
		name      string
		answer    ModelResponse
		skills    func(*fakeSkills)
		wantErr   error
		wantCalls int
	}{
		{"model answers none", final("none"), nil, ErrNoSuitableSkill, 1},
		{"hallucinated skill", final("crypto-trading"), nil, ErrInvalidSelection, 1},
		{"path-like answer", final("../../etc/passwd"), nil, ErrInvalidSelection, 1},
		{"tool call instead of answer", callTool("1", "payment_search", `{}`), nil, ErrInvalidSelection, 1},
		{"empty registry", final("x"), func(s *fakeSkills) { s.docs = map[string]skill.Document{} }, ErrNoSuitableSkill, 0},
		{"registry error", final("x"), func(s *fakeSkills) { s.listErr = errList }, errList, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t, []ModelResponse{tt.answer})
			if tt.skills != nil {
				tt.skills(f.skills)
			}
			res, err := f.orch.Run(context.Background(), Task{Input: "do something"})
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("err = %v, want %v", err, tt.wantErr)
			}
			// The selection attempt must stay measurable even though it failed.
			if res == nil || res.Skill.Name != "" || res.SelectedBy != SelectedByModel || res.ModelCalls != tt.wantCalls {
				t.Fatalf("result = %+v, want no skill, selected by model, %d model calls", res, tt.wantCalls)
			}
			if f.model.calls() != tt.wantCalls {
				t.Fatalf("model calls = %d, want %d", f.model.calls(), tt.wantCalls)
			}
			if f.search.calls.Load()+f.refund.calls.Load() != 0 {
				t.Fatal("no tool may run when selection fails")
			}
		})
	}
}

// --- construction --------------------------------------------------------------------

func TestNewToolbox(t *testing.T) {
	a := &recordingTool{name: "a"}
	tests := []struct {
		name    string
		tools   []Tool
		wantErr string
	}{
		{"ok", []Tool{a, &recordingTool{name: "b"}}, ""},
		{"empty", nil, ""},
		{"duplicate", []Tool{a, &recordingTool{name: "a"}}, `duplicate tool "a"`},
		{"empty name", []Tool{&recordingTool{name: ""}}, "empty name"},
		{"nil tool", []Tool{nil}, "nil"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			box, err := NewToolbox(tt.tools...)
			if tt.wantErr == "" {
				if err != nil || box == nil {
					t.Fatalf("NewToolbox: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) || box != nil {
				t.Fatalf("err = %v, want containing %q", err, tt.wantErr)
			}
		})
	}
}

func TestNew_RequiresDependencies(t *testing.T) {
	box, _ := NewToolbox()
	model := &scriptedModel{}
	src := newFakeSkills()
	tests := []struct {
		name   string
		skills SkillSource
		model  Model
		tools  *Toolbox
	}{
		{"nil skills", nil, model, box},
		{"nil model", src, nil, box},
		{"nil toolbox", src, model, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if o, err := New(tt.skills, tt.model, tt.tools); err == nil || o != nil {
				t.Fatalf("New = (%v, %v), want error", o, err)
			}
		})
	}
}

// --- concurrency ----------------------------------------------------------------------

func TestRun_Concurrent(t *testing.T) {
	model := &scriptedModel{respond: func(req ModelRequest) (ModelResponse, error) {
		last := req.Messages[len(req.Messages)-1]
		if last.Role == RoleUser {
			return callTool("c", "payment_search", `{}`), nil
		}
		return final("answer for " + req.Messages[0].Content), nil
	}}
	search := &recordingTool{name: "payment_search"}
	box, err := NewToolbox(search)
	if err != nil {
		t.Fatal(err)
	}
	orch, err := New(newFakeSkills(), model, box)
	if err != nil {
		t.Fatal(err)
	}

	const runs = 32
	var wg sync.WaitGroup
	errs := make(chan error, runs)
	for i := range runs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			input := fmt.Sprintf("task %d", i)
			res, err := orch.Run(context.Background(), Task{Input: input, Skill: "payment-analysis"})
			switch {
			case err != nil:
				errs <- err
			case res.Output != "answer for "+input:
				errs <- fmt.Errorf("run %d got output %q (state leaked between runs)", i, res.Output)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if n := search.calls.Load(); n != runs {
		t.Errorf("tool calls = %d, want %d", n, runs)
	}
}

// --- integration with the filesystem registry ------------------------------------

func TestRun_WithFilesystemRegistry(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "payment-analysis")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	md := "---\nname: payment-analysis\ndescription: Analyze payments.\nversion: 1.0.0\n" +
		"required_tools: [payment_search]\n---\n\n# Payment Analysis\n\nGroup failures by reason.\n"
	if err := os.WriteFile(filepath.Join(dir, skill.SkillFileName), []byte(md), 0o644); err != nil {
		t.Fatal(err)
	}
	reg, err := skill.NewFileSystemSkillRegistry(root, skill.WithLogger(slog.New(slog.NewTextHandler(io.Discard, nil))))
	if err != nil {
		t.Fatal(err)
	}

	model := &scriptedModel{responses: []ModelResponse{final("payment-analysis"), final("done")}}
	box, _ := NewToolbox(&recordingTool{name: "payment_search"})
	orch, err := New(reg, model, box)
	if err != nil {
		t.Fatal(err)
	}

	res, err := orch.Run(context.Background(), Task{Input: "why did payments fail?"})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Skill.Name != "payment-analysis" || res.Output != "done" {
		t.Fatalf("result = %+v", res)
	}
	if !strings.HasSuffix(model.requests[1].System, "# Payment Analysis\n\nGroup failures by reason.") {
		t.Fatalf("execution prompt = %q", model.requests[1].System)
	}
}

func TestRun_UsageIsSummedAcrossAllModelCalls(t *testing.T) {
	selection := final("payment-analysis")
	selection.Usage = Usage{InputTokens: 100, OutputTokens: 5}
	step1 := callTool("1", "payment_search", `{}`)
	step1.Usage = Usage{InputTokens: 200, OutputTokens: 20}
	step2 := final("done")
	step2.Usage = Usage{InputTokens: 300, OutputTokens: 30}
	f := newFixture(t, []ModelResponse{selection, step1, step2})

	res, err := f.orch.Run(context.Background(), Task{Input: "analyze"})
	if err != nil {
		t.Fatal(err)
	}
	if want := (Usage{InputTokens: 600, OutputTokens: 55}); res.Usage != want {
		t.Fatalf("Usage = %+v, want %+v", res.Usage, want)
	}
	if f.model.requests[2].Messages[2].IsError {
		t.Fatal("successful tool result must not be marked as error")
	}
}

func TestRun_FailedSelectionKeepsUsage(t *testing.T) {
	none := final("none")
	none.Usage = Usage{InputTokens: 120, OutputTokens: 2}
	f := newFixture(t, []ModelResponse{none})

	res, err := f.orch.Run(context.Background(), Task{Input: "write a haiku"})
	if !errors.Is(err, ErrNoSuitableSkill) {
		t.Fatalf("err = %v, want ErrNoSuitableSkill", err)
	}
	if res == nil || res.ModelCalls != 1 || res.Usage != none.Usage {
		t.Fatalf("result = %+v, want the selection call and its usage recorded", res)
	}
}

func TestRun_ExecutionPromptContainsToday(t *testing.T) {
	fixed := time.Date(2026, 11, 26, 15, 4, 5, 0, time.UTC)
	f := newFixture(t, []ModelResponse{final("ok")}, WithClock(func() time.Time { return fixed }))

	if _, err := f.orch.Run(context.Background(), Task{Input: "yesterday's failures", Skill: "payment-analysis"}); err != nil {
		t.Fatal(err)
	}
	if want := "Today's date is 2026-11-26 (Thursday)."; !strings.Contains(f.model.requests[0].System, want) {
		t.Fatalf("system prompt missing %q:\n%s", want, f.model.requests[0].System)
	}
}

func TestRun_DefaultClockIsWallClock(t *testing.T) {
	f := newFixture(t, []ModelResponse{final("ok")}, WithClock(nil)) // nil is ignored
	if _, err := f.orch.Run(context.Background(), Task{Input: "go", Skill: "payment-analysis"}); err != nil {
		t.Fatal(err)
	}
	today := time.Now().Format("2006-01-02")
	yesterday := time.Now().Add(-24 * time.Hour).Format("2006-01-02") // in case the test runs at midnight
	if sys := f.model.requests[0].System; !strings.Contains(sys, today) && !strings.Contains(sys, yesterday) {
		t.Fatalf("system prompt does not contain today's date %s:\n%s", today, sys)
	}
}
