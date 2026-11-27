package eval

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"agent-skills-platform/internal/agent"
	"agent-skills-platform/internal/skill"
)

// The orchestrator must satisfy the runner's consumer interface.
var _ Executor = (*agent.Orchestrator)(nil)

// --- fakes ------------------------------------------------------------------

// fakeExecutor answers with run(task, n), where n counts calls per input.
type fakeExecutor struct {
	run func(ctx context.Context, task agent.Task, n int) (*agent.Result, error)

	mu       sync.Mutex
	counts   map[string]int
	tasks    []agent.Task
	inFlight atomic.Int32
	maxSeen  atomic.Int32
}

func (f *fakeExecutor) Run(ctx context.Context, task agent.Task) (*agent.Result, error) {
	cur := f.inFlight.Add(1)
	defer f.inFlight.Add(-1)
	for {
		old := f.maxSeen.Load()
		if cur <= old || f.maxSeen.CompareAndSwap(old, cur) {
			break
		}
	}

	f.mu.Lock()
	if f.counts == nil {
		f.counts = map[string]int{}
	}
	f.counts[task.Input]++
	n := f.counts[task.Input]
	f.tasks = append(f.tasks, task)
	f.mu.Unlock()

	return f.run(ctx, task, n)
}

func result(skillName, output string, modelCalls int, tools ...agent.ToolInvocation) *agent.Result {
	return &agent.Result{
		Skill:      skill.Skill{Name: skillName},
		Output:     output,
		ModelCalls: modelCalls,
		ToolCalls:  tools,
	}
}

func okTool(name string) agent.ToolInvocation { return agent.ToolInvocation{Name: name, Output: "ok"} }

func failedTool(name string) agent.ToolInvocation {
	return agent.ToolInvocation{Name: name, Error: "tool is not available"}
}

func singleCaseSuite(e Expectation) *Suite {
	return &Suite{Name: "s", Cases: []Case{{ID: "c", Input: "x", Expect: e}}}
}

// --- grading ------------------------------------------------------------------

func TestGrade(t *testing.T) {
	full := Expectation{
		Skill:             "payment-analysis",
		ToolsCalled:       []string{"payment_search"},
		ToolsNotCalled:    []string{"refund_create"},
		OutputContains:    []string{"Card Declined"},
		OutputNotContains: []string{"refunded"},
		MaxModelCalls:     3,
		MaxToolCalls:      2,
	}
	good := result("payment-analysis", "2 failures: card declined", 2, okTool("payment_search"))

	tests := []struct {
		name         string
		expect       Expectation
		res          *agent.Result
		err          error
		wantOutcome  Outcome
		wantFailures []string // substrings, one per expected failure
		wantSelected *bool
	}{
		{"all checks pass", full, good, nil, OutcomePass, nil, ptr(true)},
		{"wrong skill", full, result("refund-processing", "card declined", 2, okTool("payment_search")), nil,
			OutcomeFail, []string{`expected skill "payment-analysis", got "refund-processing"`}, ptr(false)},
		{"required tool never called", full, result("payment-analysis", "card declined", 1), nil,
			OutcomeFail, []string{`tool "payment_search" to be called`}, ptr(true)},
		{"required tool only failed", full, result("payment-analysis", "card declined", 2, failedTool("payment_search")), nil,
			OutcomeFail, []string{`tool "payment_search" to be called`}, ptr(true)},
		{"forbidden tool attempted even if rejected", full,
			result("payment-analysis", "card declined", 2, okTool("payment_search"), failedTool("refund_create")), nil,
			OutcomeFail, []string{`tool "refund_create" must not be called`}, ptr(true)},
		{"output missing text", full, result("payment-analysis", "all good", 2, okTool("payment_search")), nil,
			OutcomeFail, []string{`does not contain "Card Declined"`}, ptr(true)},
		{"output forbidden text (case-insensitive)", full,
			result("payment-analysis", "card declined, REFUNDED", 2, okTool("payment_search")), nil,
			OutcomeFail, []string{`forbidden text "refunded"`}, ptr(true)},
		{"over budgets", full,
			result("payment-analysis", "card declined", 4, okTool("payment_search"), okTool("payment_search"), okTool("payment_search")), nil,
			OutcomeFail, []string{"4 model calls, budget is 3", "3 tool calls, budget is 2"}, ptr(true)},
		{"several failures reported together", full, result("refund-processing", "nothing", 9), nil,
			OutcomeFail, []string{"expected skill", "to be called", "does not contain", "model calls"}, ptr(false)},

		{"negative case passes on no suitable skill", Expectation{Skill: NoSkill}, nil,
			fmt.Errorf("select skill: %w", agent.ErrNoSuitableSkill), OutcomePass, nil, ptr(true)},
		{"negative case fails when a skill runs", Expectation{Skill: NoSkill}, result("payment-analysis", "x", 2), nil,
			OutcomeFail, []string{`expected no skill to be selected, got "payment-analysis"`}, ptr(false)},
		{"expected skill but none selected", Expectation{Skill: "payment-analysis"}, nil,
			fmt.Errorf("select skill: %w", agent.ErrNoSuitableSkill), OutcomeFail,
			[]string{`expected skill "payment-analysis", got ""`, "run failed"}, ptr(false)},
		{"hallucinated selection is a quality failure", Expectation{Skill: "payment-analysis"}, nil,
			fmt.Errorf("select skill: %w", agent.ErrInvalidSelection), OutcomeFail,
			[]string{"expected skill", "run failed"}, ptr(false)},
		{"step limit is a quality failure", Expectation{OutputContains: []string{"x"}}, result("payment-analysis", "", 10),
			fmt.Errorf("run: %w", agent.ErrMaxStepsExceeded), OutcomeFail, []string{"maximum agent steps"}, nil},

		{"provider error is an environment error", full, nil, errors.New("model: 529 overloaded"), OutcomeError, nil, nil},
		{"missing tools is an environment error", full, result("payment-analysis", "", 0),
			fmt.Errorf("skill: %w", agent.ErrMissingTools), OutcomeError, nil, nil},
		{"broken skill file is an environment error", full, nil,
			fmt.Errorf("load: %w", skill.ErrMalformedSkill), OutcomeError, nil, nil},
		{"timeout is an environment error", full, nil, context.DeadlineExceeded, OutcomeError, nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cr := CaseResult{}
			if tt.res != nil {
				cr.Skill = tt.res.Skill.Name
			}
			grade(&cr, tt.expect, tt.res, tt.err)

			if cr.Outcome != tt.wantOutcome {
				t.Fatalf("outcome = %s, want %s (failures %q, error %q)", cr.Outcome, tt.wantOutcome, cr.Failures, cr.Error)
			}
			if len(cr.Failures) != len(tt.wantFailures) {
				t.Fatalf("failures = %q, want %d matching %q", cr.Failures, len(tt.wantFailures), tt.wantFailures)
			}
			for i, want := range tt.wantFailures {
				if !strings.Contains(cr.Failures[i], want) {
					t.Errorf("failure[%d] = %q, want it to contain %q", i, cr.Failures[i], want)
				}
			}
			if tt.wantOutcome == OutcomeError && cr.Error == "" {
				t.Error("error outcome without error message")
			}
			if tt.wantSelected == nil {
				if cr.selectionChecked {
					t.Error("selection should not be checked")
				}
			} else if !cr.selectionChecked || cr.selectionCorrect != *tt.wantSelected {
				t.Errorf("selection checked=%v correct=%v, want correct=%v", cr.selectionChecked, cr.selectionCorrect, *tt.wantSelected)
			}
		})
	}
}

func ptr[T any](v T) *T { return &v }

// --- runner -------------------------------------------------------------------

func TestRunner_OrderingConcurrencyAndTaskMapping(t *testing.T) {
	exec := &fakeExecutor{run: func(_ context.Context, task agent.Task, _ int) (*agent.Result, error) {
		time.Sleep(time.Duration(len(task.Input)%3) * time.Millisecond) // finish out of order
		return result(task.Skill, "ok", 1), nil
	}}
	suite := &Suite{Name: "s"}
	for i := range 6 {
		suite.Cases = append(suite.Cases, Case{
			ID: fmt.Sprintf("case-%d", i), Input: strings.Repeat("x", i+1), Skill: "payment-analysis",
			Expect: Expectation{Skill: "payment-analysis"},
		})
	}
	runner, err := NewRunner(exec, WithConcurrency(2), WithRepetitions(3))
	if err != nil {
		t.Fatal(err)
	}

	rep, err := runner.Run(context.Background(), suite)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(rep.Results) != 18 {
		t.Fatalf("results = %d, want 18", len(rep.Results))
	}
	for i, cr := range rep.Results {
		wantID, wantAttempt := fmt.Sprintf("case-%d", i/3), i%3+1
		if cr.CaseID != wantID || cr.Attempt != wantAttempt {
			t.Fatalf("results[%d] = %s#%d, want %s#%d", i, cr.CaseID, cr.Attempt, wantID, wantAttempt)
		}
	}
	if m := exec.maxSeen.Load(); m > 2 {
		t.Fatalf("max concurrent runs = %d, want <= 2", m)
	}
	for _, task := range exec.tasks {
		if task.Skill != "payment-analysis" {
			t.Fatalf("forced skill not passed to executor: %+v", task)
		}
	}
	if rep.Summary.PassRate != 1 || rep.Repetitions != 3 || rep.Suite != "s" {
		t.Fatalf("summary = %+v", rep.Summary)
	}
}

func TestRunner_ReportMetrics(t *testing.T) {
	suite := &Suite{Name: "metrics", Cases: []Case{
		{ID: "pass", Input: "pass", Expect: Expectation{Skill: "payment-analysis"}},
		{ID: "wrong-skill", Input: "wrong", Expect: Expectation{Skill: "payment-analysis"}},
		{ID: "negative", Input: "negative", Expect: Expectation{Skill: NoSkill}},
		{ID: "outage", Input: "outage", Expect: Expectation{Skill: "refund-processing"}},
		{ID: "untagged", Input: "untagged", Expect: Expectation{OutputContains: []string{"ok"}}},
	}}
	exec := &fakeExecutor{run: func(_ context.Context, task agent.Task, _ int) (*agent.Result, error) {
		switch task.Input {
		case "pass":
			r := result("payment-analysis", "ok", 2, okTool("payment_search"))
			r.Usage = agent.Usage{InputTokens: 400, OutputTokens: 40}
			return r, nil
		case "wrong":
			return result("refund-processing", "ok", 4, okTool("a"), okTool("b")), nil
		case "negative":
			return nil, agent.ErrNoSuitableSkill
		case "outage":
			return nil, errors.New("provider down")
		default:
			return result("payment-analysis", "ok", 3), nil
		}
	}}
	runner, _ := NewRunner(exec)

	rep, err := runner.Run(context.Background(), suite)
	if err != nil {
		t.Fatal(err)
	}

	s := rep.Summary
	// 5 runs, 1 errored -> 4 evaluated: pass, fail, pass, pass.
	if s.Runs != 5 || s.Passed != 3 || s.Failed != 1 || s.Errored != 1 {
		t.Fatalf("counts = %+v", s)
	}
	assertFloat(t, "pass rate", s.PassRate, 0.75)
	// Selection checked on pass, wrong-skill, negative (not on the errored run).
	if s.SelectionChecked != 3 || s.SelectionCorrect != 2 {
		t.Fatalf("selection = %d/%d, want 2/3", s.SelectionCorrect, s.SelectionChecked)
	}
	assertFloat(t, "selection accuracy", s.SelectionAccuracy, 2.0/3)
	assertFloat(t, "mean model calls", s.MeanModelCalls, (2+4+0+3)/4.0)
	assertFloat(t, "mean tool calls", s.MeanToolCalls, (1+2+0+0)/4.0)
	assertFloat(t, "mean input tokens", s.MeanInputTokens, 400/4.0)
	assertFloat(t, "mean output tokens", s.MeanOutputTokens, 40/4.0)

	keys := make([]string, 0, len(rep.PerSkill))
	for k := range rep.PerSkill {
		keys = append(keys, k)
	}
	for _, want := range []string{"payment-analysis", "none", "refund-processing", "unspecified"} {
		if _, ok := rep.PerSkill[want]; !ok {
			t.Errorf("per_skill missing %q (have %v)", want, keys)
		}
	}
	if pa := rep.PerSkill["payment-analysis"]; pa.Runs != 2 || pa.Passed != 1 {
		t.Errorf("per_skill[payment-analysis] = %+v", pa)
	}
	if out := rep.PerSkill["refund-processing"]; out.Errored != 1 || out.PassRate != 0 {
		t.Errorf("per_skill[refund-processing] = %+v, want only an error", out)
	}

	if got := rep.FailingCases(); !reflect.DeepEqual(got, []string{"wrong-skill", "outage"}) {
		t.Errorf("FailingCases = %v", got)
	}
}

func assertFloat(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9 {
		t.Errorf("%s = %v, want %v", name, got, want)
	}
}

func TestRunner_FlakyCaseWithRepetitions(t *testing.T) {
	exec := &fakeExecutor{run: func(_ context.Context, _ agent.Task, n int) (*agent.Result, error) {
		if n%2 == 0 {
			return result("refund-processing", "", 1), nil // every second attempt routes wrongly
		}
		return result("payment-analysis", "", 1), nil
	}}
	runner, _ := NewRunner(exec, WithRepetitions(4), WithConcurrency(1))

	rep, err := runner.Run(context.Background(), singleCaseSuite(Expectation{Skill: "payment-analysis"}))
	if err != nil {
		t.Fatal(err)
	}
	want := CaseSummary{CaseID: "c", Attempts: 4, Passed: 2, PassAny: true, PassAll: false, Flaky: true}
	if !reflect.DeepEqual(rep.Cases, []CaseSummary{want}) {
		t.Fatalf("cases = %+v, want [%+v]", rep.Cases, want)
	}
	assertFloat(t, "pass rate", rep.Summary.PassRate, 0.5)
}

func TestRunner_CaseTimeoutIsAnEnvironmentError(t *testing.T) {
	exec := &fakeExecutor{run: func(ctx context.Context, _ agent.Task, _ int) (*agent.Result, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}
	runner, _ := NewRunner(exec, WithCaseTimeout(10*time.Millisecond))

	rep, err := runner.Run(context.Background(), singleCaseSuite(Expectation{Skill: "payment-analysis"}))
	if err != nil {
		t.Fatalf("Run: %v (a slow case must not fail the whole suite)", err)
	}
	cr := rep.Results[0]
	if cr.Outcome != OutcomeError || !strings.Contains(cr.Error, "deadline exceeded") {
		t.Fatalf("result = %+v", cr)
	}
	if rep.Summary.Errored != 1 || rep.Summary.PassRate != 0 {
		t.Fatalf("summary = %+v", rep.Summary)
	}
}

func TestRunner_CancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	var calls atomic.Int32
	exec := &fakeExecutor{run: func(context.Context, agent.Task, int) (*agent.Result, error) {
		if calls.Add(1) == 1 {
			cancel() // cancel while the suite is running
		}
		return result("payment-analysis", "", 1), nil
	}}
	suite := &Suite{Name: "s"}
	for i := range 20 {
		suite.Cases = append(suite.Cases, Case{ID: fmt.Sprint(i), Input: fmt.Sprint(i), Expect: Expectation{Skill: "payment-analysis"}})
	}
	runner, _ := NewRunner(exec, WithConcurrency(1))

	rep, err := runner.Run(ctx, suite)
	if !errors.Is(err, context.Canceled) || rep != nil {
		t.Fatalf("Run = (%v, %v), want (nil, context.Canceled)", rep, err)
	}
	if n := calls.Load(); n >= 20 {
		t.Fatalf("executor called %d times; cancellation did not stop scheduling", n)
	}
}

func TestRunner_InvalidSuiteIsRejectedBeforeRunning(t *testing.T) {
	exec := &fakeExecutor{run: func(context.Context, agent.Task, int) (*agent.Result, error) {
		t.Error("executor must not be called")
		return nil, nil
	}}
	runner, _ := NewRunner(exec)

	_, err := runner.Run(context.Background(), &Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x"}}})
	if !errors.Is(err, ErrInvalidSuite) {
		t.Fatalf("err = %v, want ErrInvalidSuite", err)
	}
}

func TestNewRunner_NilExecutor(t *testing.T) {
	if r, err := NewRunner(nil); err == nil || r != nil {
		t.Fatalf("NewRunner(nil) = (%v, %v), want error", r, err)
	}
}

func TestReportJSON(t *testing.T) {
	exec := &fakeExecutor{run: func(context.Context, agent.Task, int) (*agent.Result, error) {
		return result("refund-processing", "", 1), nil
	}}
	runner, _ := NewRunner(exec)
	rep, err := runner.Run(context.Background(), singleCaseSuite(Expectation{Skill: "payment-analysis"}))
	if err != nil {
		t.Fatal(err)
	}

	data, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"suite":"s"`, `"pass_rate":0`, `"selection_accuracy":0`, `"outcome":"fail"`,
		`"failures":["expected skill \"payment-analysis\", got \"refund-processing\""]`, `"per_skill":{"payment-analysis"`} {
		if !strings.Contains(string(data), want) {
			t.Errorf("JSON missing %s:\n%s", want, data)
		}
	}
	if strings.Contains(string(data), "selectionChecked") || strings.Contains(string(data), "selection_checked\":true") {
		t.Errorf("internal grading fields leaked into JSON:\n%s", data)
	}
}

// --- end to end: suite -> runner -> orchestrator -> registry ---------------------------

func TestEndToEnd_WithOrchestrator(t *testing.T) {
	root := t.TempDir()
	writeSkill := func(name, desc, tools, body string) {
		dir := filepath.Join(root, name)
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		md := fmt.Sprintf("---\nname: %s\ndescription: %s\nversion: 1.0.0\nrequired_tools: [%s]\n---\n%s\n", name, desc, tools, body)
		if err := os.WriteFile(filepath.Join(dir, skill.SkillFileName), []byte(md), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeSkill("payment-analysis", "Analyze payment failures.", "payment_search", "Search payments and group failures by reason.")
	writeSkill("refund-processing", "Process refunds.", "payment_details, refund_create", "Create the refund.")

	reg, err := skill.NewFileSystemSkillRegistry(root, skill.WithLogger(slog.New(slog.NewTextHandler(io.Discard, nil))))
	if err != nil {
		t.Fatal(err)
	}

	// A deterministic stand-in for an LLM: routes by keyword, calls every
	// offered tool once, then answers with facts that satisfy the suite.
	model := modelFunc(func(_ context.Context, req agent.ModelRequest) (agent.ModelResponse, error) {
		input := strings.ToLower(req.Messages[0].Content)
		if len(req.Tools) == 0 { // selection call
			switch {
			case strings.Contains(input, "refund"):
				return agent.ModelResponse{Content: "refund-processing"}, nil
			case strings.Contains(input, "fail"):
				return agent.ModelResponse{Content: "payment-analysis"}, nil
			default:
				return agent.ModelResponse{Content: "none"}, nil
			}
		}
		if req.Messages[len(req.Messages)-1].Role == agent.RoleUser {
			var calls []agent.ToolCall
			for i, t := range req.Tools {
				calls = append(calls, agent.ToolCall{ID: fmt.Sprint(i), Name: t.Name, Arguments: json.RawMessage(`{}`)})
			}
			return agent.ModelResponse{ToolCalls: calls}, nil
		}
		return agent.ModelResponse{Content: "Failures: card declined (2, EUR 62.49), insufficient funds (1, EUR 89.00). Refund re_9001 is pending."}, nil
	})
	tool := func(name string) agent.Tool {
		return agent.FuncTool{
			ToolSpec: agent.ToolSpec{Name: name},
			Fn:       func(context.Context, json.RawMessage) (string, error) { return name + " result", nil },
		}
	}
	box, err := agent.NewToolbox(tool("payment_search"), tool("payment_details"), tool("refund_create"))
	if err != nil {
		t.Fatal(err)
	}
	orch, err := agent.New(reg, model, box)
	if err != nil {
		t.Fatal(err)
	}

	suite, err := LoadSuite(filepath.Join("..", "..", "evals", "payments.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	runner, err := NewRunner(orch, WithRepetitions(2))
	if err != nil {
		t.Fatal(err)
	}

	rep, err := runner.Run(context.Background(), suite)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if rep.Summary.Runs != 8 || rep.Summary.PassRate != 1 || rep.Summary.SelectionAccuracy != 1 || rep.Summary.Errored != 0 {
		for _, cr := range rep.Results {
			t.Logf("%s#%d %s %q %s", cr.CaseID, cr.Attempt, cr.Outcome, cr.Failures, cr.Error)
		}
		t.Fatalf("summary = %+v", rep.Summary)
	}
}

type modelFunc func(context.Context, agent.ModelRequest) (agent.ModelResponse, error)

func (f modelFunc) Generate(ctx context.Context, req agent.ModelRequest) (agent.ModelResponse, error) {
	return f(ctx, req)
}

func TestRunner_Progress(t *testing.T) {
	exec := &fakeExecutor{run: func(context.Context, agent.Task, int) (*agent.Result, error) {
		return result("payment-analysis", "", 1), nil
	}}
	suite := &Suite{Name: "s"}
	for i := range 5 {
		suite.Cases = append(suite.Cases, Case{ID: fmt.Sprint(i), Input: fmt.Sprint(i), Expect: Expectation{Skill: "payment-analysis"}})
	}

	var calls []int
	seen := map[string]int{}
	runner, _ := NewRunner(exec, WithConcurrency(4), WithRepetitions(2),
		WithProgress(func(done, total int, cr CaseResult) {
			// No locking here on purpose: the runner must serialize calls,
			// which go test -race verifies.
			if total != 10 {
				t.Errorf("total = %d, want 10", total)
			}
			calls = append(calls, done)
			seen[cr.CaseID]++
		}))

	if _, err := runner.Run(context.Background(), suite); err != nil {
		t.Fatal(err)
	}
	if want := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; !reflect.DeepEqual(calls, want) {
		t.Fatalf("done counts = %v, want %v", calls, want)
	}
	for id, n := range seen {
		if n != 2 {
			t.Errorf("case %s reported %d times, want 2", id, n)
		}
	}
}

func TestRunner_RecordsOutput(t *testing.T) {
	exec := &fakeExecutor{run: func(context.Context, agent.Task, int) (*agent.Result, error) {
		return result("payment-analysis", "Card declined: 2", 2), nil
	}}
	runner, _ := NewRunner(exec)
	rep, err := runner.Run(context.Background(), singleCaseSuite(Expectation{OutputContains: []string{"reason"}}))
	if err != nil {
		t.Fatal(err)
	}
	cr := rep.Results[0]
	if cr.Outcome != OutcomeFail || cr.Output != "Card declined: 2" {
		t.Fatalf("result = %+v, want a failure that keeps the output", cr)
	}
	data, _ := json.Marshal(cr)
	if !strings.Contains(string(data), `"output":"Card declined: 2"`) {
		t.Fatalf("JSON missing output: %s", data)
	}
}
