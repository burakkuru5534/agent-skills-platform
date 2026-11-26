package eval

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"agent-skills-platform/internal/agent"
)

const (
	defaultConcurrency = 4
	defaultCaseTimeout = 2 * time.Minute
)

// Executor runs a task. *agent.Orchestrator satisfies it; tests use fakes.
type Executor interface {
	Run(ctx context.Context, task agent.Task) (*agent.Result, error)
}

// Outcome classifies a single run.
type Outcome string

const (
	// OutcomePass: every check passed.
	OutcomePass Outcome = "pass"
	// OutcomeFail: the skill or model behaved incorrectly. This is a
	// signal about skill quality.
	OutcomeFail Outcome = "fail"
	// OutcomeError: the run could not be evaluated (provider error,
	// timeout, missing tools, broken skill file). This is a signal about
	// the environment, and is excluded from quality metrics so that an
	// outage does not look like a regression in a skill.
	OutcomeError Outcome = "error"
)

// CaseResult is the graded outcome of one attempt of one case.
type CaseResult struct {
	CaseID        string        `json:"case_id"`
	Attempt       int           `json:"attempt"`
	Outcome       Outcome       `json:"outcome"`
	Failures      []string      `json:"failures,omitempty"`
	Error         string        `json:"error,omitempty"`
	ExpectedSkill string        `json:"expected_skill,omitempty"`
	Skill         string        `json:"skill,omitempty"`
	ModelCalls    int           `json:"model_calls"`
	InputTokens   int           `json:"input_tokens"`
	OutputTokens  int           `json:"output_tokens"`
	Tools         []string      `json:"tools,omitempty"` // every requested tool, in order
	Duration      time.Duration `json:"duration_ns"`
	// Output is the agent's final answer. Without it a failed output check
	// cannot be diagnosed: was the skill wrong, or the check too strict?
	Output string `json:"output,omitempty"`

	// selectionChecked/selectionCorrect feed the routing accuracy metric.
	selectionChecked bool
	selectionCorrect bool
}

// Runner executes suites. It is immutable after construction and safe for
// concurrent use.
type Runner struct {
	exec        Executor
	concurrency int
	repetitions int
	caseTimeout time.Duration
	progress    ProgressFunc
}

// ProgressFunc is called after every finished run with the number of runs
// done so far and the total. Calls are serialized by the runner, so the
// function needs no locking of its own, but it should return quickly:
// workers wait for it.
type ProgressFunc func(done, total int, result CaseResult)

// Option configures a Runner.
type Option func(*Runner)

// WithConcurrency sets how many runs execute in parallel (default 4).
// It bounds load on the model provider; values < 1 are ignored.
func WithConcurrency(n int) Option {
	return func(r *Runner) {
		if n >= 1 {
			r.concurrency = n
		}
	}
}

// WithRepetitions runs every case n times (default 1). Model output is
// non-deterministic, so a single run says little about reliability.
// Values < 1 are ignored.
func WithRepetitions(n int) Option {
	return func(r *Runner) {
		if n >= 1 {
			r.repetitions = n
		}
	}
}

// WithCaseTimeout bounds each run (default 2m). A value <= 0 disables it.
func WithCaseTimeout(d time.Duration) Option {
	return func(r *Runner) { r.caseTimeout = d }
}

// WithProgress registers a callback for finished runs. Long suites against
// slow models (e.g. a local model on CPU) otherwise look stuck.
func WithProgress(fn ProgressFunc) Option {
	return func(r *Runner) { r.progress = fn }
}

// NewRunner returns a Runner that executes tasks with exec.
func NewRunner(exec Executor, opts ...Option) (*Runner, error) {
	if exec == nil {
		return nil, errors.New("eval: nil Executor")
	}
	r := &Runner{
		exec:        exec,
		concurrency: defaultConcurrency,
		repetitions: 1,
		caseTimeout: defaultCaseTimeout,
	}
	for _, opt := range opts {
		opt(r)
	}
	return r, nil
}

// Run executes every case of suite the configured number of times and
// returns the graded report. Results are ordered by case, then attempt,
// regardless of completion order.
//
// If ctx is cancelled, Run stops starting new runs, waits for those in
// flight, and returns the context error without a report: a partial suite
// would produce misleading metrics.
func (r *Runner) Run(ctx context.Context, suite *Suite) (*Report, error) {
	if err := suite.Validate(); err != nil {
		return nil, err
	}

	started := time.Now()
	results := make([]CaseResult, len(suite.Cases)*r.repetitions)
	sem := make(chan struct{}, r.concurrency)
	var wg sync.WaitGroup

	var progressMu sync.Mutex
	done := 0
	report := func(cr CaseResult) {
		if r.progress == nil {
			return
		}
		progressMu.Lock()
		defer progressMu.Unlock()
		done++
		r.progress(done, len(results), cr)
	}

schedule:
	for ci, c := range suite.Cases {
		for attempt := 1; attempt <= r.repetitions; attempt++ {
			select {
			case <-ctx.Done():
				break schedule
			case sem <- struct{}{}:
			}
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				defer func() { <-sem }()
				// Each goroutine writes only its own index: no lock needed.
				results[idx] = r.runCase(ctx, c, attempt)
				report(results[idx])
			}(ci*r.repetitions + attempt - 1)
		}
	}
	wg.Wait()

	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("run eval suite %q: %w", suite.Name, err)
	}
	return newReport(suite, r.repetitions, started, time.Since(started), results), nil
}

func (r *Runner) runCase(ctx context.Context, c Case, attempt int) CaseResult {
	if r.caseTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, r.caseTimeout)
		defer cancel()
	}

	start := time.Now()
	res, err := r.exec.Run(ctx, agent.Task{Input: c.Input, Skill: c.Skill})

	cr := CaseResult{
		CaseID:        c.ID,
		Attempt:       attempt,
		ExpectedSkill: c.Expect.Skill,
		Duration:      time.Since(start),
	}
	if res != nil {
		cr.Skill = res.Skill.Name
		cr.Output = res.Output
		cr.ModelCalls = res.ModelCalls
		cr.InputTokens = res.Usage.InputTokens
		cr.OutputTokens = res.Usage.OutputTokens
		for _, inv := range res.ToolCalls {
			cr.Tools = append(cr.Tools, inv.Name)
		}
	}
	grade(&cr, c.Expect, res, err)
	return cr
}

// qualityErrors are run errors caused by the model's or skill's behaviour:
// they count as failed checks. Any other error is an environment problem.
var qualityErrors = []error{agent.ErrNoSuitableSkill, agent.ErrInvalidSelection, agent.ErrMaxStepsExceeded}

func isQualityError(err error) bool {
	for _, target := range qualityErrors {
		if errors.Is(err, target) {
			return true
		}
	}
	return false
}

// grade sets cr.Outcome and cr.Failures.
func grade(cr *CaseResult, e Expectation, res *agent.Result, runErr error) {
	if runErr != nil && !isQualityError(runErr) {
		cr.Outcome = OutcomeError
		cr.Error = runErr.Error()
		return
	}

	var failures []string
	failf := func(format string, args ...any) { failures = append(failures, fmt.Sprintf(format, args...)) }

	// Routing.
	switch {
	case e.Skill == NoSkill:
		cr.selectionChecked = true
		cr.selectionCorrect = errors.Is(runErr, agent.ErrNoSuitableSkill)
		if !cr.selectionCorrect {
			failf("expected no skill to be selected, got %q", cr.Skill)
		}
	case e.Skill != "":
		cr.selectionChecked = true
		cr.selectionCorrect = cr.Skill == e.Skill
		if !cr.selectionCorrect {
			failf("expected skill %q, got %q", e.Skill, cr.Skill)
		}
	}

	if runErr != nil {
		// The run did not finish, so its output and tool trace are
		// incomplete; checking them would only add noise.
		if e.Skill != NoSkill || !errors.Is(runErr, agent.ErrNoSuitableSkill) {
			failf("run failed: %v", runErr)
		}
		finish(cr, failures)
		return
	}

	checkTools(e, res, failf)
	checkOutput(e, res.Output, failf)
	if e.MaxModelCalls > 0 && res.ModelCalls > e.MaxModelCalls {
		failf("used %d model calls, budget is %d", res.ModelCalls, e.MaxModelCalls)
	}
	if e.MaxToolCalls > 0 && len(res.ToolCalls) > e.MaxToolCalls {
		failf("used %d tool calls, budget is %d", len(res.ToolCalls), e.MaxToolCalls)
	}
	finish(cr, failures)
}

func finish(cr *CaseResult, failures []string) {
	cr.Failures = failures
	cr.Outcome = OutcomePass
	if len(failures) > 0 {
		cr.Outcome = OutcomeFail
	}
}

// checkTools: tools_called requires a successful execution (a rejected or
// failed attempt does not count); tools_not_called forbids even an attempt,
// since trying to use a forbidden tool is already the wrong behaviour.
func checkTools(e Expectation, res *agent.Result, failf func(string, ...any)) {
	succeeded := make(map[string]bool)
	requested := make(map[string]bool)
	for _, inv := range res.ToolCalls {
		requested[inv.Name] = true
		if inv.Error == "" {
			succeeded[inv.Name] = true
		}
	}
	for _, name := range e.ToolsCalled {
		if !succeeded[name] {
			failf("expected tool %q to be called successfully", name)
		}
	}
	for _, name := range e.ToolsNotCalled {
		if requested[name] {
			failf("tool %q must not be called", name)
		}
	}
}

func checkOutput(e Expectation, output string, failf func(string, ...any)) {
	lower := strings.ToLower(output)
	for _, want := range e.OutputContains {
		if !strings.Contains(lower, strings.ToLower(want)) {
			failf("output does not contain %q", want)
		}
	}
	for _, unwanted := range e.OutputNotContains {
		if strings.Contains(lower, strings.ToLower(unwanted)) {
			failf("output contains forbidden text %q", unwanted)
		}
	}
}
