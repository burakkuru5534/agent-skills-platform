// Command eval runs an evaluation suite against the skills in a registry,
// using canned tool fixtures and either a real Anthropic-compatible model or
// an offline mock.
//
//	go run ./cmd/eval -provider mock -suite evals/payments.yaml
//	ANTHROPIC_API_KEY=... go run ./cmd/eval -suite evals/payments.yaml
//
// The anthropic provider works with any server that speaks the Anthropic
// Messages API (set -base-url), e.g. a local Ollama.
//
// Exit codes: 0 every run passed, 1 at least one run failed or errored,
// 2 invalid usage or setup. This makes it usable as a CI gate.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"agent-skills-platform/internal/agent"
	"agent-skills-platform/internal/anthropic"
	"agent-skills-platform/internal/eval"
	"agent-skills-platform/internal/mockmodel"
	"agent-skills-platform/internal/skill"
)

const (
	providerAnthropic = "anthropic"
	providerMock      = "mock"
)

const (
	exitPass  = 0
	exitFail  = 1
	exitSetup = 2
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Getenv, os.Stdout, os.Stderr))
}

type config struct {
	suite       string
	provider    string
	tools       string
	skillsDir   string
	model       string
	baseURL     string
	maxTokens   int
	maxSteps    int
	repetitions int
	concurrency int
	caseTimeout time.Duration
	out         string
}

func parseFlags(args []string, stderr io.Writer) (config, error) {
	var c config
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&c.suite, "suite", "", "path to the eval suite YAML (required)")
	fs.StringVar(&c.provider, "provider", providerAnthropic, "model provider: anthropic or mock (offline, deterministic, free)")
	fs.StringVar(&c.tools, "tools", "evals/tools.yaml", "path to the tool fixtures YAML")
	fs.StringVar(&c.skillsDir, "skills-dir", "skills", "root directory of the skill registry")
	fs.StringVar(&c.model, "model", "claude-sonnet-5-5", "Anthropic model ID")
	fs.StringVar(&c.baseURL, "base-url", anthropic.DefaultBaseURL, "Anthropic API base URL")
	fs.IntVar(&c.maxTokens, "max-tokens", 4096, "max_tokens per model call")
	fs.IntVar(&c.maxSteps, "max-steps", 10, "maximum model calls per run")
	fs.IntVar(&c.repetitions, "repetitions", 1, "runs per case (use >1 to detect flaky cases)")
	fs.IntVar(&c.concurrency, "concurrency", 2, "parallel runs (bounded to respect rate limits)")
	fs.DurationVar(&c.caseTimeout, "case-timeout", 2*time.Minute, "timeout per run")
	fs.StringVar(&c.out, "out", "", "write the JSON report to this file")
	if err := fs.Parse(args); err != nil {
		return config{}, err
	}
	if c.suite == "" {
		return config{}, errors.New("-suite is required")
	}
	if c.provider != providerAnthropic && c.provider != providerMock {
		return config{}, fmt.Errorf("-provider must be %q or %q, got %q", providerAnthropic, providerMock, c.provider)
	}
	if fs.NArg() > 0 {
		return config{}, fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	return c, nil
}

// run is main without process globals (args, environment, stdio), so the
// whole command can be tested in-process.
func run(ctx context.Context, args []string, getenv func(string) string, stdout, stderr io.Writer) int {
	cfg, err := parseFlags(args, stderr)
	if err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stderr, "eval:", err)
		}
		return exitSetup
	}

	runner, suite, err := setup(cfg, getenv, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "eval:", err)
		return exitSetup
	}

	fmt.Fprintf(stderr, "running suite %q: %d cases x %d repetitions with %s (%d parallel)\n",
		suite.Name, len(suite.Cases), cfg.repetitions, modelLabel(cfg), cfg.concurrency)
	report, err := runner.Run(ctx, suite)
	if err != nil {
		fmt.Fprintln(stderr, "eval:", err)
		return exitSetup
	}

	printReport(stdout, report)
	if cfg.out != "" {
		if err := writeJSON(cfg.out, report); err != nil {
			fmt.Fprintln(stderr, "eval:", err)
			return exitSetup
		}
		fmt.Fprintf(stderr, "report written to %s\n", cfg.out)
	}

	if s := report.Summary; s.Failed > 0 || s.Errored > 0 {
		return exitFail
	}
	return exitPass
}

func modelLabel(cfg config) string {
	if cfg.provider == providerMock {
		return "the offline mock model"
	}
	return cfg.model
}

// newModel builds the configured provider. Validating the API key here,
// before any file is loaded, gives the fastest feedback on the most common
// setup mistake.
func newModel(cfg config, getenv func(string) string) (agent.Model, error) {
	if cfg.provider == providerMock {
		return mockmodel.Model{}, nil
	}
	apiKey := getenv("ANTHROPIC_API_KEY")
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("ANTHROPIC_API_KEY is not set (use -provider mock to run offline)")
	}
	return anthropic.New(apiKey, cfg.model,
		anthropic.WithBaseURL(cfg.baseURL), anthropic.WithMaxTokens(cfg.maxTokens))
}

func setup(cfg config, getenv func(string) string, stderr io.Writer) (*eval.Runner, *eval.Suite, error) {
	model, err := newModel(cfg, getenv)
	if err != nil {
		return nil, nil, err
	}

	suite, err := eval.LoadSuite(cfg.suite)
	if err != nil {
		return nil, nil, err
	}
	tools, err := eval.LoadToolFixtures(cfg.tools)
	if err != nil {
		return nil, nil, err
	}
	toolbox, err := agent.NewToolbox(tools...)
	if err != nil {
		return nil, nil, fmt.Errorf("tool fixtures: %w", err)
	}

	logger := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: slog.LevelWarn}))
	registry, err := skill.NewFileSystemSkillRegistry(cfg.skillsDir, skill.WithLogger(logger))
	if err != nil {
		return nil, nil, err
	}

	agentOpts := []agent.Option{agent.WithMaxSteps(cfg.maxSteps)}
	if clock, ok := suite.Clock(); ok {
		agentOpts = append(agentOpts, agent.WithClock(clock))
	}
	orch, err := agent.New(registry, model, toolbox, agentOpts...)
	if err != nil {
		return nil, nil, err
	}
	runner, err := eval.NewRunner(orch,
		eval.WithRepetitions(cfg.repetitions),
		eval.WithConcurrency(cfg.concurrency),
		eval.WithCaseTimeout(cfg.caseTimeout),
		eval.WithProgress(progressPrinter(stderr)))
	if err != nil {
		return nil, nil, err
	}
	return runner, suite, nil
}

// progressPrinter writes one line per finished run to w (stderr), keeping
// stdout clean for the final report.
func progressPrinter(w io.Writer) eval.ProgressFunc {
	return func(done, total int, cr eval.CaseResult) {
		fmt.Fprintf(w, "[%d/%d] %s #%d %s (%s)\n", done, total, cr.CaseID, cr.Attempt,
			strings.ToUpper(string(cr.Outcome)), cr.Duration.Round(time.Millisecond))
	}
}

func printReport(w io.Writer, r *eval.Report) {
	// One line per run in an aligned table. Failure details go into their
	// own section below: putting long text into a table cell would stretch
	// that column for every row.
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "CASE\tATTEMPT\tOUTCOME\tSKILL\tMODEL CALLS\tTOOLS\tTOKENS IN/OUT\tDURATION")
	for _, cr := range r.Results {
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%d\t%d\t%d/%d\t%s\n",
			cr.CaseID, cr.Attempt, strings.ToUpper(string(cr.Outcome)), orDash(cr.Skill),
			cr.ModelCalls, len(cr.Tools), cr.InputTokens, cr.OutputTokens, cr.Duration.Round(time.Millisecond))
	}
	_ = tw.Flush()

	printDetails(w, r.Results)

	s := r.Summary
	fmt.Fprintf(w, "\n%d runs: %d passed, %d failed, %d errored | pass rate %.1f%% | selection accuracy %.1f%% (%d/%d)\n",
		s.Runs, s.Passed, s.Failed, s.Errored, 100*s.PassRate, 100*s.SelectionAccuracy, s.SelectionCorrect, s.SelectionChecked)
	fmt.Fprintf(w, "mean per run: %.1f model calls, %.1f tool calls, %.0f/%.0f tokens in/out, %s\n",
		s.MeanModelCalls, s.MeanToolCalls, s.MeanInputTokens, s.MeanOutputTokens, s.MeanDuration.Round(time.Millisecond))

	var flaky []string
	for _, c := range r.Cases {
		if c.Flaky {
			flaky = append(flaky, c.CaseID)
		}
	}
	if len(flaky) > 0 {
		fmt.Fprintf(w, "flaky: %s\n", strings.Join(flaky, ", "))
	}
	if failing := r.FailingCases(); len(failing) > 0 {
		fmt.Fprintf(w, "not passing every attempt: %s\n", strings.Join(failing, ", "))
	}
	if s.Errored > 0 {
		fmt.Fprintln(w, "warning: errored runs are excluded from the rates above; fix them before trusting this report")
	}
}

// maxSnippetLen bounds the output shown per failed run; the JSON report
// (-out) keeps the full text.
const maxSnippetLen = 300

// snippet collapses whitespace (model output is multi-line Markdown) and
// truncates to at most maxLen runes.
func snippet(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > maxLen {
		return string(r[:maxLen]) + "… (full text in -out report)"
	}
	return s
}

// printDetails lists why each non-passing run did not pass.
func printDetails(w io.Writer, results []eval.CaseResult) {
	header := false
	for _, cr := range results {
		if cr.Outcome == eval.OutcomePass {
			continue
		}
		if !header {
			fmt.Fprintln(w, "\nDetails:")
			header = true
		}
		fmt.Fprintf(w, "  %s #%d %s\n", cr.CaseID, cr.Attempt, strings.ToUpper(string(cr.Outcome)))
		for _, f := range cr.Failures {
			fmt.Fprintf(w, "    - %s\n", f)
		}
		if cr.Error != "" {
			fmt.Fprintf(w, "    ! %s\n", cr.Error)
		}
		if cr.Outcome == eval.OutcomeFail && cr.Output != "" {
			fmt.Fprintf(w, "    > output: %s\n", snippet(cr.Output, maxSnippetLen))
		}
	}
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("encode report: %w", err)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	return nil
}
