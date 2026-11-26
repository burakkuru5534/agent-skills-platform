// Command eval runs an evaluation suite against the skills in a registry,
// using a real Anthropic model and canned tool fixtures.
//
//	ANTHROPIC_API_KEY=... go run ./cmd/eval -suite evals/payments.yaml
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
	"agent-skills-platform/internal/skill"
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

	fmt.Fprintf(stderr, "running suite %q: %d cases x %d repetitions with %s\n",
		suite.Name, len(suite.Cases), cfg.repetitions, cfg.model)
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

func setup(cfg config, getenv func(string) string, stderr io.Writer) (*eval.Runner, *eval.Suite, error) {
	apiKey := getenv("ANTHROPIC_API_KEY")
	if strings.TrimSpace(apiKey) == "" {
		return nil, nil, errors.New("ANTHROPIC_API_KEY is not set")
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

	model, err := anthropic.New(apiKey, cfg.model,
		anthropic.WithBaseURL(cfg.baseURL), anthropic.WithMaxTokens(cfg.maxTokens))
	if err != nil {
		return nil, nil, err
	}
	orch, err := agent.New(registry, model, toolbox, agent.WithMaxSteps(cfg.maxSteps))
	if err != nil {
		return nil, nil, err
	}
	runner, err := eval.NewRunner(orch,
		eval.WithRepetitions(cfg.repetitions),
		eval.WithConcurrency(cfg.concurrency),
		eval.WithCaseTimeout(cfg.caseTimeout))
	if err != nil {
		return nil, nil, err
	}
	return runner, suite, nil
}

func printReport(w io.Writer, r *eval.Report) {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "CASE\tATTEMPT\tOUTCOME\tSKILL\tMODEL CALLS\tTOOLS\tTOKENS IN/OUT\tDURATION")
	for _, cr := range r.Results {
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%d\t%d\t%d/%d\t%s\n",
			cr.CaseID, cr.Attempt, strings.ToUpper(string(cr.Outcome)), orDash(cr.Skill),
			cr.ModelCalls, len(cr.Tools), cr.InputTokens, cr.OutputTokens, cr.Duration.Round(time.Millisecond))
		for _, f := range cr.Failures {
			fmt.Fprintf(tw, "  - %s\t\t\t\t\t\t\t\n", f)
		}
		if cr.Error != "" {
			fmt.Fprintf(tw, "  ! %s\t\t\t\t\t\t\t\n", cr.Error)
		}
	}
	_ = tw.Flush()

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
