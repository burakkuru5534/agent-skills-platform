package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"agent-skills-platform/internal/eval"
)

// fakeAnthropic emulates the Messages API with a deterministic "model":
// selection requests (no tools) are routed by keyword; execution requests
// call the skill's last tool once, then answer based on the skill.
func fakeAnthropic(t *testing.T, route func(userText string) string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-api-key") != "sk-fake" || r.Header.Get("anthropic-version") == "" {
			http.Error(w, `{"type":"error","error":{"type":"authentication_error","message":"bad key"}}`, 401)
			return
		}
		var req struct {
			System   string `json:"system"`
			Messages []struct {
				Role    string `json:"role"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"messages"`
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
		}
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("bad request JSON: %v", err)
		}
		userText := req.Messages[0].Content[0].Text
		last := req.Messages[len(req.Messages)-1]
		if len(req.Tools) > 0 && !strings.Contains(req.System, "Today's date is 2026-11-26 (Thursday).") {
			t.Errorf("execution prompt does not carry the suite's pinned date:\n%s", req.System)
		}

		var reply string
		switch {
		case len(req.Tools) == 0:
			reply = textReply(route(userText))
		case last.Content[0].Type == "text":
			// Call every offered tool in parallel, as Claude may do.
			var blocks []string
			for i, tool := range req.Tools {
				blocks = append(blocks, fmt.Sprintf(`{"type":"tool_use","id":"toolu_%d","name":%q,"input":{}}`, i, tool.Name))
			}
			reply = `{"content":[` + strings.Join(blocks, ",") + `],
				"stop_reason":"tool_use","usage":{"input_tokens":300,"output_tokens":20}}`
		case strings.Contains(req.System, `"refund-processing"`):
			reply = textReply("Refund re_9001 created for order 4711.")
		default:
			reply = textReply("Failures grouped by reason: card_declined (2), insufficient_funds (1).")
		}
		w.Header().Set("content-type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func textReply(text string) string {
	return `{"content":[{"type":"text","text":"` + text + `"}],"stop_reason":"end_turn","usage":{"input_tokens":100,"output_tokens":10}}`
}

func keywordRouter(text string) string {
	lower := strings.ToLower(text)
	switch {
	case strings.Contains(lower, "refund"):
		return "refund-processing"
	case strings.Contains(lower, "fail"):
		return "payment-analysis"
	default:
		return "none"
	}
}

func repoPath(parts ...string) string {
	return filepath.Join(append([]string{"..", ".."}, parts...)...)
}

func baseArgs(srvURL string) []string {
	return []string{
		"-suite", repoPath("evals", "payments.yaml"),
		"-tools", repoPath("evals", "tools.yaml"),
		"-skills-dir", repoPath("skills"),
		"-base-url", srvURL,
	}
}

func fakeEnv(key string) string {
	if key == "ANTHROPIC_API_KEY" {
		return "sk-fake"
	}
	return ""
}

func TestRun_EndToEndPasses(t *testing.T) {
	srv := fakeAnthropic(t, keywordRouter)
	out := filepath.Join(t.TempDir(), "report.json")
	var stdout, stderr bytes.Buffer

	code := run(context.Background(), append(baseArgs(srv.URL), "-repetitions", "2", "-out", out), fakeEnv, &stdout, &stderr)
	if code != exitPass {
		t.Fatalf("exit = %d\nstdout:\n%s\nstderr:\n%s", code, &stdout, &stderr)
	}
	for _, want := range []string{"route-failed-payments", "PASS", "8 runs: 8 passed, 0 failed, 0 errored", "selection accuracy 100.0% (6/6)"} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout missing %q:\n%s", want, &stdout)
		}
	}

	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var report struct {
		Summary struct {
			PassRate        float64 `json:"pass_rate"`
			MeanInputTokens float64 `json:"mean_input_tokens"`
		} `json:"summary"`
	}
	if err := json.Unmarshal(data, &report); err != nil {
		t.Fatal(err)
	}
	if report.Summary.PassRate != 1 || report.Summary.MeanInputTokens == 0 {
		t.Fatalf("report summary = %+v", report.Summary)
	}
}

func TestRun_FailingSuiteExitsOne(t *testing.T) {
	srv := fakeAnthropic(t, func(string) string { return "none" }) // routes nothing
	var stdout, stderr bytes.Buffer

	code := run(context.Background(), baseArgs(srv.URL), fakeEnv, &stdout, &stderr)
	if code != exitFail {
		t.Fatalf("exit = %d, want %d\n%s%s", code, exitFail, &stdout, &stderr)
	}
	for _, want := range []string{"FAIL", `expected skill "payment-analysis", got ""`, "not passing every attempt: route-failed-payments, route-refund-request"} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout missing %q:\n%s", want, &stdout)
		}
	}
}

func TestRun_ProviderErrorsAreReportedAsErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("x-should-retry", "false")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"type":"error","error":{"type":"api_error","message":"boom"},"request_id":"req_1"}`)
	}))
	defer srv.Close()
	var stdout, stderr bytes.Buffer

	code := run(context.Background(), baseArgs(srv.URL), fakeEnv, &stdout, &stderr)
	if code != exitFail {
		t.Fatalf("exit = %d, want %d", code, exitFail)
	}
	for _, want := range []string{"ERROR", "HTTP 500 api_error: boom (request_id req_1)", "4 errored", "warning: errored runs are excluded"} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout missing %q:\n%s", want, &stdout)
		}
	}
}

func TestRun_MockProviderNeedsNoKeyOrNetwork(t *testing.T) {
	noEnv := func(string) string { return "" }
	args := []string{
		"-provider", "mock",
		"-suite", repoPath("evals", "smoke.yaml"),
		"-tools", repoPath("evals", "tools.yaml"),
		"-skills-dir", repoPath("skills"),
		"-base-url", "http://127.0.0.1:1", // must never be contacted
		"-repetitions", "2",
	}
	var stdout, stderr bytes.Buffer

	code := run(context.Background(), args, noEnv, &stdout, &stderr)
	if code != exitPass {
		t.Fatalf("exit = %d\nstdout:\n%s\nstderr:\n%s", code, &stdout, &stderr)
	}
	for _, want := range []string{"8 runs: 8 passed, 0 failed, 0 errored", "selection accuracy 100.0% (6/6)"} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("stdout missing %q:\n%s", want, &stdout)
		}
	}
	for _, want := range []string{"offline mock model", "[1/8] ", "[8/8] "} {
		if !strings.Contains(stderr.String(), want) {
			t.Errorf("stderr missing %q:\n%s", want, &stderr)
		}
	}
	// The negative routing case still made one (selection) model call.
	if f := rowFields(stdout.String(), "route-out-of-scope"); len(f) < 5 || f[2] != "PASS" || f[4] != "1" {
		t.Errorf("negative case should pass with its selection call recorded, row = %q:\n%s", f, &stdout)
	}
}

func TestRun_SetupErrors(t *testing.T) {
	srv := fakeAnthropic(t, keywordRouter)
	noEnv := func(string) string { return "" }

	tests := []struct {
		name    string
		args    []string
		env     func(string) string
		wantErr string
	}{
		{"missing suite flag", []string{"-tools", repoPath("evals", "tools.yaml")}, fakeEnv, "-suite is required"},
		{"missing API key", baseArgs(srv.URL), noEnv, "ANTHROPIC_API_KEY is not set"},
		{"suite file not found", append(baseArgs(srv.URL), "-suite", "nope.yaml"), fakeEnv, "load eval suite"},
		{"skills dir not found", append(baseArgs(srv.URL), "-skills-dir", "nope"), fakeEnv, "invalid registry root"},
		{"unknown flag", []string{"-bogus"}, fakeEnv, "flag provided but not defined"},
		{"unknown provider", append(baseArgs(srv.URL), "-provider", "openai"), fakeEnv, `-provider must be "anthropic" or "mock"`},
		{"stray argument", append(baseArgs(srv.URL), "extra"), fakeEnv, "unexpected arguments"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			if code := run(context.Background(), tt.args, tt.env, &stdout, &stderr); code != exitSetup {
				t.Fatalf("exit = %d, want %d", code, exitSetup)
			}
			if !strings.Contains(stderr.String(), tt.wantErr) {
				t.Fatalf("stderr = %q, want %q", stderr.String(), tt.wantErr)
			}
		})
	}
}

func TestPrintReport_ShowsOutputOfFailedRuns(t *testing.T) {
	long := "## Summary\n\n" + strings.Repeat("ö", 400)
	r := &eval.Report{Results: []eval.CaseResult{
		{CaseID: "fails", Attempt: 1, Outcome: eval.OutcomeFail, Failures: []string{`output does not contain "reason"`},
			Output: "Card declined:\n  2 payments"},
		{CaseID: "long", Attempt: 1, Outcome: eval.OutcomeFail, Failures: []string{"x"}, Output: long},
		{CaseID: "passes", Attempt: 1, Outcome: eval.OutcomePass, Output: "SECRET-PASSING-OUTPUT"},
	}}
	var buf bytes.Buffer
	printReport(&buf, r)
	out := buf.String()

	if !strings.Contains(out, "> output: Card declined: 2 payments") {
		t.Errorf("failed run output not shown on one line:\n%s", out)
	}
	if !strings.Contains(out, "… (full text in -out report)") || strings.Count(out, "ö") != maxSnippetLen-len([]rune("## Summary ")) {
		t.Errorf("long output not truncated to %d runes:\n%s", maxSnippetLen, out)
	}
	if strings.Contains(out, "SECRET-PASSING-OUTPUT") {
		t.Errorf("output of passing runs should not clutter the table:\n%s", out)
	}
}

// rowFields returns the whitespace-separated fields of the first report row
// for caseID, independent of tabwriter column widths.
func rowFields(report, caseID string) []string {
	for _, line := range strings.Split(report, "\n") {
		if f := strings.Fields(line); len(f) > 0 && f[0] == caseID {
			return f
		}
	}
	return nil
}

// The mock copies raw tool JSON into its answers, i.e. it behaves like an
// agent that never converts minor units. The quality suite must catch that.
func TestRun_QualitySuiteCatchesUnconvertedAmounts(t *testing.T) {
	args := []string{
		"-provider", "mock",
		"-suite", repoPath("evals", "payments.yaml"),
		"-tools", repoPath("evals", "tools.yaml"),
		"-skills-dir", repoPath("skills"),
	}
	var stdout, stderr bytes.Buffer

	if code := run(context.Background(), args, func(string) string { return "" }, &stdout, &stderr); code != exitFail {
		t.Fatalf("exit = %d, want %d\n%s", code, exitFail, &stdout)
	}
	out := stdout.String()
	for _, id := range []string{"route-failed-payments", "analysis-groups-by-reason", "route-refund-request"} {
		if f := rowFields(out, id); len(f) < 3 || f[2] != "FAIL" {
			t.Errorf("%s should fail on raw amounts, row = %q", id, f)
		}
	}
	for _, want := range []string{`output contains forbidden text "4999"`, `output contains forbidden text "3200"`, "> output: Mock summary"} {
		if !strings.Contains(out, want) {
			t.Errorf("stdout missing %q:\n%s", want, out)
		}
	}
	if f := rowFields(out, "route-out-of-scope"); len(f) < 3 || f[2] != "PASS" {
		t.Errorf("routing-only case should still pass, row = %q", f)
	}
}

func TestPrintReport_TableStaysNarrow(t *testing.T) {
	r := &eval.Report{Results: []eval.CaseResult{
		{CaseID: "a", Attempt: 1, Outcome: eval.OutcomeFail, Failures: []string{strings.Repeat("x", 200)}, Output: strings.Repeat("y", 200)},
		{CaseID: "b", Attempt: 1, Outcome: eval.OutcomeError, Error: "boom"},
		{CaseID: "c", Attempt: 1, Outcome: eval.OutcomePass},
	}}
	var buf bytes.Buffer
	printReport(&buf, r)
	lines := strings.Split(buf.String(), "\n")

	// Header and the three rows are aligned and short.
	for _, line := range lines[:4] {
		if len(line) > 120 {
			t.Fatalf("table row too wide (%d chars): %q", len(line), line)
		}
	}
	details := buf.String()[strings.Index(buf.String(), "Details:"):]
	for _, want := range []string{"a #1 FAIL", "- " + strings.Repeat("x", 200), "b #1 ERROR", "! boom"} {
		if !strings.Contains(details, want) {
			t.Errorf("details missing %q:\n%s", want, details)
		}
	}
	if strings.Contains(details, "c #1") {
		t.Errorf("passing run listed in details:\n%s", details)
	}
}
