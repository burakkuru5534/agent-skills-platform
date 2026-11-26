// Package mockmodel provides a deterministic, offline agent.Model for local
// runs and CI: no API key, no network, no cost.
//
// It imitates an agent just well enough to exercise the whole pipeline
// (selection → tool calls → answer). It is not a stand-in for model
// quality: being deterministic, it can never produce flaky results, so eval
// numbers obtained with it say nothing about how a real model would do.
package mockmodel

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"unicode"

	"agent-skills-platform/internal/agent"
)

// Model is the mock. The zero value is ready to use and safe for concurrent
// use (it has no state).
type Model struct{}

var _ agent.Model = Model{}

// catalogLine matches the "- name: description" lines of the orchestrator's
// selection prompt.
var catalogLine = regexp.MustCompile(`(?m)^- ([a-z0-9-]+): (.+)$`)

// Generate implements agent.Model:
//
//   - Selection (no tools offered, a skill catalog in the system prompt):
//     answers with the skill whose name and description share the most words
//     with the user's request, or "none" if nothing overlaps.
//   - Execution, first turn: calls every offered tool once, in parallel.
//   - Execution, after tool results: answers with a summary that includes
//     the tool outputs.
func (Model) Generate(ctx context.Context, req agent.ModelRequest) (agent.ModelResponse, error) {
	if err := ctx.Err(); err != nil {
		return agent.ModelResponse{}, err
	}
	if len(req.Messages) == 0 {
		return agent.ModelResponse{}, fmt.Errorf("mockmodel: request has no messages")
	}
	input := req.Messages[0].Content
	last := req.Messages[len(req.Messages)-1]

	var resp agent.ModelResponse
	switch {
	case len(req.Tools) == 0 && catalogLine.MatchString(req.System):
		resp.Content = selectSkill(req.System, input)
	case last.Role == agent.RoleUser && len(req.Tools) > 0:
		for i, t := range req.Tools {
			resp.ToolCalls = append(resp.ToolCalls, agent.ToolCall{
				ID:        fmt.Sprintf("mock_call_%d", i+1),
				Name:      t.Name,
				Arguments: json.RawMessage(`{}`),
			})
		}
	default:
		resp.Content = summarize(req.Messages)
	}
	resp.Usage = estimateUsage(req, resp)
	return resp, nil
}

// selectSkill scores each catalog entry by word overlap with the input.
// Ties go to the entry listed first, which keeps the result deterministic.
func selectSkill(system, input string) string {
	inputWords := words(input)
	best, bestScore := "none", 0
	for _, m := range catalogLine.FindAllStringSubmatch(system, -1) {
		name, description := m[1], m[2]
		score := overlap(inputWords, words(strings.ReplaceAll(name, "-", " ")+" "+description))
		if score > bestScore {
			best, bestScore = name, score
		}
	}
	return best
}

// stopWords are too common to signal intent.
var stopWords = map[string]bool{
	"the": true, "and": true, "for": true, "with": true, "this": true, "that": true,
	"why": true, "did": true, "many": true, "what": true, "when": true, "wants": true,
	"want": true, "please": true, "about": true, "from": true, "your": true, "their": true,
}

func words(s string) []string {
	var out []string
	for _, w := range strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	}) {
		if len(w) >= 3 && !stopWords[w] {
			out = append(out, w)
		}
	}
	return out
}

// overlap counts input words that match a candidate word. Words match when
// one is a prefix of the other and the shared part has at least 4 letters,
// a crude stand-in for stemming: "payments" ~ "payment", "fail" ~ "failures".
func overlap(input, candidate []string) int {
	score := 0
	for _, a := range input {
		for _, b := range candidate {
			if related(a, b) {
				score++
				break
			}
		}
	}
	return score
}

func related(a, b string) bool {
	if a == b {
		return true
	}
	short, long := a, b
	if len(short) > len(long) {
		short, long = long, short
	}
	return len(short) >= 4 && strings.HasPrefix(long, short)
}

func summarize(messages []agent.Message) string {
	var b strings.Builder
	b.WriteString("Mock summary based on the tool results.")
	for _, m := range messages {
		if m.Role != agent.RoleTool {
			continue
		}
		status := "result"
		if m.IsError {
			status = "error"
		}
		fmt.Fprintf(&b, "\n- %s %s: %s", m.ToolCallID, status, oneLine(m.Content, 500))
	}
	return b.String()
}

func oneLine(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > maxLen {
		return s[:maxLen] + "…"
	}
	return s
}

// estimateUsage approximates tokens as characters / 4, so that token
// metrics in reports are non-zero and roughly proportional to prompt size.
func estimateUsage(req agent.ModelRequest, resp agent.ModelResponse) agent.Usage {
	in := len(req.System)
	for _, m := range req.Messages {
		in += len(m.Content)
	}
	for _, t := range req.Tools {
		in += len(t.Name) + len(t.Description) + len(t.InputSchema)
	}
	out := len(resp.Content)
	for _, tc := range resp.ToolCalls {
		out += len(tc.Name) + len(tc.Arguments)
	}
	return agent.Usage{InputTokens: in/4 + 1, OutputTokens: out/4 + 1}
}
