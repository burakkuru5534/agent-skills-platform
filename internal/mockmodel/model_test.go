package mockmodel

import (
	"context"
	"errors"
	"strings"
	"testing"

	"agent-skills-platform/internal/agent"
)

const catalog = `You route user requests to skills. Available skills:

- payment-analysis: Analyze payment transactions and identify failures.
- refund-processing: Validate and process customer refund requests.

Reply with exactly one skill name from the list, or "none" if none fits.`

func selection(input string) agent.ModelRequest {
	return agent.ModelRequest{System: catalog, Messages: []agent.Message{{Role: agent.RoleUser, Content: input}}}
}

func TestSelection(t *testing.T) {
	tests := []struct {
		input string
		want  string
	}{
		{"Why did so many card payments fail yesterday?", "payment-analysis"},
		{"Customer wants a refund for order 4711.", "refund-processing"},
		{"Please PROCESS this REFUND", "refund-processing"},
		{"Analyze transactions", "payment-analysis"},
		{"Write me a haiku about autumn.", "none"},
		{"the and for", "none"},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			resp, err := Model{}.Generate(context.Background(), selection(tt.input))
			if err != nil {
				t.Fatal(err)
			}
			if resp.Content != tt.want || len(resp.ToolCalls) != 0 {
				t.Fatalf("got %+v, want %q", resp, tt.want)
			}
		})
	}
}

func TestExecutionFlow(t *testing.T) {
	tools := []agent.ToolSpec{{Name: "payment_search"}, {Name: "payment_details"}}
	req := agent.ModelRequest{
		System:   `You are executing the "payment-analysis" skill`,
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "Summarize failures"}},
		Tools:    tools,
	}

	first, err := Model{}.Generate(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if len(first.ToolCalls) != 2 || first.ToolCalls[0].Name != "payment_search" || first.ToolCalls[1].ID != "mock_call_2" {
		t.Fatalf("first turn = %+v, want one call per tool", first)
	}

	req.Messages = append(req.Messages,
		agent.Message{Role: agent.RoleAssistant, ToolCalls: first.ToolCalls},
		agent.Message{Role: agent.RoleTool, ToolCallID: "mock_call_1", Content: "[{\"failure_reason\":\n \"card_declined\"}]"},
		agent.Message{Role: agent.RoleTool, ToolCallID: "mock_call_2", Content: "not found", IsError: true},
	)
	second, err := Model{}.Generate(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if len(second.ToolCalls) != 0 {
		t.Fatalf("second turn called tools again: %+v", second.ToolCalls)
	}
	for _, want := range []string{`mock_call_1 result: [{"failure_reason": "card_declined"}]`, "mock_call_2 error: not found"} {
		if !strings.Contains(second.Content, want) {
			t.Errorf("summary missing %q:\n%s", want, second.Content)
		}
	}
	if second.Usage.InputTokens == 0 || second.Usage.OutputTokens == 0 {
		t.Errorf("usage = %+v, want non-zero estimates", second.Usage)
	}
}

func TestSkillWithoutToolsAnswersDirectly(t *testing.T) {
	resp, err := Model{}.Generate(context.Background(), agent.ModelRequest{
		System:   `You are executing the "x" skill`,
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}},
	})
	if err != nil || resp.Content == "" || len(resp.ToolCalls) != 0 {
		t.Fatalf("got (%+v, %v), want a direct answer", resp, err)
	}
}

func TestErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := (Model{}).Generate(ctx, selection("x")); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: err = %v", err)
	}
	if _, err := (Model{}).Generate(context.Background(), agent.ModelRequest{}); err == nil {
		t.Fatal("empty request accepted")
	}
}
