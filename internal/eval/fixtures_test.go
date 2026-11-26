package eval

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseToolFixtures(t *testing.T) {
	data := `
tools:
  - name: payment_search
    description: Search payments by status.
    input_schema:
      type: object
      properties:
        status: {type: string}
    response: '[{"id":"pay_1","status":"failed"}]'
  - name: refund_create
    description: Create a refund.
    error: refunds are disabled
`
	tools, err := ParseToolFixtures([]byte(data))
	if err != nil {
		t.Fatalf("ParseToolFixtures: %v", err)
	}
	if len(tools) != 2 {
		t.Fatalf("tools = %d", len(tools))
	}

	spec := tools[0].Spec()
	var schema map[string]any
	if err := json.Unmarshal(spec.InputSchema, &schema); err != nil || schema["type"] != "object" {
		t.Fatalf("schema = %s (%v)", spec.InputSchema, err)
	}
	out, err := tools[0].Call(context.Background(), json.RawMessage(`{"status":"failed"}`))
	if err != nil || out != `[{"id":"pay_1","status":"failed"}]` {
		t.Fatalf("Call = (%q, %v)", out, err)
	}

	if tools[1].Spec().InputSchema != nil {
		t.Fatalf("tool without schema should leave it empty, got %s", tools[1].Spec().InputSchema)
	}
	if _, err := tools[1].Call(context.Background(), nil); err == nil || err.Error() != "refunds are disabled" {
		t.Fatalf("error fixture returned %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tools[0].Call(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled call returned %v", err)
	}
}

func TestParseToolFixtures_Invalid(t *testing.T) {
	tests := map[string]struct{ data, want string }{
		"empty":              {"", "file is empty"},
		"no tools":           {"tools: []", "no tools defined"},
		"unknown key":        {"tools:\n  - name: a\n    description: d\n    respons: x\n", "respons"},
		"bad name":           {"tools:\n  - name: 'bad name'\n    description: d\n    response: x\n", "name must match"},
		"no description":     {"tools:\n  - name: a\n    response: x\n", "description is required"},
		"neither":            {"tools:\n  - name: a\n    description: d\n", "exactly one of response or error"},
		"both":               {"tools:\n  - name: a\n    description: d\n    response: x\n    error: y\n", "exactly one of response or error"},
		"non-object schema":  {"tools:\n  - name: a\n    description: d\n    response: x\n    input_schema: {type: string}\n", `input_schema.type must be "object"`},
		"all errors at once": {"tools:\n  - name: ''\n    response: x\n  - name: b\n    description: d\n", "tool 1"},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			_, err := ParseToolFixtures([]byte(tt.data))
			if !errors.Is(err, ErrInvalidFixtures) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want ErrInvalidFixtures mentioning %q", err, tt.want)
			}
		})
	}
}

func TestLoadToolFixtures_RepositorySample(t *testing.T) {
	tools, err := LoadToolFixtures(filepath.Join("..", "..", "evals", "tools.yaml"))
	if err != nil {
		t.Fatalf("LoadToolFixtures: %v", err)
	}
	names := map[string]bool{}
	for _, tool := range tools {
		names[tool.Spec().Name] = true
	}
	for _, want := range []string{"payment_search", "payment_details", "refund_create"} {
		if !names[want] {
			t.Errorf("sample fixtures missing %q", want)
		}
	}
}
