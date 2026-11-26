// Package agent runs tasks with skills: it chooses a skill, loads its
// instructions, and drives a tool-calling loop against a language model.
//
// The package is provider-agnostic. Model and Tool are small interfaces, so a
// real LLM client (or an MCP tool bridge) can be plugged in later without
// changing the orchestration logic, and tests can use scripted fakes.
package agent

import (
	"context"
	"encoding/json"
)

// Role identifies the author of a Message.
type Role string

// Message roles.
const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Message is one entry of the conversation sent to the model.
type Message struct {
	Role    Role
	Content string

	// ToolCalls is set on assistant messages that request tool calls.
	ToolCalls []ToolCall

	// ToolCallID is set on tool messages and links the result to the
	// ToolCall.ID it answers.
	ToolCallID string

	// IsError marks a tool message whose Content describes a failure.
	IsError bool
}

// ToolCall is a model's request to run a tool.
type ToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// ToolSpec describes a tool to the model.
type ToolSpec struct {
	Name        string
	Description string
	// InputSchema is a JSON Schema for the arguments. It may be empty.
	InputSchema json.RawMessage
}

// ModelRequest is a single call to the model.
type ModelRequest struct {
	System   string
	Messages []Message
	Tools    []ToolSpec
}

// ModelResponse is the model's reply: either a final answer (no ToolCalls)
// or one or more tool calls, optionally with accompanying text.
type ModelResponse struct {
	Content   string
	ToolCalls []ToolCall
	Usage     Usage
}

// Usage is the token consumption reported by the model provider.
type Usage struct {
	InputTokens  int
	OutputTokens int
}

func (u *Usage) add(other Usage) {
	u.InputTokens += other.InputTokens
	u.OutputTokens += other.OutputTokens
}

// Model generates the next assistant turn.
//
// Implementations must be safe for concurrent use and must treat the request
// as read-only: the orchestrator reuses its message slice between calls.
type Model interface {
	Generate(ctx context.Context, req ModelRequest) (ModelResponse, error)
}
