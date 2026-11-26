package anthropic

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"agent-skills-platform/internal/agent"
)

// Wire types for the Messages API. They are unexported: callers only ever
// see agent.ModelRequest and agent.ModelResponse, so the rest of the system
// stays provider-agnostic.

type messagesRequest struct {
	Model     string        `json:"model"`
	MaxTokens int           `json:"max_tokens"`
	System    string        `json:"system,omitempty"`
	Messages  []wireMessage `json:"messages"`
	Tools     []wireTool    `json:"tools,omitempty"`
}

type wireMessage struct {
	Role    string         `json:"role"`
	Content []contentBlock `json:"content"`
}

// contentBlock is the union of the block types this client sends and
// receives: text, tool_use and tool_result.
type contentBlock struct {
	Type string `json:"type"`

	// text
	Text string `json:"text,omitempty"`

	// tool_use
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`

	// tool_result
	ToolUseID string `json:"tool_use_id,omitempty"`
	Content   string `json:"content,omitempty"`
	IsError   bool   `json:"is_error,omitempty"`
}

type wireTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"input_schema"`
}

type messagesResponse struct {
	ID         string         `json:"id"`
	Type       string         `json:"type"`
	Role       string         `json:"role"`
	Content    []contentBlock `json:"content"`
	StopReason string         `json:"stop_reason"`
	Usage      struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

// emptyObjectSchema is used for tools that declare no schema: the API
// requires input_schema to be present.
var emptyObjectSchema = json.RawMessage(`{"type":"object"}`)

// toWireRequest converts a provider-agnostic request.
//
// The main structural difference: agent.Message has one RoleTool message
// per tool result, while the Messages API requires every tool_result that
// answers an assistant turn to arrive together in the next user message.
// Consecutive tool messages are therefore merged into one user message.
func toWireRequest(model string, maxTokens int, req agent.ModelRequest) (messagesRequest, error) {
	out := messagesRequest{Model: model, MaxTokens: maxTokens, System: req.System}

	for i, m := range req.Messages {
		switch m.Role {
		case agent.RoleUser:
			if m.Content == "" {
				return messagesRequest{}, fmt.Errorf("message %d: empty user message", i)
			}
			out.Messages = append(out.Messages, wireMessage{
				Role:    "user",
				Content: []contentBlock{{Type: "text", Text: m.Content}},
			})

		case agent.RoleAssistant:
			var blocks []contentBlock
			if m.Content != "" { // the API rejects empty text blocks
				blocks = append(blocks, contentBlock{Type: "text", Text: m.Content})
			}
			for _, tc := range m.ToolCalls {
				blocks = append(blocks, contentBlock{Type: "tool_use", ID: tc.ID, Name: tc.Name, Input: objectOrEmpty(tc.Arguments)})
			}
			if len(blocks) == 0 {
				return messagesRequest{}, fmt.Errorf("message %d: empty assistant message", i)
			}
			out.Messages = append(out.Messages, wireMessage{Role: "assistant", Content: blocks})

		case agent.RoleTool:
			block := contentBlock{Type: "tool_result", ToolUseID: m.ToolCallID, Content: m.Content, IsError: m.IsError}
			if n := len(out.Messages); n > 0 && isToolResultMessage(out.Messages[n-1]) {
				out.Messages[n-1].Content = append(out.Messages[n-1].Content, block)
			} else {
				out.Messages = append(out.Messages, wireMessage{Role: "user", Content: []contentBlock{block}})
			}

		default:
			return messagesRequest{}, fmt.Errorf("message %d: unsupported role %q", i, m.Role)
		}
	}

	for _, t := range req.Tools {
		schema := t.InputSchema
		if len(schema) == 0 {
			schema = emptyObjectSchema
		}
		out.Tools = append(out.Tools, wireTool{Name: t.Name, Description: t.Description, InputSchema: schema})
	}
	return out, nil
}

func isToolResultMessage(m wireMessage) bool {
	return m.Role == "user" && len(m.Content) > 0 && m.Content[0].Type == "tool_result"
}

// objectOrEmpty returns args if it is a JSON object, otherwise {}. The API
// requires tool_use.input to be an object; anything else in the history
// would make the whole request fail with a 400.
func objectOrEmpty(args json.RawMessage) json.RawMessage {
	trimmed := strings.TrimSpace(string(args))
	if strings.HasPrefix(trimmed, "{") && json.Valid(args) {
		return args
	}
	return json.RawMessage(`{}`)
}

// Errors for stop reasons that do not yield a usable turn.
var (
	// ErrMaxTokens means the reply was cut off at max_tokens. A truncated
	// answer or tool call must not be treated as complete.
	ErrMaxTokens = errors.New("anthropic: response truncated at max_tokens")
	// ErrRefusal means the model declined to respond.
	ErrRefusal = errors.New("anthropic: model refused the request")
	// ErrContextWindowExceeded means the conversation no longer fits.
	ErrContextWindowExceeded = errors.New("anthropic: model context window exceeded")
	// ErrUnexpectedResponse covers stop reasons and shapes this client does
	// not handle (e.g. pause_turn, which only applies to server tools).
	ErrUnexpectedResponse = errors.New("anthropic: unexpected response")
)

func fromWireResponse(r messagesResponse) (agent.ModelResponse, error) {
	var out agent.ModelResponse
	var texts []string
	for _, b := range r.Content {
		switch b.Type {
		case "text":
			if b.Text != "" {
				texts = append(texts, b.Text)
			}
		case "tool_use":
			out.ToolCalls = append(out.ToolCalls, agent.ToolCall{ID: b.ID, Name: b.Name, Arguments: b.Input})
		default:
			// Other block types (e.g. thinking) are not used by the
			// orchestrator; ignoring them keeps the client forward-compatible.
		}
	}
	out.Content = strings.Join(texts, "\n\n")
	out.Usage = agent.Usage{InputTokens: r.Usage.InputTokens, OutputTokens: r.Usage.OutputTokens}

	switch r.StopReason {
	case "end_turn", "stop_sequence":
		if len(out.ToolCalls) > 0 {
			return agent.ModelResponse{}, fmt.Errorf("%w: tool_use blocks with stop_reason %q", ErrUnexpectedResponse, r.StopReason)
		}
		return out, nil
	case "tool_use":
		if len(out.ToolCalls) == 0 {
			return agent.ModelResponse{}, fmt.Errorf("%w: stop_reason tool_use without tool_use blocks", ErrUnexpectedResponse)
		}
		return out, nil
	case "max_tokens":
		return agent.ModelResponse{}, ErrMaxTokens
	case "refusal":
		return agent.ModelResponse{}, ErrRefusal
	case "model_context_window_exceeded":
		return agent.ModelResponse{}, ErrContextWindowExceeded
	default:
		return agent.ModelResponse{}, fmt.Errorf("%w: stop_reason %q", ErrUnexpectedResponse, r.StopReason)
	}
}
