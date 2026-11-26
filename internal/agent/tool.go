package agent

import (
	"context"
	"encoding/json"
	"fmt"
)

// Tool is a capability the model can invoke.
//
// Implementations must be safe for concurrent use: one Toolbox is shared by
// every concurrent Run.
type Tool interface {
	Spec() ToolSpec
	// Call executes the tool. A returned error is reported back to the
	// model as the tool result, so it can recover; it does not abort the run.
	Call(ctx context.Context, args json.RawMessage) (string, error)
}

// FuncTool adapts a function to the Tool interface.
type FuncTool struct {
	ToolSpec ToolSpec
	Fn       func(ctx context.Context, args json.RawMessage) (string, error)
}

// Spec implements Tool.
func (t FuncTool) Spec() ToolSpec { return t.ToolSpec }

// Call implements Tool.
func (t FuncTool) Call(ctx context.Context, args json.RawMessage) (string, error) {
	return t.Fn(ctx, args)
}

// Toolbox is an immutable set of tools indexed by name.
type Toolbox struct {
	tools map[string]Tool
}

// NewToolbox returns a Toolbox containing tools. Names must be non-empty and
// unique. Silently letting one tool shadow another would make the model's
// behaviour depend on registration order.
func NewToolbox(tools ...Tool) (*Toolbox, error) {
	b := &Toolbox{tools: make(map[string]Tool, len(tools))}
	for i, t := range tools {
		if t == nil {
			return nil, fmt.Errorf("tool %d is nil", i)
		}
		name := t.Spec().Name
		if name == "" {
			return nil, fmt.Errorf("tool %d has an empty name", i)
		}
		if _, dup := b.tools[name]; dup {
			return nil, fmt.Errorf("duplicate tool %q", name)
		}
		b.tools[name] = t
	}
	return b, nil
}

// Lookup returns the tool with the given name.
func (b *Toolbox) Lookup(name string) (Tool, bool) {
	t, ok := b.tools[name]
	return t, ok
}

// subset returns the tools named in names, in that order, or an error that
// wraps ErrMissingTools and lists every absent name.
func (b *Toolbox) subset(names []string) (map[string]Tool, []ToolSpec, error) {
	tools := make(map[string]Tool, len(names))
	specs := make([]ToolSpec, 0, len(names))
	var missing []string
	for _, name := range names {
		t, ok := b.tools[name]
		if !ok {
			missing = append(missing, name)
			continue
		}
		if _, seen := tools[name]; seen {
			continue // tolerate a tool listed twice in required_tools
		}
		tools[name] = t
		specs = append(specs, t.Spec())
	}
	if len(missing) > 0 {
		return nil, nil, fmt.Errorf("%w: %q", ErrMissingTools, missing)
	}
	return tools, specs, nil
}
