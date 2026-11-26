package eval

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"

	"agent-skills-platform/internal/agent"
)

// ErrInvalidFixtures means a tool fixtures file is malformed.
var ErrInvalidFixtures = errors.New("invalid tool fixtures")

// toolNamePattern is the Messages API's constraint on tool names.
var toolNamePattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)

// ToolFixture is a stand-in tool with a canned response.
//
// Evaluations should measure the skill (routing, tool choice, reasoning
// over tool output), not a live backend: fixtures make runs reproducible,
// free of side effects (no real refunds during an eval) and independent of
// backend availability.
type ToolFixture struct {
	Name        string         `yaml:"name"`
	Description string         `yaml:"description"`
	InputSchema map[string]any `yaml:"input_schema"`
	// Response is returned verbatim, whatever the arguments.
	Response string `yaml:"response"`
	// Error, if set, is returned as a tool error instead of Response.
	Error string `yaml:"error"`
}

type fixturesFile struct {
	Tools []ToolFixture `yaml:"tools"`
}

// LoadToolFixtures reads tool fixtures from a YAML file. Decoding is strict
// for the same reason as suites: typos must fail loudly.
func LoadToolFixtures(path string) ([]agent.Tool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("load tool fixtures: %w", err)
	}
	tools, err := ParseToolFixtures(data)
	if err != nil {
		return nil, fmt.Errorf("load tool fixtures %s: %w", path, err)
	}
	return tools, nil
}

// ParseToolFixtures decodes and validates fixtures and returns them as tools.
func ParseToolFixtures(data []byte) ([]agent.Tool, error) {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	var f fixturesFile
	if err := dec.Decode(&f); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("%w: file is empty", ErrInvalidFixtures)
		}
		return nil, fmt.Errorf("%w: %w", ErrInvalidFixtures, err)
	}
	if len(f.Tools) == 0 {
		return nil, fmt.Errorf("%w: no tools defined", ErrInvalidFixtures)
	}

	var errs []error
	tools := make([]agent.Tool, 0, len(f.Tools))
	for i, fx := range f.Tools {
		tool, err := fx.toTool()
		if err != nil {
			errs = append(errs, fmt.Errorf("tool %d (%q): %w", i, fx.Name, err))
			continue
		}
		tools = append(tools, tool)
	}
	if len(errs) > 0 {
		return nil, fmt.Errorf("%w: %w", ErrInvalidFixtures, errors.Join(errs...))
	}
	return tools, nil
}

func (fx ToolFixture) toTool() (agent.Tool, error) {
	if !toolNamePattern.MatchString(fx.Name) {
		return nil, errors.New("name must match ^[a-zA-Z0-9_-]{1,128}$")
	}
	if strings.TrimSpace(fx.Description) == "" {
		return nil, errors.New("description is required: the model chooses tools by it")
	}
	if (fx.Response == "") == (fx.Error == "") {
		return nil, errors.New("exactly one of response or error is required")
	}

	var schema json.RawMessage
	if fx.InputSchema != nil {
		if t, _ := fx.InputSchema["type"].(string); t != "object" {
			return nil, errors.New(`input_schema.type must be "object"`)
		}
		var err error
		if schema, err = json.Marshal(fx.InputSchema); err != nil {
			return nil, fmt.Errorf("input_schema: %w", err)
		}
	}

	response, errMsg := fx.Response, fx.Error
	return agent.FuncTool{
		ToolSpec: agent.ToolSpec{Name: fx.Name, Description: fx.Description, InputSchema: schema},
		Fn: func(ctx context.Context, _ json.RawMessage) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			if errMsg != "" {
				return "", errors.New(errMsg)
			}
			return response, nil
		},
	}, nil
}
