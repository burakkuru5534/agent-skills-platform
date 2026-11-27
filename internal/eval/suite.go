// Package eval measures how well skills perform: it runs suites of test
// cases through the agent orchestrator and grades each run with
// deterministic checks (skill routing, tool usage, output content and
// efficiency budgets).
package eval

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"agent-skills-platform/internal/skill"
)

// NoSkill, used as Expectation.Skill, asserts that automatic selection
// finds no suitable skill (negative routing case).
const NoSkill = "none"

// ErrInvalidSuite means a suite file is malformed or contradictory.
var ErrInvalidSuite = errors.New("invalid eval suite")

// Suite is a named set of evaluation cases.
type Suite struct {
	Name string `yaml:"name"`
	// Today optionally pins the date given to the model (YYYY-MM-DD).
	// Fixture data has fixed dates, so without it "yesterday" would point
	// somewhere else every day and results would not be reproducible.
	Today string `yaml:"today"`
	Cases []Case `yaml:"cases"`
}

const todayLayout = "2006-01-02"

// Clock returns a clock fixed at Today (noon UTC, so the date is the same in
// every time zone) and true, or nil and false when Today is not set. It
// assumes a validated suite.
func (s *Suite) Clock() (func() time.Time, bool) {
	if s.Today == "" {
		return nil, false
	}
	day, err := time.Parse(todayLayout, s.Today)
	if err != nil {
		return nil, false
	}
	fixed := day.Add(12 * time.Hour)
	return func() time.Time { return fixed }, true
}

// Case is a single task and what a correct run looks like.
type Case struct {
	ID    string `yaml:"id"`
	Input string `yaml:"input"`
	// Skill forces the skill, skipping selection, to evaluate execution
	// in isolation. Empty means the orchestrator selects automatically.
	Skill  string      `yaml:"skill"`
	Expect Expectation `yaml:"expect"`
}

// Expectation lists the checks for a case. Zero values mean "not checked".
type Expectation struct {
	// Skill is the skill that should be used, or NoSkill.
	Skill string `yaml:"skill"`
	// ToolsCalled must each be executed successfully at least once.
	ToolsCalled []string `yaml:"tools_called"`
	// ToolsNotCalled must never be requested, even unsuccessfully.
	ToolsNotCalled []string `yaml:"tools_not_called"`
	// OutputContains / OutputNotContains are case-insensitive substrings.
	OutputContains    []string `yaml:"output_contains"`
	OutputNotContains []string `yaml:"output_not_contains"`
	// MaxModelCalls / MaxToolCalls are efficiency budgets (0 = unlimited).
	MaxModelCalls int `yaml:"max_model_calls"`
	MaxToolCalls  int `yaml:"max_tool_calls"`
}

func (e Expectation) isEmpty() bool {
	return e.Skill == "" && len(e.ToolsCalled) == 0 && len(e.ToolsNotCalled) == 0 &&
		len(e.OutputContains) == 0 && len(e.OutputNotContains) == 0 &&
		e.MaxModelCalls == 0 && e.MaxToolCalls == 0
}

// LoadSuite reads and validates a suite from a YAML file. The path is
// operator-provided and trusted, unlike skill names in the registry.
func LoadSuite(path string) (*Suite, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("load eval suite: %w", err)
	}
	s, err := ParseSuite(data)
	if err != nil {
		return nil, fmt.Errorf("load eval suite %s: %w", path, err)
	}
	return s, nil
}

// ParseSuite decodes and validates a suite.
//
// Decoding is strict (unknown keys are errors), unlike SKILL.md frontmatter:
// a typo such as "tools_caled" would otherwise silently disable a check and
// make a broken skill look green.
func ParseSuite(data []byte) (*Suite, error) {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)

	var s Suite
	if err := dec.Decode(&s); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("%w: file is empty", ErrInvalidSuite)
		}
		return nil, fmt.Errorf("%w: %w", ErrInvalidSuite, err)
	}
	if err := s.Validate(); err != nil {
		return nil, err
	}
	return &s, nil
}

// Validate reports every problem in the suite at once (joined), so authors
// can fix a file in one pass. The returned error wraps ErrInvalidSuite.
func (s *Suite) Validate() error {
	var errs []error
	addf := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }

	if strings.TrimSpace(s.Name) == "" {
		addf("suite name is required")
	}
	if len(s.Cases) == 0 {
		addf("suite has no cases")
	}
	if s.Today != "" {
		if _, err := time.Parse(todayLayout, s.Today); err != nil {
			addf("today must be a date in YYYY-MM-DD format, got %q", s.Today)
		}
	}

	seen := make(map[string]bool, len(s.Cases))
	for i, c := range s.Cases {
		label := fmt.Sprintf("case %d (%q)", i, c.ID)
		switch {
		case c.ID == "":
			addf("case %d: id is required", i)
		case seen[c.ID]:
			addf("%s: duplicate id", label)
		}
		seen[c.ID] = true

		if strings.TrimSpace(c.Input) == "" {
			addf("%s: input is required", label)
		}
		if c.Skill != "" {
			if err := skill.ValidateName(c.Skill); err != nil {
				addf("%s: skill: %w", label, err)
			}
		}
		errs = append(errs, validateExpectation(label, c)...)
	}

	if len(errs) == 0 {
		return nil
	}
	return fmt.Errorf("%w: %w", ErrInvalidSuite, errors.Join(errs...))
}

func validateExpectation(label string, c Case) []error {
	var errs []error
	addf := func(format string, args ...any) { errs = append(errs, fmt.Errorf(label+": "+format, args...)) }
	e := c.Expect

	if e.isEmpty() {
		addf("expect has no checks; a case that cannot fail measures nothing")
	}
	switch {
	case e.Skill == NoSkill:
		if c.Skill != "" {
			addf("expect.skill is %q but the case forces skill %q", NoSkill, c.Skill)
		}
		if len(e.ToolsCalled) > 0 || len(e.OutputContains) > 0 {
			addf("expect.skill %q cannot be combined with tools_called or output_contains", NoSkill)
		}
	case e.Skill != "":
		if err := skill.ValidateName(e.Skill); err != nil {
			addf("expect.skill: %w", err)
		}
		if c.Skill != "" && c.Skill != e.Skill {
			addf("forces skill %q but expects %q", c.Skill, e.Skill)
		}
	}
	if e.MaxModelCalls < 0 || e.MaxToolCalls < 0 {
		addf("max_model_calls and max_tool_calls must not be negative")
	}
	for _, list := range [][]string{e.ToolsCalled, e.ToolsNotCalled, e.OutputContains, e.OutputNotContains} {
		for _, v := range list {
			if strings.TrimSpace(v) == "" {
				addf("expectation lists must not contain empty values")
				return errs
			}
		}
	}
	for _, called := range e.ToolsCalled {
		for _, notCalled := range e.ToolsNotCalled {
			if called == notCalled {
				addf("tool %q is in both tools_called and tools_not_called", called)
			}
		}
	}
	return errs
}
