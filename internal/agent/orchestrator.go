package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"agent-skills-platform/internal/skill"
)

const (
	defaultMaxSteps    = 10
	defaultToolTimeout = 30 * time.Second

	// maxToolOutputBytes caps what a single tool result may add to the
	// conversation, protecting the model's context window (and cost) from
	// a tool that returns, say, a whole database table.
	maxToolOutputBytes = 64 << 10

	// noSkillChoice is the answer the selection prompt asks for when no
	// skill fits.
	noSkillChoice = "none"
)

// SkillSource is what the orchestrator needs from a skill registry. It is
// declared here, by the consumer, rather than widening skill.SkillRegistry:
// the HTTP API has no use for instruction bodies.
// *skill.FileSystemSkillRegistry satisfies it.
type SkillSource interface {
	List(ctx context.Context) ([]skill.Skill, error)
	GetDocument(ctx context.Context, name string) (*skill.Document, error)
}

// Task is a unit of work for the orchestrator.
type Task struct {
	// Input is the user's request.
	Input string
	// Skill optionally names the skill to use. When empty, the model
	// selects one from the registry's catalog.
	Skill string
}

// SelectionMethod records how the skill for a run was chosen.
type SelectionMethod string

// Selection methods.
const (
	SelectedExplicitly SelectionMethod = "explicit"
	SelectedByModel    SelectionMethod = "model"
)

// Result is the outcome and trace of a Run. The trace (selection method,
// model call count, every tool invocation) is the raw material the planned
// evaluation engine will score.
type Result struct {
	Skill      skill.Skill
	SelectedBy SelectionMethod
	Output     string
	ModelCalls int
	// Usage is the total token consumption of all model calls of the run,
	// including skill selection.
	Usage     Usage
	ToolCalls []ToolInvocation
}

// ToolInvocation records one tool call requested by the model.
type ToolInvocation struct {
	Step      int
	ID        string
	Name      string
	Arguments json.RawMessage
	Output    string
	// Error is the failure reported back to the model, if any: an
	// unavailable tool, invalid arguments, a tool error, panic or timeout.
	Error    string
	Duration time.Duration
}

// Orchestrator runs tasks. It is immutable after construction and safe for
// concurrent use; all per-run state lives in Run's local variables.
type Orchestrator struct {
	skills      SkillSource
	model       Model
	tools       *Toolbox
	maxSteps    int
	toolTimeout time.Duration
	now         func() time.Time
}

// Option configures an Orchestrator.
type Option func(*Orchestrator)

// WithMaxSteps limits the number of model calls in the execution loop
// (default 10). Values < 1 are ignored.
func WithMaxSteps(n int) Option {
	return func(o *Orchestrator) {
		if n >= 1 {
			o.maxSteps = n
		}
	}
}

// WithToolTimeout bounds each individual tool call (default 30s).
// A value <= 0 disables the per-call limit; the run's context still applies.
func WithToolTimeout(d time.Duration) Option {
	return func(o *Orchestrator) { o.toolTimeout = d }
}

// WithClock sets the source of "today" given to the model (default
// time.Now). Pin it to make runs reproducible, e.g. in evaluations whose
// fixture data has fixed dates. A nil function is ignored.
func WithClock(now func() time.Time) Option {
	return func(o *Orchestrator) {
		if now != nil {
			o.now = now
		}
	}
}

// New returns an Orchestrator. All dependencies are required.
func New(skills SkillSource, model Model, tools *Toolbox, opts ...Option) (*Orchestrator, error) {
	switch {
	case skills == nil:
		return nil, errors.New("agent: nil SkillSource")
	case model == nil:
		return nil, errors.New("agent: nil Model")
	case tools == nil:
		return nil, errors.New("agent: nil Toolbox")
	}
	o := &Orchestrator{
		skills:      skills,
		model:       model,
		tools:       tools,
		maxSteps:    defaultMaxSteps,
		toolTimeout: defaultToolTimeout,
		now:         time.Now,
	}
	for _, opt := range opts {
		opt(o)
	}
	return o, nil
}

// Run executes task:
//
//  1. resolve the skill (explicitly named, or chosen by the model from the
//     catalog of names and descriptions);
//  2. load its instructions and check that every required tool exists;
//  3. loop: call the model with the instructions as the system prompt and
//     only the skill's required tools; run the tools it asks for and feed
//     the results back; stop at the first answer without tool calls.
//
// Run returns a non-nil Result whenever the task was accepted, even
// together with an error: every model call costs time and tokens, and a
// failed run (including a failed or negative skill selection, where Skill
// stays zero) must still be measurable. The Result is nil only for
// ErrEmptyTask, when nothing was attempted.
func (o *Orchestrator) Run(ctx context.Context, task Task) (*Result, error) {
	input := strings.TrimSpace(task.Input)
	if input == "" {
		return nil, ErrEmptyTask
	}

	res := &Result{}
	doc, err := o.resolveSkill(ctx, task.Skill, input, res)
	if err != nil {
		return res, err
	}
	res.Skill = doc.Skill

	if doc.Instructions == "" {
		return res, fmt.Errorf("skill %q: %w: no instructions", doc.Skill.Name, skill.ErrMalformedSkill)
	}
	// Least privilege: the model only ever sees the tools the skill
	// declares, even if the toolbox holds more.
	allowed, specs, err := o.tools.subset(doc.Skill.RequiredTools)
	if err != nil {
		return res, fmt.Errorf("skill %q: %w", doc.Skill.Name, err)
	}

	if err := o.execute(ctx, doc, input, allowed, specs, res); err != nil {
		return res, fmt.Errorf("run skill %q: %w", doc.Skill.Name, err)
	}
	return res, nil
}

// resolveSkill returns the document of the explicitly requested skill or of
// the one the model selects.
func (o *Orchestrator) resolveSkill(ctx context.Context, name, input string, res *Result) (*skill.Document, error) {
	res.SelectedBy = SelectedExplicitly
	if name == "" {
		res.SelectedBy = SelectedByModel
		var err error
		if name, err = o.selectSkill(ctx, input, res); err != nil {
			return nil, fmt.Errorf("select skill: %w", err)
		}
	}

	doc, err := o.skills.GetDocument(ctx, name)
	if err != nil {
		return nil, fmt.Errorf("load skill: %w", err)
	}
	return doc, nil
}

// selectSkill asks the model to pick one skill from the catalog.
//
// Only names and descriptions are sent (progressive disclosure: instructions
// are loaded for the chosen skill alone). The answer is untrusted model
// output, so it is accepted only if it exactly matches a catalog name.
func (o *Orchestrator) selectSkill(ctx context.Context, input string, res *Result) (string, error) {
	catalog, err := o.skills.List(ctx)
	if err != nil {
		return "", fmt.Errorf("list skills: %w", err)
	}
	if len(catalog) == 0 {
		return "", fmt.Errorf("%w: registry is empty", ErrNoSuitableSkill)
	}

	res.ModelCalls++
	resp, err := o.model.Generate(ctx, ModelRequest{
		System:   selectionPrompt(catalog),
		Messages: []Message{{Role: RoleUser, Content: input}},
	})
	if err != nil {
		return "", fmt.Errorf("model: %w", err)
	}
	res.Usage.add(resp.Usage)
	if len(resp.ToolCalls) > 0 {
		return "", fmt.Errorf("%w: model requested tool calls during selection", ErrInvalidSelection)
	}

	choice := normalizeChoice(resp.Content)
	if choice == noSkillChoice {
		return "", ErrNoSuitableSkill
	}
	for _, s := range catalog {
		if s.Name == choice {
			return choice, nil
		}
	}
	return "", fmt.Errorf("%w: %q is not in the catalog", ErrInvalidSelection, truncate(choice, 100))
}

// normalizeChoice removes formatting models commonly add around a one-word
// answer ("`refund-processing`", "\"none\".\n").
func normalizeChoice(s string) string {
	return strings.ToLower(strings.Trim(strings.TrimSpace(s), "`'\". \t\r\n"))
}

func selectionPrompt(catalog []skill.Skill) string {
	var b strings.Builder
	b.WriteString("You route user requests to skills. Available skills:\n\n")
	for _, s := range catalog {
		fmt.Fprintf(&b, "- %s: %s\n", s.Name, s.Description)
	}
	fmt.Fprintf(&b, "\nReply with exactly one skill name from the list, or %q if none fits. "+
		"Reply with the name only.", noSkillChoice)
	return b.String()
}

// executionPrompt builds the system prompt for a skill run. Today's date is
// included because a model has no clock of its own: without it, requests
// such as "yesterday" or "last week" are resolved against whatever date the
// model guesses (in practice, one from its training data).
func executionPrompt(doc *skill.Document, today time.Time) string {
	return fmt.Sprintf("You are executing the %q skill: %s\n\nToday's date is %s (%s).\n\nFollow these instructions:\n\n%s",
		doc.Skill.Name, doc.Skill.Description, today.Format("2006-01-02"), today.Weekday(), doc.Instructions)
}

// execute runs the model/tool loop until a final answer or the step limit.
func (o *Orchestrator) execute(ctx context.Context, doc *skill.Document, input string,
	allowed map[string]Tool, specs []ToolSpec, res *Result) error {

	system := executionPrompt(doc, o.now())
	messages := []Message{{Role: RoleUser, Content: input}}

	for step := 1; step <= o.maxSteps; step++ {
		if err := ctx.Err(); err != nil {
			return err
		}

		res.ModelCalls++
		resp, err := o.model.Generate(ctx, ModelRequest{System: system, Messages: messages, Tools: specs})
		if err != nil {
			return fmt.Errorf("model call %d: %w", step, err)
		}
		res.Usage.add(resp.Usage)
		messages = append(messages, Message{Role: RoleAssistant, Content: resp.Content, ToolCalls: resp.ToolCalls})

		if len(resp.ToolCalls) == 0 {
			res.Output = resp.Content
			return nil
		}

		// Tool calls of one step run sequentially: simple, deterministic,
		// and the order of results matches the order of requests.
		for _, call := range resp.ToolCalls {
			inv := o.invoke(ctx, allowed, step, call)
			res.ToolCalls = append(res.ToolCalls, inv)
			if err := ctx.Err(); err != nil {
				return err // the run itself was cancelled; stop calling tools
			}
			messages = append(messages, Message{
				Role:       RoleTool,
				ToolCallID: call.ID,
				Content:    toolResultContent(inv),
				IsError:    inv.Error != "",
			})
		}
	}
	return fmt.Errorf("%w (%d)", ErrMaxStepsExceeded, o.maxSteps)
}

// invoke runs one tool call and records it. Every failure becomes part of
// the invocation (and is reported to the model) rather than aborting the
// run: models routinely recover from a bad argument or a transient error.
func (o *Orchestrator) invoke(ctx context.Context, allowed map[string]Tool, step int, call ToolCall) ToolInvocation {
	inv := ToolInvocation{Step: step, ID: call.ID, Name: call.Name, Arguments: call.Arguments}

	tool, ok := allowed[call.Name]
	if !ok {
		inv.Error = fmt.Sprintf("tool %q is not available; use one of the provided tools", truncate(call.Name, 100))
		return inv
	}
	args := call.Arguments
	if len(args) == 0 {
		args = json.RawMessage("{}")
	}
	if !json.Valid(args) {
		inv.Error = "tool arguments are not valid JSON"
		return inv
	}

	start := time.Now()
	out, err := o.callTool(ctx, tool, args)
	inv.Duration = time.Since(start)
	if err != nil {
		inv.Error = err.Error()
		return inv
	}
	inv.Output = truncate(out, maxToolOutputBytes)
	return inv
}

// callTool applies the per-call timeout and converts a panicking tool into
// an error, so one faulty tool cannot crash the process or the run.
func (o *Orchestrator) callTool(ctx context.Context, tool Tool, args json.RawMessage) (out string, err error) {
	if o.toolTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, o.toolTimeout)
		defer cancel()
	}
	defer func() {
		if v := recover(); v != nil {
			out, err = "", fmt.Errorf("tool panicked: %v", v)
		}
	}()
	return tool.Call(ctx, args)
}

func toolResultContent(inv ToolInvocation) string {
	if inv.Error != "" {
		return "error: " + inv.Error
	}
	return inv.Output
}

// truncate shortens s to at most maxBytes bytes without splitting a UTF-8
// character, appending a marker so the model knows content was cut.
func truncate(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "…[truncated]"
}
