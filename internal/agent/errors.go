package agent

import "errors"

// Errors returned by the orchestrator. Compare with errors.Is.
var (
	// ErrEmptyTask means the task input was empty or only whitespace.
	ErrEmptyTask = errors.New("task input is empty")

	// ErrNoSuitableSkill means automatic selection found no skill for the
	// task (empty registry, or the model answered "none").
	ErrNoSuitableSkill = errors.New("no suitable skill")

	// ErrInvalidSelection means the model's skill choice was not one of
	// the offered skills.
	ErrInvalidSelection = errors.New("invalid skill selection")

	// ErrMissingTools means the toolbox lacks tools the skill requires.
	ErrMissingTools = errors.New("required tools are not available")

	// ErrMaxStepsExceeded means the model kept calling tools without
	// producing a final answer within the step limit.
	ErrMaxStepsExceeded = errors.New("maximum agent steps exceeded")
)
