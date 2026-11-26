// Package skill contains the Skill domain model and the SkillRegistry
// abstraction used to discover and look up agent skills.
package skill

import (
	"fmt"
	"regexp"
)

// MaxNameLength is the maximum length of a Skill name.
const MaxNameLength = 64

// namePattern restricts Skill names to lowercase "kebab-case":
// one or more [a-z0-9] runs separated by single hyphens.
//
// The pattern is deliberately an allowlist. Because it cannot match path
// separators ("/" or "\"), dots, NUL bytes, drive letters or whitespace, a
// valid name is always a single, plain path element. That is the first line
// of defence against path traversal; the filesystem registry adds a second,
// independent one (os.Root) so neither check has to be perfect on its own.
var namePattern = regexp.MustCompile(`^[a-z0-9]+(?:-[a-z0-9]+)*$`)

// Skill is the metadata describing a single agent skill.
//
// The struct only carries JSON tags: it is the shape the future HTTP API
// returns. How a Skill is serialized on disk (YAML frontmatter today, a
// database row tomorrow) is the concern of the registry implementation, which
// decodes into its own storage-specific type and converts to Skill.
type Skill struct {
	Name          string   `json:"name"`
	Description   string   `json:"description"`
	Version       string   `json:"version"`
	Tags          []string `json:"tags"`
	RequiredTools []string `json:"required_tools"`

	// Path is the location of the Skill in its backing store (for the
	// filesystem registry: the absolute path of the skill directory). It is
	// an internal detail and is never serialized to API clients.
	Path string `json:"-"`
}

// Document is a Skill together with its instructions (the Markdown body of
// SKILL.md). Instructions can be large, so they are only loaded on demand
// and never part of List or Search results.
type Document struct {
	Skill        Skill
	Instructions string
}

// ValidateName reports whether name is an acceptable Skill name.
// It returns an error wrapping ErrInvalidSkillName when it is not.
//
// It is exported so that transport layers can reject bad input early
// (e.g. HTTP 400) without touching the registry.
func ValidateName(name string) error {
	switch {
	case name == "":
		return fmt.Errorf("%w: name is empty", ErrInvalidSkillName)
	case len(name) > MaxNameLength:
		return fmt.Errorf("%w: name exceeds %d characters", ErrInvalidSkillName, MaxNameLength)
	case !namePattern.MatchString(name):
		return fmt.Errorf("%w: %q must be lowercase letters, digits and single hyphens", ErrInvalidSkillName, name)
	}
	return nil
}
