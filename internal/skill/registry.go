package skill

import (
	"context"
	"errors"
)

// SkillRegistry provides read access to the set of available Skills.
//
// Implementations must be safe for concurrent use by multiple goroutines and
// must honour context cancellation.
type SkillRegistry interface {
	// Get returns the Skill with exactly the given name.
	// It returns an error wrapping ErrInvalidSkillName for a malformed name
	// and ErrSkillNotFound when no such Skill exists.
	Get(ctx context.Context, name string) (*Skill, error)

	// List returns all valid Skills ordered by name. It never returns a nil
	// slice on success.
	List(ctx context.Context) ([]Skill, error)

	// Search returns the Skills whose name, description or any tag contains
	// query, compared case-insensitively. A query that is empty or only
	// whitespace matches every Skill (it behaves like List).
	Search(ctx context.Context, query string) ([]Skill, error)
}

// Sentinel errors. Implementations wrap them with %w and add context, so
// callers should compare with errors.Is rather than ==.
//
// The set is intentionally small and describes *what* went wrong in domain
// terms, not *how* a particular backend failed. Low-level causes (e.g.
// fs.ErrPermission) stay in the wrap chain for diagnosis but are not part of
// the contract.
var (
	// ErrSkillNotFound means no Skill with the requested name exists.
	ErrSkillNotFound = errors.New("skill not found")

	// ErrInvalidSkillName means the requested name is syntactically invalid.
	// It is a client error and distinct from ErrSkillNotFound.
	ErrInvalidSkillName = errors.New("invalid skill name")

	// ErrMalformedSkill means a Skill exists in the backing store but cannot
	// be loaded because its content or layout is broken. The more specific
	// ErrMissingSkillFile and ErrInvalidMetadata are always reported
	// together with ErrMalformedSkill, so callers can test either level.
	ErrMalformedSkill = errors.New("malformed skill")

	// ErrMissingSkillFile means the Skill directory has no SKILL.md.
	ErrMissingSkillFile = errors.New("missing SKILL.md")

	// ErrInvalidMetadata means the SKILL.md frontmatter is missing,
	// unparseable, or fails validation.
	ErrInvalidMetadata = errors.New("invalid skill metadata")

	// ErrInvalidRegistryRoot means the registry's root location does not
	// exist, is not a directory, or cannot be opened.
	ErrInvalidRegistryRoot = errors.New("invalid registry root")
)
