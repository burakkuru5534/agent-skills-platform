package skill

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"gopkg.in/yaml.v3"
)

const (
	// SkillFileName is the name of the metadata file inside a skill directory.
	SkillFileName = "SKILL.md"

	// maxSkillFileSize bounds how much of a SKILL.md is read into memory, so
	// a huge (or endless, e.g. a device node) file cannot exhaust memory.
	maxSkillFileSize = 1 << 20 // 1 MiB

	frontmatterDelimiter = "---"
)

// Compile-time check that the implementation satisfies the interface.
var _ SkillRegistry = (*FileSystemSkillRegistry)(nil)

// FileSystemSkillRegistry is a SkillRegistry backed by a directory tree:
//
//	<root>/<skill-name>/SKILL.md
//
// # Directory handling (List)
//
//   - Entries whose name starts with "." (e.g. .git) and regular files at the
//     root (e.g. README.md) are ignored silently: they are not skills.
//   - A directory whose name is not a valid Skill name, or whose Skill is
//     malformed (no SKILL.md, bad frontmatter, symlink, name mismatch,
//     oversized file), is skipped and a warning is logged. One broken skill
//     must not hide all the others.
//   - Any other error (permission denied, I/O error, unreadable root,
//     context cancellation) fails the whole List call. These indicate an
//     environment problem; returning a silently incomplete list would be
//     worse than failing.
//
// # Security model
//
// Trusted: the root directory path (operator configuration) and the people
// who write files under it. Untrusted: every Skill name passed to Get.
//
// Two independent layers keep reads inside the root:
//
//  1. ValidateName allows only [a-z0-9-] names, so a name can never contain a
//     separator or "..".
//  2. All access goes through os.Root (Go 1.24+), which resolves every path
//     component relative to an open directory handle and refuses to step
//     outside it, including via symlinks or "..", without the check-then-use
//     race of "filepath.Clean + strings.HasPrefix".
//
// On top of that, symlinks are not supported for skill directories or
// SKILL.md files: they are rejected as malformed. This keeps the tree easy to
// audit. (os.Root would still contain an in-root symlink created by a race.)
// The root path itself may be a symlink; it is resolved once per operation.
//
// # Concurrency
//
// The struct is immutable after construction and holds no open handles or
// caches, so it is safe for concurrent use without locks. Each operation opens
// its own os.Root and file handles and closes them before returning; the
// operating system arbitrates concurrent reads. *slog.Logger is itself safe
// for concurrent use. Concurrent writes to the tree by other processes are
// not coordinated: a reader may observe a skill directory appearing or
// disappearing mid-List, which is handled as "not there".
type FileSystemSkillRegistry struct {
	rootDir string
	logger  *slog.Logger
}

// Option configures a FileSystemSkillRegistry.
type Option func(*FileSystemSkillRegistry)

// WithLogger sets the logger used to report skipped skills.
// The default is slog.Default().
func WithLogger(l *slog.Logger) Option {
	return func(r *FileSystemSkillRegistry) {
		if l != nil {
			r.logger = l
		}
	}
}

// NewFileSystemSkillRegistry returns a registry rooted at rootDir.
//
// rootDir is made absolute and must be an existing, readable directory;
// otherwise an error wrapping ErrInvalidRegistryRoot is returned. Validating
// eagerly turns a misconfiguration into a startup failure instead of a
// runtime error on the first request.
func NewFileSystemSkillRegistry(rootDir string, opts ...Option) (*FileSystemSkillRegistry, error) {
	if strings.TrimSpace(rootDir) == "" {
		return nil, fmt.Errorf("%w: path is empty", ErrInvalidRegistryRoot)
	}
	abs, err := filepath.Abs(rootDir)
	if err != nil {
		return nil, fmt.Errorf("%w: resolve %q: %w", ErrInvalidRegistryRoot, rootDir, err)
	}
	if err := checkReadableDir(abs); err != nil {
		return nil, err
	}

	r := &FileSystemSkillRegistry{rootDir: abs, logger: slog.Default()}
	for _, opt := range opts {
		opt(r)
	}
	return r, nil
}

// checkReadableDir verifies that dir exists, is a directory, and that its
// entries can be listed.
func checkReadableDir(dir string) error {
	root, err := os.OpenRoot(dir) // fails if missing or not a directory
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidRegistryRoot, err)
	}
	defer root.Close()

	f, err := root.Open(".")
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidRegistryRoot, err)
	}
	defer f.Close()

	if _, err := f.ReadDir(1); err != nil && !errors.Is(err, io.EOF) {
		return fmt.Errorf("%w: %w", ErrInvalidRegistryRoot, err)
	}
	return nil
}

// Get implements SkillRegistry.
func (r *FileSystemSkillRegistry) Get(ctx context.Context, name string) (*Skill, error) {
	s, _, err := r.getDocument(ctx, name)
	if err != nil {
		return nil, fmt.Errorf("get skill: %w", err)
	}
	return &s, nil
}

// GetDocument returns the named skill's metadata together with its
// instructions: the Markdown body of SKILL.md after the frontmatter, trimmed
// of surrounding whitespace. Both come from a single read of the file, so
// they are always consistent with each other.
//
// It is deliberately not part of SkillRegistry. List, Search and the HTTP
// API only need metadata, and keeping instruction bodies out of them
// implements "progressive disclosure": the full text is loaded only once a
// skill has been chosen. Consumers that need it, such as the agent
// orchestrator, declare their own interface.
//
// Errors match those of Get, so a skill whose metadata is invalid can never
// have its instructions loaded.
func (r *FileSystemSkillRegistry) GetDocument(ctx context.Context, name string) (*Document, error) {
	s, body, err := r.getDocument(ctx, name)
	if err != nil {
		return nil, fmt.Errorf("get skill document: %w", err)
	}
	return &Document{Skill: s, Instructions: body}, nil
}

// getDocument validates name and loads one skill's metadata and body.
func (r *FileSystemSkillRegistry) getDocument(ctx context.Context, name string) (Skill, string, error) {
	if err := ctx.Err(); err != nil {
		return Skill{}, "", err
	}
	if err := ValidateName(name); err != nil {
		return Skill{}, "", err
	}

	root, err := r.openRoot()
	if err != nil {
		return Skill{}, "", fmt.Errorf("%q: %w", name, err)
	}
	defer root.Close()

	s, body, err := r.loadDocument(ctx, root, name)
	if err != nil {
		return Skill{}, "", fmt.Errorf("%q: %w", name, err)
	}
	return s, body, nil
}

// List implements SkillRegistry. See the type documentation for how
// malformed skill directories are handled.
func (r *FileSystemSkillRegistry) List(ctx context.Context) ([]Skill, error) {
	skills, err := r.list(ctx)
	if err != nil {
		return nil, fmt.Errorf("list skills: %w", err)
	}
	return skills, nil
}

// Search implements SkillRegistry. It loads the registry once (a single
// List pass, each SKILL.md read once) and filters in memory.
func (r *FileSystemSkillRegistry) Search(ctx context.Context, query string) ([]Skill, error) {
	skills, err := r.list(ctx)
	if err != nil {
		return nil, fmt.Errorf("search skills: %w", err)
	}

	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		return skills, nil
	}

	matches := make([]Skill, 0, len(skills))
	for _, s := range skills {
		if matchesQuery(s, q) {
			matches = append(matches, s)
		}
	}
	return matches, nil
}

// matchesQuery reports whether lowerQuery (already lower-cased) is a
// substring of the skill's name, description or any of its tags.
func matchesQuery(s Skill, lowerQuery string) bool {
	if strings.Contains(strings.ToLower(s.Name), lowerQuery) ||
		strings.Contains(strings.ToLower(s.Description), lowerQuery) {
		return true
	}
	for _, tag := range s.Tags {
		if strings.Contains(strings.ToLower(tag), lowerQuery) {
			return true
		}
	}
	return false
}

func (r *FileSystemSkillRegistry) list(ctx context.Context) ([]Skill, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	root, err := r.openRoot()
	if err != nil {
		return nil, err
	}
	defer root.Close()

	entries, err := readRootDir(root)
	if err != nil {
		return nil, err
	}

	skills := make([]Skill, 0, len(entries))
	for _, entry := range entries {
		// Check per entry: a large registry is the main place where a
		// cancelled request would otherwise keep doing work.
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !isCandidate(entry) {
			continue
		}

		name := entry.Name()
		if err := ValidateName(name); err != nil {
			r.logger.WarnContext(ctx, "skipping skill directory with invalid name",
				"dir", name, "error", err)
			continue
		}

		s, _, err := r.loadDocument(ctx, root, name)
		switch {
		case err == nil:
			skills = append(skills, s)
		case errors.Is(err, ErrSkillNotFound):
			// Removed between ReadDir and Lstat; treat as absent.
			continue
		case errors.Is(err, ErrMalformedSkill):
			r.logger.WarnContext(ctx, "skipping malformed skill",
				"skill", name, "error", err)
		default:
			return nil, fmt.Errorf("load %q: %w", name, err)
		}
	}
	// ReadDir returns entries sorted by filename and a skill's name must
	// equal its directory name, so skills is already ordered by name.
	return skills, nil
}

// isCandidate reports whether a root entry could be a skill. Symlinks are
// passed through so that loadDocument reports them as malformed rather than
// ignoring them silently.
func isCandidate(entry fs.DirEntry) bool {
	if strings.HasPrefix(entry.Name(), ".") {
		return false
	}
	return entry.IsDir() || entry.Type()&fs.ModeSymlink != 0
}

func (r *FileSystemSkillRegistry) openRoot() (*os.Root, error) {
	root, err := os.OpenRoot(r.rootDir)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidRegistryRoot, err)
	}
	return root, nil
}

func readRootDir(root *os.Root) ([]fs.DirEntry, error) {
	dir, err := root.Open(".")
	if err != nil {
		return nil, fmt.Errorf("open registry root: %w", err)
	}
	defer dir.Close()

	entries, err := dir.ReadDir(-1)
	if err != nil {
		return nil, fmt.Errorf("read registry root: %w", err)
	}
	// (*os.File).ReadDir does not sort; sort for deterministic output.
	slices.SortFunc(entries, func(a, b fs.DirEntry) int {
		return strings.Compare(a.Name(), b.Name())
	})
	return entries, nil
}

// loadDocument loads and validates the skill stored in directory name and
// returns its metadata and Markdown body. name must already have passed
// ValidateName.
func (r *FileSystemSkillRegistry) loadDocument(ctx context.Context, root *os.Root, name string) (Skill, string, error) {
	if err := ctx.Err(); err != nil {
		return Skill{}, "", err
	}

	info, err := root.Lstat(name)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return Skill{}, "", ErrSkillNotFound
	case err != nil:
		return Skill{}, "", fmt.Errorf("stat skill directory: %w", err)
	case info.Mode()&fs.ModeSymlink != 0:
		return Skill{}, "", fmt.Errorf("%w: skill directory is a symlink; symlinks are not followed", ErrMalformedSkill)
	case !info.IsDir():
		// A stray regular file at the root is not a skill.
		return Skill{}, "", ErrSkillNotFound
	}

	data, err := readSkillFile(ctx, root, filepath.Join(name, SkillFileName))
	if err != nil {
		return Skill{}, "", err
	}

	s, body, err := parseSkill(data)
	if err != nil {
		return Skill{}, "", err
	}
	if s.Name != name {
		return Skill{}, "", fmt.Errorf("%w: %w: frontmatter name %q does not match directory %q",
			ErrMalformedSkill, ErrInvalidMetadata, s.Name, name)
	}
	s.Path = filepath.Join(r.rootDir, name)
	return s, body, nil
}

// readSkillFile reads a SKILL.md through root, refusing symlinks, non-regular
// files and files larger than maxSkillFileSize.
//
// The file is opened, read and closed within this call (like os.ReadFile,
// plus a size cap). No handle outlives the request.
func readSkillFile(ctx context.Context, root *os.Root, rel string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	info, err := root.Lstat(rel)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return nil, fmt.Errorf("%w: %w", ErrMalformedSkill, ErrMissingSkillFile)
	case err != nil:
		return nil, fmt.Errorf("stat %s: %w", SkillFileName, err)
	case info.Mode()&fs.ModeSymlink != 0:
		return nil, fmt.Errorf("%w: %s is a symlink; symlinks are not followed", ErrMalformedSkill, SkillFileName)
	case !info.Mode().IsRegular():
		return nil, fmt.Errorf("%w: %s is not a regular file", ErrMalformedSkill, SkillFileName)
	case info.Size() > maxSkillFileSize:
		return nil, fmt.Errorf("%w: %s exceeds %d bytes", ErrMalformedSkill, SkillFileName, maxSkillFileSize)
	}

	f, err := root.Open(rel)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", SkillFileName, err)
	}
	defer f.Close()

	// The size check above can race with a writer, so cap the read too.
	data, err := io.ReadAll(io.LimitReader(f, maxSkillFileSize+1))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", SkillFileName, err)
	}
	if len(data) > maxSkillFileSize {
		return nil, fmt.Errorf("%w: %s exceeds %d bytes", ErrMalformedSkill, SkillFileName, maxSkillFileSize)
	}
	return data, nil
}

// frontmatter is the on-disk YAML schema of a SKILL.md header. It is kept
// separate from Skill so the domain model carries no storage-format tags.
// Unknown keys are ignored, so authors may add fields (e.g. license) without
// breaking older readers.
type frontmatter struct {
	Name          string   `yaml:"name"`
	Description   string   `yaml:"description"`
	Version       string   `yaml:"version"`
	Tags          []string `yaml:"tags"`
	RequiredTools []string `yaml:"required_tools"`
}

// parseSkill extracts, decodes and validates the frontmatter of a SKILL.md
// and returns it together with the trimmed Markdown body.
// Every error it returns wraps both ErrMalformedSkill and ErrInvalidMetadata.
func parseSkill(data []byte) (Skill, string, error) {
	raw, body, err := splitFrontmatter(data)
	if err != nil {
		return Skill{}, "", invalidMetadata(err)
	}

	var fm frontmatter
	if err := yaml.Unmarshal(raw, &fm); err != nil {
		return Skill{}, "", invalidMetadata(fmt.Errorf("parse YAML: %w", err))
	}

	s := Skill{
		Name:          strings.TrimSpace(fm.Name),
		Description:   strings.TrimSpace(fm.Description),
		Version:       strings.TrimSpace(fm.Version),
		Tags:          nonNil(fm.Tags),
		RequiredTools: nonNil(fm.RequiredTools),
	}
	if err := validateMetadata(s); err != nil {
		return Skill{}, "", invalidMetadata(err)
	}
	return s, strings.TrimSpace(string(body)), nil
}

func invalidMetadata(err error) error {
	return fmt.Errorf("%w: %w: %w", ErrMalformedSkill, ErrInvalidMetadata, err)
}

// splitFrontmatter returns the YAML between a leading "---" line and the
// next "---" line, and the body that follows it. It tolerates a UTF-8 BOM,
// CRLF line endings and trailing whitespace on the delimiter lines (files
// edited on Windows).
func splitFrontmatter(data []byte) (yamlBlock, body []byte, err error) {
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))

	first, rest, found := bytes.Cut(data, []byte("\n"))
	if !found || !isDelimiter(first) {
		return nil, nil, errors.New("file must start with a '---' frontmatter line")
	}

	for len(rest) > 0 {
		var line []byte
		line, rest, _ = bytes.Cut(rest, []byte("\n"))
		if isDelimiter(line) {
			if len(bytes.TrimSpace(yamlBlock)) == 0 {
				return nil, nil, errors.New("frontmatter is empty")
			}
			return yamlBlock, rest, nil
		}
		yamlBlock = append(yamlBlock, line...)
		yamlBlock = append(yamlBlock, '\n')
	}
	return nil, nil, errors.New("frontmatter is not terminated by a '---' line")
}

func isDelimiter(line []byte) bool {
	return string(bytes.TrimRight(line, " \t\r")) == frontmatterDelimiter
}

func validateMetadata(s Skill) error {
	if err := ValidateName(s.Name); err != nil {
		return err
	}
	if s.Description == "" {
		return errors.New("description is required")
	}
	if s.Version == "" {
		return errors.New("version is required")
	}
	for i, tag := range s.Tags {
		if strings.TrimSpace(tag) == "" {
			return fmt.Errorf("tags[%d] is empty", i)
		}
	}
	for i, tool := range s.RequiredTools {
		if strings.TrimSpace(tool) == "" {
			return fmt.Errorf("required_tools[%d] is empty", i)
		}
	}
	return nil
}

// nonNil returns s, or an empty slice if s is nil, so JSON encodes [] rather
// than null for skills without tags or tools.
func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}
