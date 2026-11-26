package skill

import (
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// --- fixtures ---------------------------------------------------------------

const paymentAnalysisMD = `---
name: payment-analysis
description: Analyze payment transactions and identify failures.
version: 1.0.0
tags:
  - payments
  - analytics
required_tools:
  - payment_search
  - payment_details
---

# Payment Analysis

Use this skill to analyze payment transactions.
`

const refundProcessingMD = `---
name: refund-processing
description: Process customer refund requests end to end.
version: 2.1.0
tags:
  - payments
  - Customer-Support
required_tools:
  - refund_create
---

# Refund Processing
`

const fraudReviewMD = `---
name: fraud-review
description: Review suspicious ACCOUNT activity.
version: 0.3.0
tags:
  - risk
---
`

// writeFile creates root/rel (and parent dirs) with the given content.
func writeFile(t *testing.T, root, rel, content string) {
	t.Helper()
	p := filepath.Join(root, rel)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeSkill(t *testing.T, root, dir, content string) {
	t.Helper()
	writeFile(t, root, filepath.Join(dir, SkillFileName), content)
}

// newTestRegistry builds a registry whose warnings go to the returned buffer.
func newTestRegistry(t *testing.T, root string) (*FileSystemSkillRegistry, *bytes.Buffer) {
	t.Helper()
	var logs bytes.Buffer
	r, err := NewFileSystemSkillRegistry(root, WithLogger(slog.New(slog.NewTextHandler(&logs, nil))))
	if err != nil {
		t.Fatalf("NewFileSystemSkillRegistry(%q): %v", root, err)
	}
	return r, &logs
}

// standardRegistry contains three valid skills.
func standardRegistry(t *testing.T) (*FileSystemSkillRegistry, string) {
	t.Helper()
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	writeSkill(t, root, "refund-processing", refundProcessingMD)
	writeSkill(t, root, "fraud-review", fraudReviewMD)
	r, _ := newTestRegistry(t, root)
	return r, root
}

func names(skills []Skill) []string {
	out := make([]string, 0, len(skills))
	for _, s := range skills {
		out = append(out, s.Name)
	}
	return out
}

// symlinkOrSkip creates a symlink, skipping the test where that is not
// permitted (e.g. Windows without developer mode).
func symlinkOrSkip(t *testing.T, target, link string) {
	t.Helper()
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks not supported here: %v", err)
	}
}

// skipIfPermissionsIgnored skips tests that rely on chmod 000 denying access.
func skipIfPermissionsIgnored(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permissions not enforced on Windows")
	}
	if os.Geteuid() == 0 {
		t.Skip("running as root bypasses permission checks")
	}
}

// --- constructor ------------------------------------------------------------

func TestNewFileSystemSkillRegistry_InvalidRoot(t *testing.T) {
	base := t.TempDir()
	file := filepath.Join(base, "not-a-dir")
	writeFile(t, base, "not-a-dir", "x")

	tests := []struct {
		name string
		root string
	}{
		{"empty path", ""},
		{"whitespace path", "   "},
		{"does not exist", filepath.Join(base, "missing")},
		{"is a regular file", file},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := NewFileSystemSkillRegistry(tt.root)
			if !errors.Is(err, ErrInvalidRegistryRoot) {
				t.Fatalf("err = %v, want ErrInvalidRegistryRoot", err)
			}
			if r != nil {
				t.Fatalf("registry = %v, want nil", r)
			}
		})
	}
}

func TestNewFileSystemSkillRegistry_UnreadableRoot(t *testing.T) {
	skipIfPermissionsIgnored(t)
	root := filepath.Join(t.TempDir(), "locked")
	if err := os.Mkdir(root, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(root, 0o755) })

	_, err := NewFileSystemSkillRegistry(root)
	if !errors.Is(err, ErrInvalidRegistryRoot) {
		t.Fatalf("err = %v, want ErrInvalidRegistryRoot", err)
	}
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("err = %v, want underlying fs.ErrPermission in chain", err)
	}
}

func TestNewFileSystemSkillRegistry_RelativeRootIsMadeAbsolute(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	t.Chdir(root)

	r, err := NewFileSystemSkillRegistry(".", WithLogger(slog.New(slog.NewTextHandler(io.Discard, nil))))
	if err != nil {
		t.Fatal(err)
	}
	s, err := r.Get(context.Background(), "payment-analysis")
	if err != nil {
		t.Fatal(err)
	}
	if !filepath.IsAbs(s.Path) {
		t.Fatalf("Path = %q, want absolute", s.Path)
	}
}

// --- Get --------------------------------------------------------------------

func TestGet_ExistingSkill(t *testing.T) {
	r, root := standardRegistry(t)

	got, err := r.Get(context.Background(), "payment-analysis")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	want := &Skill{
		Name:          "payment-analysis",
		Description:   "Analyze payment transactions and identify failures.",
		Version:       "1.0.0",
		Tags:          []string{"payments", "analytics"},
		RequiredTools: []string{"payment_search", "payment_details"},
		Path:          filepath.Join(root, "payment-analysis"),
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Get =\n %#v\nwant\n %#v", got, want)
	}
}

func TestGet_Errors(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	writeSkill(t, root, "bad-yaml", "---\nname: bad-yaml\ndescription: [unclosed\n---\n")
	writeSkill(t, root, "no-frontmatter", "# Just markdown\n")
	writeSkill(t, root, "unterminated", "---\nname: unterminated\ndescription: x\nversion: 1\n")
	writeSkill(t, root, "empty-frontmatter", "---\n---\nbody\n")
	writeSkill(t, root, "no-description", "---\nname: no-description\nversion: 1.0.0\n---\n")
	writeSkill(t, root, "no-version", "---\nname: no-version\ndescription: d\n---\n")
	writeSkill(t, root, "empty-tag", "---\nname: empty-tag\ndescription: d\nversion: 1\ntags: ['ok', '']\n---\n")
	writeSkill(t, root, "name-mismatch", paymentAnalysisMD) // frontmatter says payment-analysis
	writeSkill(t, root, "oversized", "---\nname: oversized\ndescription: d\nversion: 1\n---\n"+
		strings.Repeat("x", maxSkillFileSize))
	if err := os.Mkdir(filepath.Join(root, "missing-file"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "file-is-dir", SkillFileName), 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, root, "stray-file", "not a directory")

	r, _ := newTestRegistry(t, root)

	tests := []struct {
		name     string
		skill    string
		wantErrs []error // every one must match via errors.Is
	}{
		{"nonexistent skill", "does-not-exist", []error{ErrSkillNotFound}},
		{"regular file at root", "stray-file", []error{ErrSkillNotFound}},
		{"missing SKILL.md", "missing-file", []error{ErrMalformedSkill, ErrMissingSkillFile}},
		{"SKILL.md is a directory", "file-is-dir", []error{ErrMalformedSkill}},
		{"invalid YAML", "bad-yaml", []error{ErrMalformedSkill, ErrInvalidMetadata}},
		{"no frontmatter", "no-frontmatter", []error{ErrMalformedSkill, ErrInvalidMetadata}},
		{"unterminated frontmatter", "unterminated", []error{ErrInvalidMetadata}},
		{"empty frontmatter", "empty-frontmatter", []error{ErrInvalidMetadata}},
		{"missing description", "no-description", []error{ErrInvalidMetadata}},
		{"missing version", "no-version", []error{ErrInvalidMetadata}},
		{"empty tag", "empty-tag", []error{ErrInvalidMetadata}},
		{"name differs from directory", "name-mismatch", []error{ErrInvalidMetadata}},
		{"oversized SKILL.md", "oversized", []error{ErrMalformedSkill}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := r.Get(context.Background(), tt.skill)
			if got != nil {
				t.Fatalf("Get returned skill %+v, want nil", got)
			}
			for _, want := range tt.wantErrs {
				if !errors.Is(err, want) {
					t.Fatalf("err = %v, want errors.Is(err, %v)", err, want)
				}
			}
		})
	}
}

func TestGet_InvalidName(t *testing.T) {
	r, _ := standardRegistry(t)

	tests := []struct {
		name  string
		input string
	}{
		{"empty", ""},
		{"uppercase", "Payment-Analysis"},
		{"space", "payment analysis"},
		{"underscore", "payment_analysis"},
		{"leading hyphen", "-payment"},
		{"trailing hyphen", "payment-"},
		{"double hyphen", "payment--analysis"},
		{"dot", "."},
		{"dot dot", ".."},
		{"hidden", ".git"},
		{"too long", strings.Repeat("a", MaxNameLength+1)},
		{"NUL byte", "payment\x00analysis"},
		{"non-ASCII", "ödeme"},
		{"surrounding whitespace", " payment-analysis "},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := r.Get(context.Background(), tt.input)
			if !errors.Is(err, ErrInvalidSkillName) {
				t.Fatalf("err = %v, want ErrInvalidSkillName", err)
			}
			if errors.Is(err, ErrSkillNotFound) {
				t.Fatalf("invalid name must not be reported as not found: %v", err)
			}
			if got != nil {
				t.Fatalf("got %+v, want nil", got)
			}
		})
	}
}

func TestGet_MaxLengthNameIsValid(t *testing.T) {
	name := strings.Repeat("a", MaxNameLength)
	root := t.TempDir()
	writeSkill(t, root, name, "---\nname: "+name+"\ndescription: d\nversion: 1\n---\n")
	r, _ := newTestRegistry(t, root)

	if _, err := r.Get(context.Background(), name); err != nil {
		t.Fatalf("Get(64-char name): %v", err)
	}
}

func TestGet_PathTraversal(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "skills")
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	// A "skill" outside the root that an attacker would like to reach.
	writeSkill(t, base, "secret", "---\nname: secret\ndescription: leaked\nversion: 1\n---\n")
	r, _ := newTestRegistry(t, root)

	attempts := []string{
		"../../etc/passwd",
		"../secret",
		"..",
		"payment-analysis/../../secret",
		`..\secret`,
		"/etc/passwd",
		`C:\Windows\System32`,
		"%2e%2e%2fsecret",
		"payment-analysis/SKILL.md",
	}
	for _, name := range attempts {
		t.Run(name, func(t *testing.T) {
			got, err := r.Get(context.Background(), name)
			if !errors.Is(err, ErrInvalidSkillName) {
				t.Fatalf("err = %v, want ErrInvalidSkillName", err)
			}
			if got != nil {
				t.Fatalf("traversal returned a skill: %+v", got)
			}
		})
	}
}

func TestGet_SymlinkedSkillDirIsRejected(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "skills")
	if err := os.Mkdir(root, 0o755); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(base, "outside")
	writeSkill(t, outside, "escape", "---\nname: escape\ndescription: leaked\nversion: 1\n---\n")
	symlinkOrSkip(t, filepath.Join(outside, "escape"), filepath.Join(root, "escape"))
	r, _ := newTestRegistry(t, root)

	got, err := r.Get(context.Background(), "escape")
	if !errors.Is(err, ErrMalformedSkill) {
		t.Fatalf("err = %v, want ErrMalformedSkill", err)
	}
	if got != nil {
		t.Fatalf("symlink escape returned a skill: %+v", got)
	}
}

func TestGet_SymlinkedSkillFileIsRejected(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "skills")
	writeFile(t, base, "secret.md", "---\nname: escape\ndescription: leaked\nversion: 1\n---\n")
	if err := os.MkdirAll(filepath.Join(root, "escape"), 0o755); err != nil {
		t.Fatal(err)
	}
	symlinkOrSkip(t, filepath.Join(base, "secret.md"), filepath.Join(root, "escape", SkillFileName))
	r, _ := newTestRegistry(t, root)

	_, err := r.Get(context.Background(), "escape")
	if !errors.Is(err, ErrMalformedSkill) {
		t.Fatalf("err = %v, want ErrMalformedSkill", err)
	}
}

func TestGet_UnreadableSkillFileIsNotMalformed(t *testing.T) {
	skipIfPermissionsIgnored(t)
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	p := filepath.Join(root, "payment-analysis", SkillFileName)
	if err := os.Chmod(p, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(p, 0o644) })
	r, _ := newTestRegistry(t, root)

	_, err := r.Get(context.Background(), "payment-analysis")
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("err = %v, want fs.ErrPermission", err)
	}
	if errors.Is(err, ErrMalformedSkill) || errors.Is(err, ErrSkillNotFound) {
		t.Fatalf("permission error misclassified: %v", err)
	}
}

func TestGet_WindowsLineEndingsAndBOM(t *testing.T) {
	root := t.TempDir()
	content := "\xef\xbb\xbf" + strings.ReplaceAll(paymentAnalysisMD, "\n", "\r\n")
	writeSkill(t, root, "payment-analysis", content)
	r, _ := newTestRegistry(t, root)

	got, err := r.Get(context.Background(), "payment-analysis")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if got.Description != "Analyze payment transactions and identify failures." {
		t.Fatalf("Description = %q", got.Description)
	}
	if !reflect.DeepEqual(got.Tags, []string{"payments", "analytics"}) {
		t.Fatalf("Tags = %q", got.Tags)
	}
}

func TestGet_OptionalListsDefaultToEmpty(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "minimal", "---\nname: minimal\ndescription: d\nversion: 1.0.0\n---\n")
	r, _ := newTestRegistry(t, root)

	got, err := r.Get(context.Background(), "minimal")
	if err != nil {
		t.Fatal(err)
	}
	if got.Tags == nil || got.RequiredTools == nil {
		t.Fatalf("Tags=%#v RequiredTools=%#v, want non-nil empty slices", got.Tags, got.RequiredTools)
	}
}

// --- List -------------------------------------------------------------------

func TestList_MultipleValidSkills(t *testing.T) {
	r, root := standardRegistry(t)

	got, err := r.List(context.Background())
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	wantNames := []string{"fraud-review", "payment-analysis", "refund-processing"}
	if !reflect.DeepEqual(names(got), wantNames) {
		t.Fatalf("names = %v, want %v (sorted)", names(got), wantNames)
	}
	for _, s := range got {
		if s.Path != filepath.Join(root, s.Name) {
			t.Errorf("%s: Path = %q", s.Name, s.Path)
		}
	}
}

func TestList_EmptyRegistry(t *testing.T) {
	r, _ := newTestRegistry(t, t.TempDir())

	got, err := r.List(context.Background())
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if got == nil || len(got) != 0 {
		t.Fatalf("List = %#v, want empty non-nil slice", got)
	}
}

func TestList_SkipsMalformedAndIgnoresNonSkills(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	writeSkill(t, root, "refund-processing", refundProcessingMD)
	// Skipped with a warning:
	writeSkill(t, root, "bad-yaml", "---\nname: [\n---\n")
	writeSkill(t, root, "Bad_Name", fraudReviewMD)
	writeSkill(t, root, "wrong-name", paymentAnalysisMD)
	if err := os.Mkdir(filepath.Join(root, "empty-dir"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Ignored silently:
	writeFile(t, root, "README.md", "# skills")
	writeSkill(t, root, ".hidden", paymentAnalysisMD)

	r, logs := newTestRegistry(t, root)
	got, err := r.List(context.Background())
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if want := []string{"payment-analysis", "refund-processing"}; !reflect.DeepEqual(names(got), want) {
		t.Fatalf("names = %v, want %v", names(got), want)
	}

	logText := logs.String()
	for _, dir := range []string{"bad-yaml", "Bad_Name", "wrong-name", "empty-dir"} {
		if !strings.Contains(logText, dir) {
			t.Errorf("expected a warning mentioning %q, logs:\n%s", dir, logText)
		}
	}
	for _, ignored := range []string{"README.md", ".hidden"} {
		if strings.Contains(logText, ignored) {
			t.Errorf("%q should be ignored silently, logs:\n%s", ignored, logText)
		}
	}
	if n := strings.Count(logText, "level=WARN"); n != 4 {
		t.Errorf("warnings = %d, want 4; logs:\n%s", n, logText)
	}
}

func TestList_SkipsSymlinkedSkillDir(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "skills")
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	writeSkill(t, base, "escape", "---\nname: escape\ndescription: leaked\nversion: 1\n---\n")
	symlinkOrSkip(t, filepath.Join(base, "escape"), filepath.Join(root, "escape"))
	r, logs := newTestRegistry(t, root)

	got, err := r.List(context.Background())
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if want := []string{"payment-analysis"}; !reflect.DeepEqual(names(got), want) {
		t.Fatalf("names = %v, want %v", names(got), want)
	}
	if !strings.Contains(logs.String(), "symlink") {
		t.Fatalf("expected symlink warning, logs:\n%s", logs.String())
	}
}

func TestList_UnexpectedFilesystemErrorFailsWholeList(t *testing.T) {
	skipIfPermissionsIgnored(t)
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	writeSkill(t, root, "refund-processing", refundProcessingMD)
	locked := filepath.Join(root, "refund-processing")
	if err := os.Chmod(locked, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })
	r, _ := newTestRegistry(t, root)

	got, err := r.List(context.Background())
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("err = %v, want fs.ErrPermission", err)
	}
	if errors.Is(err, ErrMalformedSkill) {
		t.Fatalf("permission error must not be treated as malformed: %v", err)
	}
	if got != nil {
		t.Fatalf("got %v, want nil on failure", names(got))
	}
}

func TestList_RootRemovedAfterConstruction(t *testing.T) {
	root := filepath.Join(t.TempDir(), "skills")
	writeSkill(t, root, "payment-analysis", paymentAnalysisMD)
	r, _ := newTestRegistry(t, root)
	if err := os.RemoveAll(root); err != nil {
		t.Fatal(err)
	}

	_, err := r.List(context.Background())
	if !errors.Is(err, ErrInvalidRegistryRoot) {
		t.Fatalf("err = %v, want ErrInvalidRegistryRoot", err)
	}
}

// --- Search -----------------------------------------------------------------

func TestSearch(t *testing.T) {
	r, _ := standardRegistry(t)
	all := []string{"fraud-review", "payment-analysis", "refund-processing"}

	tests := []struct {
		name  string
		query string
		want  []string
	}{
		{"by exact name", "payment-analysis", []string{"payment-analysis"}},
		{"by partial name", "refund", []string{"refund-processing"}},
		{"by description", "identify failures", []string{"payment-analysis"}},
		{"by tag", "analytics", []string{"payment-analysis"}},
		{"by tag shared by several", "payments", []string{"payment-analysis", "refund-processing"}},
		{"case-insensitive query", "PAYMENT-ANALYSIS", []string{"payment-analysis"}},
		{"case-insensitive description", "account activity", []string{"fraud-review"}},
		{"case-insensitive tag", "customer-support", []string{"refund-processing"}},
		{"surrounding whitespace trimmed", "  risk  ", []string{"fraud-review"}},
		{"empty query returns all", "", all},
		{"whitespace query returns all", " \t ", all},
		{"no match", "kubernetes", []string{}},
		{"does not match version", "2.1.0", []string{}},
		{"does not match required tools", "refund_create", []string{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := r.Search(context.Background(), tt.query)
			if err != nil {
				t.Fatalf("Search(%q): %v", tt.query, err)
			}
			if got == nil {
				t.Fatalf("Search(%q) returned nil slice", tt.query)
			}
			if !reflect.DeepEqual(names(got), tt.want) {
				t.Fatalf("Search(%q) = %v, want %v", tt.query, names(got), tt.want)
			}
		})
	}
}

func TestSearch_ReturnsFullSkills(t *testing.T) {
	r, _ := standardRegistry(t)
	got, err := r.Search(context.Background(), "analytics")
	if err != nil {
		t.Fatal(err)
	}
	want, err := r.Get(context.Background(), "payment-analysis")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || !reflect.DeepEqual(got[0], *want) {
		t.Fatalf("Search = %+v, want [%+v]", got, *want)
	}
}

// --- context ----------------------------------------------------------------

func TestContextErrors(t *testing.T) {
	r, _ := standardRegistry(t)

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	expired, cancel2 := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel2()

	ops := map[string]func(context.Context) error{
		"Get": func(ctx context.Context) error {
			s, err := r.Get(ctx, "payment-analysis")
			if s != nil {
				t.Errorf("Get returned %+v with done context", s)
			}
			return err
		},
		"Get invalid name": func(ctx context.Context) error {
			_, err := r.Get(ctx, "../x") // context is checked before validation
			return err
		},
		"List": func(ctx context.Context) error {
			s, err := r.List(ctx)
			if s != nil {
				t.Errorf("List returned %v with done context", names(s))
			}
			return err
		},
		"Search": func(ctx context.Context) error {
			_, err := r.Search(ctx, "payments")
			return err
		},
	}
	ctxs := []struct {
		name string
		ctx  context.Context
		want error
	}{
		{"cancelled", cancelled, context.Canceled},
		{"deadline exceeded", expired, context.DeadlineExceeded},
	}
	for opName, op := range ops {
		for _, c := range ctxs {
			t.Run(opName+"/"+c.name, func(t *testing.T) {
				if err := op(c.ctx); !errors.Is(err, c.want) {
					t.Fatalf("err = %v, want %v", err, c.want)
				}
			})
		}
	}
}

// --- concurrency ------------------------------------------------------------

func TestConcurrentReads(t *testing.T) {
	r, _ := standardRegistry(t)
	ctx := context.Background()
	want, err := r.Get(ctx, "payment-analysis")
	if err != nil {
		t.Fatal(err)
	}

	const goroutines = 64
	var wg sync.WaitGroup
	errs := make(chan error, goroutines)
	for i := range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			switch i % 3 {
			case 0:
				got, err := r.Get(ctx, "payment-analysis")
				if err != nil {
					errs <- err
					return
				}
				if !reflect.DeepEqual(got, want) {
					errs <- errors.New("Get returned inconsistent skill")
				}
			case 1:
				got, err := r.List(ctx)
				if err != nil {
					errs <- err
					return
				}
				if len(got) != 3 {
					errs <- errors.New("List returned wrong count")
				}
			default:
				if _, err := r.Get(ctx, "missing-skill"); !errors.Is(err, ErrSkillNotFound) {
					errs <- err
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

// --- frontmatter parsing ----------------------------------------------------

func TestSplitFrontmatter(t *testing.T) {
	tests := []struct {
		name     string
		in       string
		wantYAML string
		wantBody string
		wantErr  bool
	}{
		{"basic", "---\na: 1\n---\nbody", "a: 1\n", "body", false},
		{"trailing spaces on delimiters", "---  \na: 1\n--- \t\nbody", "a: 1\n", "body", false},
		{"CRLF", "---\r\na: 1\r\n---\r\nbody", "a: 1\r\n", "body", false},
		{"no trailing newline after close", "---\na: 1\n---", "a: 1\n", "", false},
		{"body may contain ---", "---\na: 1\n---\nx\n---\n", "a: 1\n", "x\n---\n", false},
		{"no opening", "a: 1\n---\n", "", "", true},
		{"opening not on first line", "\n---\na: 1\n---\n", "", "", true},
		{"no closing", "---\na: 1\n", "", "", true},
		{"empty block", "---\n\n---\n", "", "", true},
		{"empty file", "", "", "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotYAML, gotBody, err := splitFrontmatter([]byte(tt.in))
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, wantErr %v", err, tt.wantErr)
			}
			if string(gotYAML) != tt.wantYAML || string(gotBody) != tt.wantBody {
				t.Fatalf("got (%q, %q), want (%q, %q)", gotYAML, gotBody, tt.wantYAML, tt.wantBody)
			}
		})
	}
}

// --- GetDocument -------------------------------------------------------------

func TestGetDocument(t *testing.T) {
	r, _ := standardRegistry(t)
	ctx := context.Background()

	doc, err := r.GetDocument(ctx, "payment-analysis")
	if err != nil {
		t.Fatalf("GetDocument: %v", err)
	}
	want := "# Payment Analysis\n\nUse this skill to analyze payment transactions."
	if doc.Instructions != want {
		t.Fatalf("Instructions = %q, want %q", doc.Instructions, want)
	}
	meta, err := r.Get(ctx, "payment-analysis")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(doc.Skill, *meta) {
		t.Fatalf("Skill = %+v, want same metadata as Get %+v", doc.Skill, *meta)
	}
}

func TestGetDocument_CRLFBodyIsTrimmed(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "payment-analysis", strings.ReplaceAll(paymentAnalysisMD, "\n", "\r\n"))
	r, _ := newTestRegistry(t, root)

	doc, err := r.GetDocument(context.Background(), "payment-analysis")
	if err != nil {
		t.Fatal(err)
	}
	got := doc.Instructions
	if !strings.HasPrefix(got, "# Payment Analysis") || strings.HasSuffix(got, "\r") || strings.HasSuffix(got, "\n") {
		t.Fatalf("Instructions = %q, want trimmed body", got)
	}
}

func TestGetDocument_EmptyBody(t *testing.T) {
	r, _ := standardRegistry(t) // fraud-review has frontmatter only

	doc, err := r.GetDocument(context.Background(), "fraud-review")
	if err != nil {
		t.Fatalf("GetDocument: %v", err)
	}
	if doc.Instructions != "" {
		t.Fatalf("Instructions = %q, want empty", doc.Instructions)
	}
}

func TestGetDocument_Errors(t *testing.T) {
	root := t.TempDir()
	writeSkill(t, root, "bad-yaml", "---\nname: [\n---\nInstructions that must never be returned.\n")
	r, _ := newTestRegistry(t, root)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	tests := []struct {
		name    string
		ctx     context.Context
		skill   string
		wantErr error
	}{
		{"not found", context.Background(), "missing", ErrSkillNotFound},
		{"invalid name", context.Background(), "../secret", ErrInvalidSkillName},
		{"invalid metadata hides body", context.Background(), "bad-yaml", ErrInvalidMetadata},
		{"cancelled", cancelled, "bad-yaml", context.Canceled},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			doc, err := r.GetDocument(tt.ctx, tt.skill)
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("err = %v, want %v", err, tt.wantErr)
			}
			if doc != nil {
				t.Fatalf("got %+v, want nil on error", doc)
			}
		})
	}
}
