package eval

import (
	"errors"
	"io/fs"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestParseSuite_Valid(t *testing.T) {
	data := `
name: payments
cases:
  - id: route
    input: "Why did payments fail?"
    expect:
      skill: payment-analysis
      tools_called: [payment_search]
      tools_not_called: [refund_create]
      output_contains: [declined]
      output_not_contains: [refunded]
      max_model_calls: 5
      max_tool_calls: 3
  - id: forced
    input: "Refund order 1"
    skill: refund-processing
    expect:
      tools_called: [refund_create]
  - id: negative
    input: "Tell me a joke"
    expect:
      skill: none
`
	got, err := ParseSuite([]byte(data))
	if err != nil {
		t.Fatalf("ParseSuite: %v", err)
	}
	want := &Suite{
		Name: "payments",
		Cases: []Case{
			{ID: "route", Input: "Why did payments fail?", Expect: Expectation{
				Skill: "payment-analysis", ToolsCalled: []string{"payment_search"},
				ToolsNotCalled: []string{"refund_create"}, OutputContains: []string{"declined"},
				OutputNotContains: []string{"refunded"}, MaxModelCalls: 5, MaxToolCalls: 3,
			}},
			{ID: "forced", Input: "Refund order 1", Skill: "refund-processing",
				Expect: Expectation{ToolsCalled: []string{"refund_create"}}},
			{ID: "negative", Input: "Tell me a joke", Expect: Expectation{Skill: NoSkill}},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("suite =\n%+v\nwant\n%+v", got, want)
	}
}

func TestParseSuite_StrictDecoding(t *testing.T) {
	data := `
name: s
cases:
  - id: a
    input: x
    expect:
      tools_caled: [payment_search]
`
	_, err := ParseSuite([]byte(data))
	if !errors.Is(err, ErrInvalidSuite) || !strings.Contains(err.Error(), "tools_caled") {
		t.Fatalf("err = %v, want ErrInvalidSuite naming the unknown key", err)
	}
}

func TestParseSuite_EmptyOrBroken(t *testing.T) {
	for name, data := range map[string]string{
		"empty":       "",
		"only spaces": "   \n",
		"bad yaml":    "name: [unclosed",
		"wrong type":  "name: s\ncases: not-a-list\n",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseSuite([]byte(data)); !errors.Is(err, ErrInvalidSuite) {
				t.Fatalf("err = %v, want ErrInvalidSuite", err)
			}
		})
	}
}

func TestSuiteValidate(t *testing.T) {
	ok := Expectation{Skill: "payment-analysis"}
	tests := []struct {
		name    string
		suite   Suite
		wantMsg string
	}{
		{"missing name", Suite{Cases: []Case{{ID: "a", Input: "x", Expect: ok}}}, "suite name is required"},
		{"no cases", Suite{Name: "s"}, "suite has no cases"},
		{"missing id", Suite{Name: "s", Cases: []Case{{Input: "x", Expect: ok}}}, "id is required"},
		{"duplicate id", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: ok}, {ID: "a", Input: "y", Expect: ok}}}, "duplicate id"},
		{"blank input", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "  ", Expect: ok}}}, "input is required"},
		{"no checks", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x"}}}, "expect has no checks"},
		{"invalid expected skill", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{Skill: "Bad_Name"}}}}, "expect.skill"},
		{"invalid forced skill", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Skill: "../x", Expect: Expectation{MaxToolCalls: 1}}}}, "skill: invalid skill name"},
		{"forced differs from expected", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Skill: "refund-processing", Expect: ok}}}, "forces skill"},
		{"none with forced skill", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Skill: "refund-processing", Expect: Expectation{Skill: NoSkill}}}}, "but the case forces skill"},
		{"none with tools_called", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{Skill: NoSkill, ToolsCalled: []string{"t"}}}}}, "cannot be combined"},
		{"negative budget", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{MaxModelCalls: -1}}}}, "must not be negative"},
		{"empty list value", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{OutputContains: []string{" "}}}}}, "empty values"},
		{"contradictory tools", Suite{Name: "s", Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{ToolsCalled: []string{"t"}, ToolsNotCalled: []string{"t"}}}}}, "both tools_called and tools_not_called"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.suite.Validate()
			if !errors.Is(err, ErrInvalidSuite) {
				t.Fatalf("err = %v, want ErrInvalidSuite", err)
			}
			if !strings.Contains(err.Error(), tt.wantMsg) {
				t.Fatalf("err = %v, want it to mention %q", err, tt.wantMsg)
			}
		})
	}
}

func TestSuiteValidate_ReportsAllProblems(t *testing.T) {
	s := Suite{Cases: []Case{{ID: "a"}, {ID: "a", Input: "x", Expect: Expectation{Skill: "payment-analysis"}}}}
	err := s.Validate()
	for _, want := range []string{"suite name is required", "input is required", "expect has no checks", "duplicate id"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("err missing %q:\n%v", want, err)
		}
	}
}

func TestLoadSuite(t *testing.T) {
	t.Run("repository sample suite is valid", func(t *testing.T) {
		s, err := LoadSuite(filepath.Join("..", "..", "evals", "payments.yaml"))
		if err != nil {
			t.Fatalf("LoadSuite: %v", err)
		}
		if s.Name != "payments" || len(s.Cases) != 4 {
			t.Fatalf("suite = %s with %d cases", s.Name, len(s.Cases))
		}
	})
	t.Run("missing file", func(t *testing.T) {
		_, err := LoadSuite(filepath.Join(t.TempDir(), "nope.yaml"))
		if !errors.Is(err, fs.ErrNotExist) {
			t.Fatalf("err = %v, want fs.ErrNotExist", err)
		}
	})
}

func TestSuiteToday(t *testing.T) {
	s, err := ParseSuite([]byte("name: s\ntoday: \"2026-11-26\"\ncases:\n  - id: a\n    input: x\n    expect: {skill: none}\n"))
	if err != nil {
		t.Fatal(err)
	}
	clock, ok := s.Clock()
	if !ok {
		t.Fatal("Clock not set")
	}
	if got := clock().Format("2006-01-02 15:04 MST"); got != "2026-11-26 12:00 UTC" {
		t.Fatalf("clock() = %s", got)
	}
	if got := clock().In(time.FixedZone("UTC+11", 11*3600)).Format("2006-01-02"); got != "2026-11-26" {
		t.Fatalf("date differs in another time zone: %s", got)
	}

	if _, ok := (&Suite{}).Clock(); ok {
		t.Fatal("Clock set without today")
	}

	for _, bad := range []string{"26.11.2026", "2026-13-01", "tomorrow"} {
		bs := Suite{Name: "s", Today: bad, Cases: []Case{{ID: "a", Input: "x", Expect: Expectation{Skill: NoSkill}}}}
		if err := bs.Validate(); !errors.Is(err, ErrInvalidSuite) || !strings.Contains(err.Error(), "YYYY-MM-DD") {
			t.Errorf("today %q: err = %v", bad, err)
		}
	}
}
