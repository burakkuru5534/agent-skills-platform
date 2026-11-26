package skill

import (
	"encoding/json"
	"errors"
	"reflect"
	"testing"
)

func TestSkillJSONDoesNotExposePath(t *testing.T) {
	s := Skill{
		Name:          "payment-analysis",
		Description:   "d",
		Version:       "1.0.0",
		Tags:          []string{"payments"},
		RequiredTools: []string{},
		Path:          "/srv/skills/payment-analysis",
	}
	data, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}

	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"name":           "payment-analysis",
		"description":    "d",
		"version":        "1.0.0",
		"tags":           []any{"payments"},
		"required_tools": []any{},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("JSON = %s\nwant keys/values %v", data, want)
	}
}

func TestValidateName(t *testing.T) {
	valid := []string{"a", "payment-analysis", "v2", "a-b-c-1"}
	for _, name := range valid {
		if err := ValidateName(name); err != nil {
			t.Errorf("ValidateName(%q) = %v, want nil", name, err)
		}
	}

	invalid := []string{"", "A", "a_b", "a/b", `a\b`, "a.b", "-a", "a-", "a--b", " a"}
	for _, name := range invalid {
		if err := ValidateName(name); !errors.Is(err, ErrInvalidSkillName) {
			t.Errorf("ValidateName(%q) = %v, want ErrInvalidSkillName", name, err)
		}
	}
}
