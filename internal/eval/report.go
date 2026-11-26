package eval

import "time"

// Report is the result of running a suite. It is JSON-serialisable so runs
// can be stored and compared over time (e.g. before/after editing a skill).
type Report struct {
	Suite       string        `json:"suite"`
	StartedAt   time.Time     `json:"started_at"`
	Duration    time.Duration `json:"duration_ns"`
	Repetitions int           `json:"repetitions"`

	Summary Summary `json:"summary"`
	// PerSkill groups runs by expected skill ("none" for negative cases,
	// "unspecified" when the case does not assert a skill), showing which
	// skill to work on.
	PerSkill map[string]Summary `json:"per_skill"`
	Cases    []CaseSummary      `json:"cases"`
	Results  []CaseResult       `json:"results"`
}

// Summary aggregates a set of runs.
//
// Quality metrics (pass rate, selection accuracy, means) are computed over
// evaluated runs only, i.e. excluding OutcomeError, so that infrastructure
// failures neither inflate nor deflate skill quality. Errored is reported
// separately and should be zero for a trustworthy report. Rates are 0 when
// their denominator is 0.
type Summary struct {
	Runs    int `json:"runs"`
	Passed  int `json:"passed"`
	Failed  int `json:"failed"`
	Errored int `json:"errored"`

	PassRate float64 `json:"pass_rate"`

	SelectionChecked  int     `json:"selection_checked"`
	SelectionCorrect  int     `json:"selection_correct"`
	SelectionAccuracy float64 `json:"selection_accuracy"`

	MeanModelCalls   float64       `json:"mean_model_calls"`
	MeanToolCalls    float64       `json:"mean_tool_calls"`
	MeanInputTokens  float64       `json:"mean_input_tokens"`
	MeanOutputTokens float64       `json:"mean_output_tokens"`
	MeanDuration     time.Duration `json:"mean_duration_ns"`
}

// CaseSummary aggregates the attempts of one case.
//
// With repetitions > 1, PassAny ("pass@k") answers "can the agent do this
// at all?" and PassAll ("pass^k") answers "can users rely on it?". A case
// with PassAny but not PassAll is Flaky: the most important thing to look
// at when optimizing a skill.
type CaseSummary struct {
	CaseID   string `json:"case_id"`
	Attempts int    `json:"attempts"`
	Passed   int    `json:"passed"`
	Errored  int    `json:"errored"`
	PassAny  bool   `json:"pass_any"`
	PassAll  bool   `json:"pass_all"`
	Flaky    bool   `json:"flaky"`
}

const unspecifiedSkill = "unspecified"

func newReport(suite *Suite, repetitions int, started time.Time, took time.Duration, results []CaseResult) *Report {
	r := &Report{
		Suite:       suite.Name,
		StartedAt:   started,
		Duration:    took,
		Repetitions: repetitions,
		Summary:     summarize(results),
		PerSkill:    make(map[string]Summary),
		Results:     results,
	}

	bySkill := make(map[string][]CaseResult)
	for _, cr := range results {
		key := cr.ExpectedSkill
		if key == "" {
			key = unspecifiedSkill
		}
		bySkill[key] = append(bySkill[key], cr)
	}
	for skill, runs := range bySkill {
		r.PerSkill[skill] = summarize(runs)
	}

	for i := 0; i < len(results); i += repetitions {
		r.Cases = append(r.Cases, summarizeCase(results[i:i+repetitions]))
	}
	return r
}

func summarize(results []CaseResult) Summary {
	var s Summary
	var modelCalls, toolCalls, inTokens, outTokens int
	var total time.Duration

	for _, cr := range results {
		s.Runs++
		switch cr.Outcome {
		case OutcomeError:
			s.Errored++
			continue
		case OutcomePass:
			s.Passed++
		case OutcomeFail:
			s.Failed++
		}
		if cr.selectionChecked {
			s.SelectionChecked++
			if cr.selectionCorrect {
				s.SelectionCorrect++
			}
		}
		modelCalls += cr.ModelCalls
		toolCalls += len(cr.Tools)
		inTokens += cr.InputTokens
		outTokens += cr.OutputTokens
		total += cr.Duration
	}

	if evaluated := s.Passed + s.Failed; evaluated > 0 {
		s.PassRate = float64(s.Passed) / float64(evaluated)
		s.MeanModelCalls = float64(modelCalls) / float64(evaluated)
		s.MeanToolCalls = float64(toolCalls) / float64(evaluated)
		s.MeanInputTokens = float64(inTokens) / float64(evaluated)
		s.MeanOutputTokens = float64(outTokens) / float64(evaluated)
		s.MeanDuration = total / time.Duration(evaluated)
	}
	if s.SelectionChecked > 0 {
		s.SelectionAccuracy = float64(s.SelectionCorrect) / float64(s.SelectionChecked)
	}
	return s
}

func summarizeCase(attempts []CaseResult) CaseSummary {
	cs := CaseSummary{CaseID: attempts[0].CaseID, Attempts: len(attempts)}
	for _, cr := range attempts {
		switch cr.Outcome {
		case OutcomePass:
			cs.Passed++
		case OutcomeError:
			cs.Errored++
		}
	}
	evaluated := cs.Attempts - cs.Errored
	cs.PassAny = cs.Passed > 0
	cs.PassAll = evaluated > 0 && cs.Passed == evaluated
	cs.Flaky = cs.PassAny && !cs.PassAll
	return cs
}

// FailingCases returns the IDs of cases that did not pass every evaluated
// attempt, in suite order. Handy for CI output.
func (r *Report) FailingCases() []string {
	var ids []string
	for _, c := range r.Cases {
		if !c.PassAll {
			ids = append(ids, c.CaseID)
		}
	}
	return ids
}
