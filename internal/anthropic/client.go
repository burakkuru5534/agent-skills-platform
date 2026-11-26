// Package anthropic implements agent.Model on top of the Anthropic Messages
// API (https://platform.claude.com/docs/en/api/messages) using only net/http.
//
// Scope: non-streaming requests with text and client-side tool use, plus
// the retry policy the API documentation prescribes for clients that do not
// use an official SDK.
package anthropic

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"time"

	"agent-skills-platform/internal/agent"
)

const (
	// DefaultBaseURL is the public API endpoint.
	DefaultBaseURL = "https://api.anthropic.com"
	// APIVersion is sent as the anthropic-version header. 2026-10-21 is the
	// latest version; its breaking changes (e.g. removed temperature/top_p)
	// do not affect the fields this client sends.
	APIVersion = "2026-10-21"

	defaultMaxTokens   = 4096
	defaultMaxRetries  = 2
	defaultHTTPTimeout = 5 * time.Minute

	maxResponseBytes  = 32 << 20
	maxErrorBodyBytes = 1 << 20

	minBackoff    = 500 * time.Millisecond
	maxBackoff    = 8 * time.Second
	maxRetryAfter = 60 * time.Second

	userAgent = "agent-skills-platform/0.1"
)

var _ agent.Model = (*Client)(nil)

// Client calls the Messages API with a fixed model. It is immutable after
// construction and safe for concurrent use (http.Client is).
type Client struct {
	apiKey     string
	model      string
	baseURL    string
	maxTokens  int
	maxRetries int
	httpClient *http.Client
	// backoff returns the delay before retry number attempt (0-based) when
	// the server gave no retry-after. Replaced in tests.
	backoff func(attempt int) time.Duration
}

// Option configures a Client.
type Option func(*Client)

// WithBaseURL overrides the API endpoint (tests, proxies, gateways).
func WithBaseURL(u string) Option {
	return func(c *Client) { c.baseURL = strings.TrimRight(u, "/") }
}

// WithHTTPClient replaces the HTTP client (default: 5 minute timeout).
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) {
		if hc != nil {
			c.httpClient = hc
		}
	}
}

// WithMaxTokens sets max_tokens for every request (default 4096).
func WithMaxTokens(n int) Option {
	return func(c *Client) {
		if n > 0 {
			c.maxTokens = n
		}
	}
}

// WithMaxRetries sets how many times a retryable failure is retried
// (default 2, i.e. up to 3 attempts; 0 disables retries).
func WithMaxRetries(n int) Option {
	return func(c *Client) {
		if n >= 0 {
			c.maxRetries = n
		}
	}
}

// New returns a Client for model. The API key is never included in errors
// or logs produced by this package.
func New(apiKey, model string, opts ...Option) (*Client, error) {
	apiKey = strings.TrimSpace(apiKey)
	if apiKey == "" {
		return nil, errors.New("anthropic: API key is required")
	}
	if strings.TrimSpace(model) == "" {
		return nil, errors.New("anthropic: model is required")
	}
	c := &Client{
		apiKey:     apiKey,
		model:      model,
		baseURL:    DefaultBaseURL,
		maxTokens:  defaultMaxTokens,
		maxRetries: defaultMaxRetries,
		httpClient: &http.Client{Timeout: defaultHTTPTimeout},
		backoff:    exponentialBackoff,
	}
	for _, opt := range opts {
		opt(c)
	}
	return c, nil
}

// Generate implements agent.Model.
func (c *Client) Generate(ctx context.Context, req agent.ModelRequest) (agent.ModelResponse, error) {
	wire, err := toWireRequest(c.model, c.maxTokens, req)
	if err != nil {
		return agent.ModelResponse{}, fmt.Errorf("anthropic: build request: %w", err)
	}
	// Marshal once: the same bytes are re-sent on every retry.
	body, err := json.Marshal(wire)
	if err != nil {
		return agent.ModelResponse{}, fmt.Errorf("anthropic: encode request: %w", err)
	}

	for attempt := 0; ; attempt++ {
		resp, err := c.send(ctx, body)
		if err == nil {
			return fromWireResponse(resp)
		}
		if attempt >= c.maxRetries || !retryable(ctx, err) {
			return agent.ModelResponse{}, err
		}

		timer := time.NewTimer(c.retryDelay(err, attempt))
		select {
		case <-ctx.Done():
			timer.Stop()
			return agent.ModelResponse{}, fmt.Errorf("anthropic: waiting to retry: %w (last error: %v)", ctx.Err(), err)
		case <-timer.C:
		}
	}
}

// send performs one HTTP round trip.
func (c *Client) send(ctx context.Context, body []byte) (messagesResponse, error) {
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return messagesResponse{}, fmt.Errorf("anthropic: create request: %w", err)
	}
	h := httpReq.Header
	h.Set("x-api-key", c.apiKey)
	h.Set("anthropic-version", APIVersion)
	h.Set("content-type", "application/json")
	h.Set("accept", "application/json")
	h.Set("user-agent", userAgent)

	httpResp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return messagesResponse{}, &transportError{err: err}
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		return messagesResponse{}, newAPIError(httpResp)
	}

	data, err := io.ReadAll(io.LimitReader(httpResp.Body, maxResponseBytes+1))
	if err != nil {
		return messagesResponse{}, &transportError{err: fmt.Errorf("read response: %w", err)}
	}
	if len(data) > maxResponseBytes {
		return messagesResponse{}, fmt.Errorf("%w: response exceeds %d bytes", ErrUnexpectedResponse, maxResponseBytes)
	}
	var out messagesResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return messagesResponse{}, fmt.Errorf("%w: decode response (request_id %s): %v",
			ErrUnexpectedResponse, httpResp.Header.Get("request-id"), err)
	}
	return out, nil
}

// transportError marks network-level failures (connection refused, reset,
// timeout), which are retryable unless the context itself is done.
type transportError struct{ err error }

func (e *transportError) Error() string { return "anthropic: transport: " + e.err.Error() }
func (e *transportError) Unwrap() error { return e.err }

// retryable implements the documented policy: follow x-should-retry when
// present; otherwise retry connection errors, 408, 409, 429 and 5xx — but
// never a spend-cap 429 (it keeps failing until access resumes) and never
// once the caller's context is done.
func retryable(ctx context.Context, err error) bool {
	if ctx.Err() != nil {
		return false
	}
	var te *transportError
	if errors.As(err, &te) {
		return true
	}
	var ae *APIError
	if !errors.As(err, &ae) {
		return false // e.g. undecodable 200 response
	}
	if ae.shouldRetry != nil {
		return *ae.shouldRetry
	}
	if ae.Code == "enforced_spend_limit_reached" {
		return false
	}
	switch {
	case ae.StatusCode == http.StatusRequestTimeout,
		ae.StatusCode == http.StatusConflict,
		ae.StatusCode == http.StatusTooManyRequests,
		ae.StatusCode >= 500:
		return true
	}
	return false
}

func (c *Client) retryDelay(err error, attempt int) time.Duration {
	var ae *APIError
	if errors.As(err, &ae) && ae.retryAfter > 0 {
		return min(ae.retryAfter, maxRetryAfter)
	}
	return c.backoff(attempt)
}

// exponentialBackoff doubles from 0.5s up to 8s, with up to 25% jitter so
// that many concurrent eval runs do not retry in lockstep.
func exponentialBackoff(attempt int) time.Duration {
	d := min(minBackoff<<attempt, maxBackoff)
	return d + rand.N(d/4+1)
}

// APIError is a non-200 response from the API.
type APIError struct {
	StatusCode int
	// Type is the API error type, e.g. "rate_limit_error", "overloaded_error".
	Type    string
	Message string
	// Code is error.details.error_code when present
	// (e.g. "enforced_spend_limit_reached").
	Code string
	// RequestID identifies the request for Anthropic support.
	RequestID string

	retryAfter  time.Duration
	shouldRetry *bool
}

func (e *APIError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "anthropic: HTTP %d", e.StatusCode)
	if e.Type != "" {
		b.WriteString(" " + e.Type)
	}
	if e.Message != "" {
		b.WriteString(": " + e.Message)
	}
	if e.RequestID != "" {
		b.WriteString(" (request_id " + e.RequestID + ")")
	}
	return b.String()
}

func newAPIError(resp *http.Response) *APIError {
	e := &APIError{
		StatusCode: resp.StatusCode,
		RequestID:  resp.Header.Get("request-id"),
		retryAfter: parseRetryAfter(resp.Header.Get("retry-after")),
	}
	if v, err := strconv.ParseBool(resp.Header.Get("x-should-retry")); err == nil {
		e.shouldRetry = &v
	}

	var body struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
			Details struct {
				ErrorCode string `json:"error_code"`
			} `json:"details"`
		} `json:"error"`
		RequestID string `json:"request_id"`
	}
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
	if json.Unmarshal(data, &body) == nil && body.Error.Type != "" {
		e.Type = body.Error.Type
		e.Message = body.Error.Message
		e.Code = body.Error.Details.ErrorCode
		if e.RequestID == "" {
			e.RequestID = body.RequestID
		}
	} else {
		// Not the documented JSON (e.g. an HTML page from a proxy). Do not
		// echo an arbitrary body into errors and logs.
		e.Message = http.StatusText(resp.StatusCode)
	}
	return e
}

// parseRetryAfter accepts delay-seconds or an HTTP date (RFC 9110).
func parseRetryAfter(v string) time.Duration {
	if v == "" {
		return 0
	}
	if secs, err := strconv.ParseFloat(v, 64); err == nil {
		if secs <= 0 {
			return 0
		}
		return time.Duration(secs * float64(time.Second))
	}
	if t, err := http.ParseTime(v); err == nil {
		return max(time.Until(t), 0)
	}
	return 0
}
