package httpapi

import (
	"context"
	"log/slog"
	"net/http"
	"runtime/debug"
	"time"
)

// statusRecorder captures the status code written by inner handlers so that
// middleware can log it and know whether headers have already been sent.
type statusRecorder struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
}

func (s *statusRecorder) WriteHeader(code int) {
	if !s.wroteHeader {
		s.status = code
		s.wroteHeader = true
	}
	s.ResponseWriter.WriteHeader(code)
}

func (s *statusRecorder) Write(b []byte) (int, error) {
	if !s.wroteHeader {
		s.WriteHeader(http.StatusOK)
	}
	return s.ResponseWriter.Write(b)
}

// Unwrap lets http.ResponseController reach the underlying writer
// (Flush, SetWriteDeadline, ...).
func (s *statusRecorder) Unwrap() http.ResponseWriter { return s.ResponseWriter }

// withLogging writes one structured log line per request.
func withLogging(next http.Handler, logger *slog.Logger) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}

		next.ServeHTTP(rec, r)

		level := slog.LevelInfo
		if rec.status >= http.StatusInternalServerError {
			level = slog.LevelError
		}
		logger.LogAttrs(r.Context(), level, "http request",
			slog.String("method", r.Method),
			slog.String("path", r.URL.Path),
			slog.Int("status", rec.status),
			slog.Duration("duration", time.Since(start)),
		)
	})
}

// withRecovery turns a panic in a handler into a logged 500 JSON response.
//
// Without it net/http still recovers, but it just drops the connection, so
// the client gets no response and the log has no request context.
// http.ErrAbortHandler is re-panicked, since it is net/http's deliberate way
// to abort a response.
func withRecovery(next http.Handler, logger *slog.Logger) http.Handler {
	a := &api{logger: logger}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			v := recover()
			if v == nil {
				return
			}
			if v == http.ErrAbortHandler {
				panic(v)
			}
			logger.ErrorContext(r.Context(), "panic in handler",
				"panic", v, "stack", string(debug.Stack()))

			// If the handler already started the response, a second status
			// line cannot be sent; the logged panic is all we can do.
			if rec, ok := w.(*statusRecorder); ok && rec.wroteHeader {
				return
			}
			a.writeError(w, r, http.StatusInternalServerError, "internal_error", "internal server error")
		}()
		next.ServeHTTP(w, r)
	})
}

// withTimeout attaches a deadline to the request context.
//
// This is cooperative: it only works because the registry checks ctx.Err()
// and returns context.DeadlineExceeded, which the handlers map to 503. Unlike
// http.TimeoutHandler it does not buffer the response or race a goroutine
// against the handler, so the handler stays in control of the response format.
func withTimeout(next http.Handler, d time.Duration) http.Handler {
	if d <= 0 {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), d)
		defer cancel()
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}
