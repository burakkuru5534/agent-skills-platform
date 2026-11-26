// Command api serves the Agent Skills Platform REST API.
//
//	go run ./cmd/api -addr :8080 -skills-dir skills
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"agent-skills-platform/internal/httpapi"
	"agent-skills-platform/internal/skill"
)

const shutdownTimeout = 10 * time.Second

func main() {
	// The signal context is the process lifetime: SIGINT/SIGTERM starts a
	// graceful shutdown.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	if err := run(ctx, os.Args[1:], logger); err != nil {
		logger.Error("api stopped", "error", err)
		os.Exit(1)
	}
}

// run wires dependencies and serves until ctx is cancelled. It is separate
// from main so it can be tested without os.Exit and real signals.
func run(ctx context.Context, args []string, logger *slog.Logger) error {
	flags := flag.NewFlagSet("api", flag.ContinueOnError)
	addr := flags.String("addr", ":8080", "listen address")
	skillsDir := flags.String("skills-dir", "skills", "root directory of the skill registry")
	requestTimeout := flags.Duration("request-timeout", 5*time.Second, "per-request deadline (0 disables)")
	if err := flags.Parse(args); err != nil {
		return err
	}

	// Fail fast on a bad root rather than on the first request.
	registry, err := skill.NewFileSystemSkillRegistry(*skillsDir, skill.WithLogger(logger))
	if err != nil {
		return fmt.Errorf("create skill registry: %w", err)
	}

	srv := &http.Server{
		Handler: httpapi.NewHandler(registry, logger, httpapi.WithRequestTimeout(*requestTimeout)),
		// Bound every phase of a connection so slow or idle clients
		// cannot hold resources forever (e.g. Slowloris).
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      15 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
		ErrorLog:          slog.NewLogLogger(logger.Handler(), slog.LevelWarn),
		// BaseContext is deliberately NOT derived from ctx: that would
		// cancel every in-flight request the moment a signal arrives,
		// defeating the graceful drain done by Shutdown below.
	}

	// Listen before starting the goroutine so that a bad address or a port
	// that is already in use is reported synchronously.
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return fmt.Errorf("listen on %s: %w", *addr, err)
	}
	logger.Info("api listening", "addr", ln.Addr().String(), "skills_dir", *skillsDir)

	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()

	select {
	case err := <-serveErr:
		return fmt.Errorf("serve: %w", err)
	case <-ctx.Done():
	}

	logger.Info("shutting down", "timeout", shutdownTimeout)
	// WithoutCancel: the parent ctx is already cancelled, but the drain
	// still needs its own, bounded, live context.
	shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), shutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		return fmt.Errorf("graceful shutdown: %w", err)
	}
	if err := <-serveErr; !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("serve: %w", err)
	}
	logger.Info("shutdown complete")
	return nil
}
