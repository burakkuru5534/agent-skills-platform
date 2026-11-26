package main

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"agent-skills-platform/internal/skill"
)

var quietLogger = slog.New(slog.NewTextHandler(io.Discard, nil))

func TestRun_InvalidSkillsDir(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	err := run(context.Background(), []string{"-skills-dir", missing, "-addr", "127.0.0.1:0"}, quietLogger)
	if !errors.Is(err, skill.ErrInvalidRegistryRoot) {
		t.Fatalf("err = %v, want ErrInvalidRegistryRoot", err)
	}
}

func TestRun_InvalidFlag(t *testing.T) {
	err := run(context.Background(), []string{"-no-such-flag"}, quietLogger)
	if err == nil || err.Error() != "flag provided but not defined: -no-such-flag" {
		t.Fatalf("err = %v, want undefined flag error", err)
	}
}

func TestRun_AddressInUse(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	err = run(context.Background(), []string{"-skills-dir", t.TempDir(), "-addr", ln.Addr().String()}, quietLogger)
	var opErr *net.OpError
	if !errors.As(err, &opErr) {
		t.Fatalf("err = %v, want *net.OpError", err)
	}
}

func TestRun_ServesAndShutsDownGracefully(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "demo"), 0o755); err != nil {
		t.Fatal(err)
	}
	md := "---\nname: demo\ndescription: d\nversion: 1.0.0\n---\n"
	if err := os.WriteFile(filepath.Join(root, "demo", skill.SkillFileName), []byte(md), 0o644); err != nil {
		t.Fatal(err)
	}

	addr := freeAddr(t)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- run(ctx, []string{"-skills-dir", root, "-addr", addr}, quietLogger) }()

	url := "http://" + addr + "/api/v1/skills/demo"
	waitForStatus(t, url, http.StatusOK)

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("run returned %v, want nil after graceful shutdown", err)
		}
	case <-time.After(shutdownTimeout + time.Second):
		t.Fatal("run did not return after cancellation")
	}
}

// freeAddr returns a loopback address with a currently unused port. There is
// a small window in which another process could take it; acceptable in tests.
func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	return addr
}

func waitForStatus(t *testing.T, url string, want int) {
	t.Helper()
	client := &http.Client{Timeout: time.Second}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := client.Get(url)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == want {
				return
			}
			t.Fatalf("GET %s: status %d, want %d", url, resp.StatusCode, want)
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("server at %s did not become ready", url)
}
