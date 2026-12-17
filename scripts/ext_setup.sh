#!/usr/bin/env bash
# External camera test harness setup.
#
# Fetches (never vendors) two Go tools OUTSIDE the product source, into the
# gitignored .external/ directory, and builds their CLIs:
#
#   .external/camfarm   https://github.com/0x524a/camfarm   synthetic RTSP/ONVIF
#                       camera fleet with deterministic fault injection
#   .external/onvif-go  https://github.com/0x524a/onvif-go  independent ONVIF
#                       client library + virtual camera simulator + CLIs
#
# Idempotent: re-running skips whatever is already present. Offline-safe: any
# failure prints a loud SKIP line (plus the reason) and exits 0, so CI without
# network access or Go stays green - scripts/ext_e2e.sh and tests/external
# detect the missing binaries and skip themselves the same way.
#
# Usage: scripts/ext_setup.sh
set -uo pipefail
cd "$(dirname "$0")/.."

ROOT="$(pwd)"
EXT="$ROOT/.external"
BIN="$EXT/bin"
# Network-restricted environments: plain `git clone` to github.com often times
# out; the GitHub API tarball endpoint (`gh api repos/OWNER/REPO/tarball`) is
# the primary channel, a local checkout copy the fallback for air-gapped runs,
# and plain git clone the last resort for other networks.
CAMFARM_REPO="0x524a/camfarm"
ONVIFGO_REPO="0x524a/onvif-go"
SEED_DIR="${NV_EXTERNAL_SEED_DIR:-/tmp/nv-eval}"
GO_BIN="${NV_GO:-}"
GOTOOLCHAIN=local   # never let go download a toolchain (offline safety)
export GOTOOLCHAIN

log()  { printf '[ext-setup] %s\n' "$*"; }
warn() { printf '[ext-setup] WARNING: %s\n' "$*" >&2; }

find_go() {
  if [ -n "$GO_BIN" ]; then
    command -v "$GO_BIN" >/dev/null 2>&1 && return 0
  fi
  for candidate in /opt/homebrew/bin/go /usr/local/bin/go "$(command -v go 2>/dev/null)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then GO_BIN="$candidate"; return 0; fi
  done
  return 1
}

# skip_all REASON - loud bail-out, exit 0 (offline-safe contract).
skip_all() {
  printf '\n[ext-setup] ==================================================\n' >&2
  printf '[ext-setup] SKIP: external camera test harness not set up: %s\n' "$*" >&2
  printf '[ext-setup] SKIP: scripts/ext_e2e.sh and tests/external will skip themselves.\n' >&2
  printf '[ext-setup] ==================================================\n\n' >&2
  exit 0
}

mkdir -p "$BIN"

# dir_ready DIR - true when DIR looks like a populated checkout of REPO.
dir_ready() { [ -f "$1/go.mod" ]; }

# fetch_repo NAME REPO - populate .external/NAME, never overwriting an existing
# checkout. Order: gh api tarball -> copy from seed dir -> git clone.
fetch_repo() {
  local name="$1" repo="$2" dest="$EXT/$1"
  if dir_ready "$dest"; then
    log "$name: already present at $dest (skipping download)"
    return 0
  fi
  rm -rf "$dest"
  # 1) gh api tarball (works on networks where git clone hangs).
  if command -v gh >/dev/null 2>&1; then
    local tmp; tmp="$(mktemp -d "${TMPDIR:-/tmp}/ext-tar.XXXXXX")"
    log "$name: downloading tarball via 'gh api repos/$repo/tarball'"
    if gh api "repos/$repo/tarball" > "$tmp/src.tar.gz" 2>"$tmp/gh.err" && [ -s "$tmp/src.tar.gz" ]; then
      # Extract into its own fresh directory: the archive is untrusted data.
      if tar -xzf "$tmp/src.tar.gz" -C "$tmp"; then
        local inner
        inner="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
        if [ -n "$inner" ] && [ -f "$inner/go.mod" ]; then
          mv "$inner" "$dest" && rm -rf "$tmp" && log "$name: extracted" && return 0
        fi
      fi
    else
      warn "$name: gh api tarball failed: $(tail -n 1 "$tmp/gh.err" 2>/dev/null || echo 'no output')"
    fi
    rm -rf "$tmp"
  else
    warn "$name: gh CLI not available, trying fallbacks"
  fi
  # 2) copy a previously downloaded checkout (air-gapped machines).
  if dir_ready "$SEED_DIR/$name"; then
    log "$name: copying pre-downloaded checkout from $SEED_DIR/$name"
    cp -R "$SEED_DIR/$name" "$dest" && dir_ready "$dest" && return 0
    warn "$name: seed copy failed"
    rm -rf "$dest"
  fi
  # 3) last resort: plain git clone.
  if command -v git >/dev/null 2>&1; then
    log "$name: attempting git clone --depth 1"
    if git clone --depth 1 "https://github.com/$repo" "$dest" >/dev/null 2>&1 && dir_ready "$dest"; then
      return 0
    fi
    warn "$name: git clone failed (likely network-restricted)"
    rm -rf "$dest"
  fi
  return 1
}

# build NAME OUTDIR PKG... - go build PKGs into OUTDIR, logging each step.
build() {
  local out="$1" pkg="$2" srcdir="$3" exe="$4"
  log "building $exe from $srcdir"
  (cd "$srcdir" && GOPROXY="${GOPROXY:-off}" "$GO_BIN" build -o "$out" "$pkg") \
    || { warn "go build $exe failed (deps may be missing offline; see messages above)"; return 1; }
  log "built $out"
  return 0
}

find_go || skip_all "Go toolchain not found (set NV_GO=/path/to/go)"

log "using go: $GO_BIN ($("$GO_BIN" version 2>/dev/null | head -n 1))"

fetch_repo camfarm "$CAMFARM_REPO" \
  || skip_all "could not fetch camfarm ($CAMFARM_REPO): no network channel succeeded"

CAMFARM_OK=0
build "$BIN/camfarm" ./cmd/camfarm "$EXT/camfarm" camfarm && CAMFARM_OK=1
[ "$CAMFARM_OK" = 1 ] || skip_all "camfarm binary could not be built (Go deps unavailable offline)"

ONVIFGO_STATUS="skipped"
if fetch_repo onvif-go "$ONVIFGO_REPO"; then
  ONVIFGO_BUILT=1
  build "$BIN/onvif-server" ./cmd/onvif-server "$EXT/onvif-go" onvif-server || ONVIFGO_BUILT=0
  build "$BIN/discover" ./cmd/discover "$EXT/onvif-go" discover || ONVIFGO_BUILT=0
  build "$BIN/onvif-diagnostics" ./cmd/onvif-diagnostics "$EXT/onvif-go" onvif-diagnostics || ONVIFGO_BUILT=0
  if [ "$ONVIFGO_BUILT" = 1 ]; then
    ONVIFGO_STATUS="built"
  else
    ONVIFGO_STATUS="build-failed"
    warn "onvif-go CLIs not fully built; the E2E will run in camfarm-only mode"
  fi
  # Tiny unicast WS-Discovery prober built on onvif-go's own discovery
  # package (ProbeAddress option) - used by ext_e2e.sh for the
  # "onvif-go client <-> camfarm responder" interop cell. Warn-only: the
  # harness also carries a stdlib raw-socket prober as backup.
  PROBE_DIR="$EXT/probe"
  mkdir -p "$PROBE_DIR"
  cat > "$PROBE_DIR/main.go" <<'EOF'
// Command wsd-probe sends one unicast WS-Discovery Probe to a responder's
// UDP address and prints each ProbeMatch's XAddrs, one per line. Built on
// onvif-go's discovery package (ProbeAddress option), so it doubles as an
// onvif-go-client <-> responder interop check for NanoVision's external E2E.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/0x524a/onvif-go/discovery"
)

func main() {
	addr := flag.String("probe", "127.0.0.1:37020", "UDP address of a unicast WS-Discovery responder")
	timeout := flag.Duration("timeout", 3*time.Second, "how long to wait for ProbeMatches")
	flag.Parse()
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	devices, err := discovery.DiscoverWithOptions(ctx, *timeout, &discovery.DiscoverOptions{ProbeAddress: *addr})
	if err != nil {
		fmt.Fprintln(os.Stderr, "wsd-probe:", err)
		os.Exit(1)
	}
	for _, d := range devices {
		for _, x := range d.XAddrs {
			fmt.Println(x)
		}
	}
}
EOF
  cat > "$PROBE_DIR/go.mod" <<'EOF'
module wsdprobe.local/wsd-probe

go 1.26.0

require github.com/0x524a/onvif-go v0.0.0

replace github.com/0x524a/onvif-go => ../onvif-go
EOF
  log "building wsd-probe (onvif-go discovery client)"
  if (cd "$PROBE_DIR" && GOPROXY=off GOFLAGS=-mod=mod "$GO_BIN" mod tidy >/dev/null 2>&1 \
      && GOPROXY=off "$GO_BIN" build -o "$BIN/wsd-probe" .); then
    log "built $BIN/wsd-probe"
  else
    warn "wsd-probe build failed (warn-only: ext_e2e.sh falls back to a raw stdlib UDP probe)"
  fi
else
  ONVIFGO_STATUS="fetch-failed"
  warn "could not fetch onvif-go ($ONVIFGO_REPO); the E2E will run in camfarm-only mode"
fi

log "camfarm binary: $BIN/camfarm (onvif-go: $ONVIFGO_STATUS)"
log "setup complete - run scripts/ext_e2e.sh to exercise the harness"
printf '[ext-setup] READY\n'
exit 0
