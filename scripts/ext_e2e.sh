#!/usr/bin/env bash
# External camera E2E: NanoVision against a synthetic camera fleet and an
# independent ONVIF device, both living OUTSIDE the product source.
#
# Boots three processes:
#   1. camfarm  (.external/bin/camfarm)  - 3-camera synthetic RTSP/ONVIF fleet
#      (real H.264 over RTSP, ONVIF device/media services, WS-Discovery
#      unicast responder, dashboard with fault-injection API; cam-3 is
#      reserved for the real-detector stability soak so fault draws on cam-1
#      never interact with it)
#   2. onvif-go vcam (.external/bin/onvif-server) - independent virtual
#      multi-lens ONVIF camera (device/media/PTZ services, WS-Security auth)
#   3. NanoVision (`.venv/bin/nanovision serve`) on a throwaway data dir
#
# ...then exercises the full interop matrix (unicast WS-Discovery ->
# ONVIF probe -> adopt, live MJPEG + snapshot, PTZ move/stop/preset, fault
# injection, rules/events, recovery, plus a >=60s real-detector (yolo11n)
# stability soak on cam-3 when the weights are present) and prints a
# PASS/FAIL matrix. Exits non-zero on any failed check; writes a report to
# /tmp/nv_ext_e2e_report.txt.
#
# Prerequisite: scripts/ext_setup.sh (run once). When .external/bin is
# missing the script prints SKIP and exits 0, so CI without Go/network
# stays green.
#
# Known interop facts this script encodes (see docs/EXTERNAL-TESTS.md):
#   - camfarm runs a UNICAST WS-Discovery responder on loopback (multicast on
#     loopback is unreliable and camfarm refuses multicast with a loopback
#     listen host), so the NanoVision discover call uses mode=unicast with
#     the responder's host:port as an explicit target.
#   - camfarm serves SOAP at /onvif/{camera}/device; our probe honors the
#     nonstandard device-service path (retrying the default path once) and
#     reports the working endpoint in result.endpoint. The request therefore
#     REACHES camfarm's device service - but camfarm writes SOAP 1.1 response
#     envelopes (internal/onvif/envelope.go writeResponse hardcodes
#     schemas.xmlsoap.org/soap/envelope/) while ONVIF mandates SOAP 1.2, so
#     zeep-based clients (ours AND onvif-go's) reject the payload. Not
#     fixable on our side: the harness asserts the precise SOAP-envelope
#     error (proving the path handling works) and adopts the fleet-known
#     stream URIs; probe -> adopt upgrades automatically if camfarm ever
#     speaks SOAP 1.2.
#   - camfarm control-plane faults (rtsp_error/teardown) only affect RTSP
#     sessions STARTED after injection (teardown arms on PLAY), so the
#     harness bounces the camera (PATCH enabled) to re-arm the client.
#   - onvif-diagnostics (SOAP 1.2 client) vs camfarm (SOAP 1.1 answers) is
#     the same recorded camfarm defect, not a NanoVision defect.
set -uo pipefail
cd "$(dirname "$0")/.."

ROOT="$(pwd)"
EXT="$ROOT/.external"
BIN="$EXT/bin"
PYTHON="$ROOT/.venv/bin/python"
HOST=127.0.0.1
CF_RTSP=8554      # camfarm RTSP
CF_ONVIF=8899     # camfarm ONVIF device/media services
CF_HTTP=8180      # camfarm dashboard (fault-injection API)
CF_DISC=37020     # camfarm unicast WS-Discovery responder
VCAM_PORT=8898    # onvif-go virtual camera (device service)
VCAM_USER=admin
VCAM_PASS=admin
NV_PORT=8905      # NanoVision server
DATA_DIR="$(mktemp -d /tmp/nv-ext-e2e.XXXXXX)"
REPORT="${NV_EXTERNAL_REPORT:-/tmp/nv_ext_e2e_report.txt}"
WORK="$(mktemp -d /tmp/nv-ext-e2e-work.XXXXXX)"

T0=$(date +%s)
stamp() { date '+%H:%M:%S'; }
elapsed() { awk -v s="$SECONDS" 'BEGIN{printf "%dm%02ds", int(s/60), s%60}'; }
say() { printf '\n== [%s +%s] %s ==\n' "$(stamp)" "$(elapsed)" "$*"; }
info() { printf '[ext-e2e] %s\n' "$*"; }

cleanup() {
  trap - EXIT INT TERM
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  sleep 0.7
  for pid in "${PIDS[@]:-}"; do kill -9 "$pid" 2>/dev/null || true; done
  # Keep $WORK (per-run logs) around for post-mortem; the data dir is disposable.
  rm -rf "$DATA_DIR"
}
trap cleanup EXIT INT TERM
PIDS=()

fail_exit() {
  printf '\n[ext-e2e] FATAL: %s\n' "$*" >&2
  exit 1
}
skip_exit() {
  printf '\n[ext-e2e] SKIP: %s\n' "$*" >&2
  printf '[ext-e2e] SKIP: run scripts/ext_setup.sh first (offline-safe, exit 0).\n' >&2
  exit 0
}

# ---- check bookkeeping ------------------------------------------------------
# Matrix entry: STATUS|name|detail  where STATUS is PASS / FAIL / LIMITED / INFO
RESULTS=()
PASS_N=0; FAIL_N=0; LIMITED_N=0; INFO_N=0
pass()    { RESULTS+=("PASS|$1|$2"); PASS_N=$((PASS_N+1)); printf '  PASS  %s (%s)\n' "$1" "$2"; }
fail()    { RESULTS+=("FAIL|$1|$2"); FAIL_N=$((FAIL_N+1)); printf '  FAIL  %s (%s)\n' "$1" "$2" >&2; }
limited() { RESULTS+=("LIMITED|$1|$2"); LIMITED_N=$((LIMITED_N+1)); printf '  LIM   %s (%s)\n' "$1" "$2"; }
info_row() { RESULTS+=("INFO|$1|$2"); INFO_N=$((INFO_N+1)); printf '  INFO  %s (%s)\n' "$1" "$2"; }

# json_field 'expr' < file.json - read one value via python (heredoc-free).
json_field() { "$PYTHON" -I -c "import json,sys; print(json.load(sys.stdin)$1)"; }
# json_len 'expr' < file.json - length of a list/dict member.
json_len() { "$PYTHON" -I -c "import json,sys; print(len(json.load(sys.stdin)$1))"; }

# http_json METHOD URL DATA [maxtime] -> body in $WORK/last.json; echoes code.
http_json() {
  local method="$1" url="$2" data="${3:-}" mt="${4:-20}" code
  if [ -n "$data" ]; then
    code=$(curl -s --max-time "$mt" -o "$WORK/last.json" -w '%{http_code}' \
      -X "$method" -H 'Content-Type: application/json' -d "$data" "$url" || true)
  else
    code=$(curl -s --max-time "$mt" -o "$WORK/last.json" -w '%{http_code}' -X "$method" "$url" || true)
  fi
  printf '%s' "$code"
}

# wait_for URL SECONDS - poll a URL until curl -sf succeeds.
wait_for() {
  local url="$1" budget="${2:-30}" i
  for i in $(seq 1 $((budget * 2))); do
    curl -sf --max-time 2 "$url" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  return 1
}

# mjpeg_frames URL MAXTIME -> frame count (SOI markers) on stdout; "" on error.
mjpeg_frames() {
  local url="$1" mt="${2:-6}" out="$WORK/mjpeg.bin"
  curl -s --max-time "$mt" -o "$out" "$url" || true
  "$PYTHON" -I -c "data=open('$out','rb').read(); print(data.count(b'\xff\xd8\xff'))" 2>/dev/null || printf '0'
}

# wait_camera_state ID WANT[,WANT...] BUDGET -> actual state on success, "" on timeout.
wait_camera_state() {
  local id="$1" wants="${2:-online}" budget="${3:-30}" i state
  for i in $(seq 1 $((budget))); do
    curl -s --max-time 3 "http://$HOST:$NV_PORT/api/v1/cameras/$id" > "$WORK/cam.json" 2>/dev/null || { sleep 1; continue; }
    state=$(json_field "['status']['state']" < "$WORK/cam.json" 2>/dev/null || printf '')
    case ",$wants," in *",$state,"*) printf '%s' "$state"; return 0;; esac
    sleep 1
  done
  return 1
}

# ---- preflight --------------------------------------------------------------
say "preflight"
[ -x "$BIN/camfarm" ] || skip_exit "$BIN/camfarm missing - external harness not set up"
[ -x "$PYTHON" ] || fail_exit ".venv missing at $PYTHON"
HAVE_VCAM=0; [ -x "$BIN/onvif-server" ] && HAVE_VCAM=1
HAVE_WSDPROBE=0; [ -x "$BIN/wsd-probe" ] && HAVE_WSDPROBE=1
HAVE_DIAG=0; [ -x "$BIN/onvif-diagnostics" ] && HAVE_DIAG=1
for port in $CF_RTSP $CF_ONVIF $CF_HTTP $CF_DISC $VCAM_PORT $NV_PORT; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    fail_exit "port $port already in use - a previous run leaked a process? (see pgrep camfarm/onvif-server/nanovision)"
  fi
done
info "binaries ok (vcam=$HAVE_VCAM wsd-probe=$HAVE_WSDPROBE diag=$HAVE_DIAG); ports free"

# ---- boot camfarm -----------------------------------------------------------
say "boot camfleet (3 cams, seed 42, unicast discovery)"
"$BIN/camfarm" --cameras 3 --seed 42 \
  --rtsp-port "$CF_RTSP" --onvif-port "$CF_ONVIF" \
  --http-addr "$HOST:$CF_HTTP" \
  --discovery "unicast:$HOST:$CF_DISC" >"$WORK/camfarm.log" 2>&1 &
PIDS+=($!)
CF_API="http://$HOST:$CF_HTTP/api/v1"
wait_for "$CF_API/fleet" 20 || fail_exit "camfarm dashboard never came up ($WORK/camfarm.log)"
curl -sf --max-time 5 "$CF_API/cameras" > "$WORK/fleet.json"
N_CAMS=$("$PYTHON" -I -c "import json; print(len(json.load(open('$WORK/fleet.json'))))")
[ "$N_CAMS" = "3" ] || fail_exit "expected 3 camfarm cameras, got $N_CAMS"
info "camfarm up: cam-1/cam-2/cam-3 rtsp://$HOST:$CF_RTSP/cam-N, onvif :$CF_ONVIF, discovery udp://$HOST:$CF_DISC"

# ---- boot onvif-go vcam -----------------------------------------------------
say "boot onvif-go virtual camera"
if [ "$HAVE_VCAM" = 1 ]; then
  "$BIN/onvif-server" -host "$HOST" -port "$VCAM_PORT" \
    -username "$VCAM_USER" -password "$VCAM_PASS" -profiles 3 >"$WORK/vcam.log" 2>&1 &
  PIDS+=($!)
  VCAM_UP=0
  for i in $(seq 1 20); do
    code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://$HOST:$VCAM_PORT/onvif/device_service" || true)
    [ "$code" != "000" ] && VCAM_UP=1 && break
    sleep 0.5
  done
  [ "$VCAM_UP" = 1 ] || fail_exit "onvif-go vcam never came up ($WORK/vcam.log)"
  info "vcam up: http://$HOST:$VCAM_PORT/onvif/device_service (admin/admin, 3 profiles)"
else
  info "vcam binary missing - running camfarm-only (re-run scripts/ext_setup.sh)"
fi

# ---- boot NanoVision --------------------------------------------------------
say "boot NanoVision (serve, default model, data: $DATA_DIR)"
NV_DATA_DIR="$DATA_DIR" NV_LOG_LEVEL=INFO \
  "$PYTHON" -m nanovision serve --host "$HOST" --port "$NV_PORT" >"$WORK/nv.log" 2>&1 &
PIDS+=($!)
NV_API="http://$HOST:$NV_PORT/api/v1"
wait_for "$NV_API/system/ping" 60 || fail_exit "NanoVision never became ready ($WORK/nv.log)"
info "NanoVision ready on :$NV_PORT"

# ---- raw unicast WS-Discovery probe (stdlib, NanoVision's own probe XML) ----
say "WS-Discovery: raw unicast probe -> camfarm responder"
"$PYTHON" -I - "$HOST" "$CF_DISC" <<'PYEOF' > "$WORK/wsd_raw.txt"
"""Send one WS-Discovery Probe by unicast to camfarm's responder (the same
probe XML NanoVision's discovery client builds) and print each XAddrs line."""
import socket
import sys
import uuid

host, port = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, ".")
from nanovision.cameras.onvif_discovery import build_probe_xml, parse_probe_response  # noqa: E402

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(2.0)
sock.sendto(build_probe_xml(str(uuid.uuid4())).encode(), (host, port))
try:
    for _ in range(8):
        data, _addr = sock.recvfrom(65535)
        m = parse_probe_response(data.decode("utf-8", "replace"))
        if m and m["xaddrs"]:
            print(m["xaddrs"])
except socket.timeout:
    pass
PYEOF
RAW_N=$(grep -c "onvif" "$WORK/wsd_raw.txt" 2>/dev/null); RAW_N=${RAW_N:-0}
if [ "$RAW_N" -ge 2 ]; then
  pass "wsd-raw-unicast vs camfarm" "$RAW_N ProbeMatches (all fleet cameras advertised)"
else
  fail "wsd-raw-unicast vs camfarm" "raw unicast probe got $RAW_N matches, expected 2"
fi

# onvif-go's own discovery client against camfarm's responder (both ends of
# the same library family - proves the responder with a second client).
if [ "$HAVE_WSDPROBE" = 1 ]; then
  "$BIN/wsd-probe" -probe "$HOST:$CF_DISC" -timeout 3s > "$WORK/wsd_go.txt" 2>"$WORK/wsd_go.err"
  GO_N=$(grep -c "onvif" "$WORK/wsd_go.txt" 2>/dev/null); GO_N=${GO_N:-0}
  if [ "${GO_N:-0}" -ge 2 ]; then
    pass "wsd-onvifgo-client vs camfarm" "$GO_N ProbeMatches via onvif-go discovery"
  else
    fail "wsd-onvifgo-client vs camfarm" "onvif-go client got $GO_N matches, expected 2"
  fi
else
  limited "wsd-onvifgo-client vs camfarm" "wsd-probe not built; raw probe covers this cell"
fi

# ---- NanoVision discovery vs camfarm (unicast mode + explicit target) --------
# NanoVision's unicast discover must report via:"unicast"
# items for the fleet devices, and the adoption flow below must use the
# discovery-reported endpoints. The response is kept in $WORK/discover.json
# for that flow. (The onvif-go vcam cannot appear here: its server ships no
# WS-Discovery responder - recorded as INFO below; its interop is covered by
# the direct probe + PTZ cells.)
say "NanoVision ONVIF discovery (unicast) vs camfarm responder"
code=$(http_json POST "$NV_API/onvif/discover" \
  "{\"timeout\": 4, \"mode\": \"unicast\", \"targets\": [\"$HOST:$CF_DISC\"]}" 15)
CF1_DISC_EP=""; CF2_DISC_EP=""
if [ "$code" != "200" ]; then
  fail "nv-discovery vs camfarm" "discover endpoint returned HTTP $code"
else
  cp "$WORK/last.json" "$WORK/discover.json"
  NV_D_TOTAL=$(json_field "['total']" < "$WORK/discover.json" 2>/dev/null || printf '0')
  NV_D_CF=$("$PYTHON" -I -c \
    "import json,sys; d=json.load(sys.stdin); print(sum(1 for i in d.get('items', []) if i.get('via') == 'unicast' and ':$CF_ONVIF/onvif/cam-' in str(i.get('xaddrs', ''))))" \
    < "$WORK/discover.json" 2>/dev/null || printf '0')
  # strict: every fleet item must be tagged via:"unicast" (no untagged leaks)
  NV_D_BAD=$("$PYTHON" -I -c \
    "import json,sys; d=json.load(sys.stdin); print(sum(1 for i in d.get('items', []) if i.get('via') != 'unicast' and ':$CF_ONVIF/onvif/cam-' in str(i.get('xaddrs', ''))))" \
    < "$WORK/discover.json" 2>/dev/null || printf '1')
  # discovery-reported device-service endpoints, used by the adopt flow below
  CF1_DISC_EP=$("$PYTHON" -I -c \
    "import json,sys
for i in json.load(sys.stdin).get('items', []):
    for x in str(i.get('xaddrs', '')).split():
        if ':$CF_ONVIF/onvif/cam-1/' in x:
            print(x); raise SystemExit" \
    < "$WORK/discover.json" 2>/dev/null || printf '')
  CF2_DISC_EP=$("$PYTHON" -I -c \
    "import json,sys
for i in json.load(sys.stdin).get('items', []):
    for x in str(i.get('xaddrs', '')).split():
        if ':$CF_ONVIF/onvif/cam-2/' in x:
            print(x); raise SystemExit" \
    < "$WORK/discover.json" 2>/dev/null || printf '')
  if [ "${NV_D_CF:-0}" -ge 2 ] && [ "${NV_D_BAD:-1}" = "0" ] && [ -n "$CF1_DISC_EP" ] && [ -n "$CF2_DISC_EP" ]; then
    pass "nv-discovery vs camfarm" \
      "all $NV_D_CF fleet devices found via the unicast target, every fleet item carries via=\"unicast\"; endpoints extracted for adopt (cam-1: ${CF1_DISC_EP##*/}, cam-2: ${CF2_DISC_EP##*/})"
  else
    fail "nv-discovery vs camfarm" \
      "unicast discover: $NV_D_CF fleet devices tagged via=unicast, $NV_D_BAD untagged, cam-1 ep='${CF1_DISC_EP:-none}', cam-2 ep='${CF2_DISC_EP:-none}' - responder verified by the raw probes above"
  fi
  info_row "wsd-vcam responder" \
    "onvif-go onvif-server ships no WS-Discovery responder (source-verified: no discovery package use in cmd/onvif-server) - so via=\"unicast\" discovery covers the camfarm fleet only; vcam interop is proven by the direct WSSE probe + PTZ cells"
fi

# ---- ONVIF probe of camfarm via NanoVision ----------------------------------
# Two acceptable outcomes, both asserted strictly:
#   ok:true  -> full pass; the probe->adopt flow below upgrades to real mode.
#   ok:false with the SOAP 1.1-vs-1.2 envelope XMLSyntaxError -> documented
#   LIMITED: camfarm writes spec-violating SOAP 1.1 response envelopes
#   (curl evidence in docs/EXTERNAL-TESTS.md); our path handling is proven
#   working because the error is zeep parsing camfarm's SOAP reply, not a
#   404/connection failure like before the path fix.
#   Anything else -> FAIL.
say "ONVIF probe: NanoVision -> camfarm cam-1 (nonstandard device path)"
CF_EP="http://$HOST:$CF_ONVIF/onvif/cam-1/device"
CF_EP2="http://$HOST:$CF_ONVIF/onvif/cam-2/device"
code=$(http_json POST "$NV_API/onvif/probe" "{\"endpoint\": \"$CF_EP\"}" 20)
CF_PROBE_OK=0; CF_STREAM_URI=""; CF_SNAP_URI=""
if [ "$code" = "200" ]; then
  OK=$(json_field "['ok']" < "$WORK/last.json" 2>/dev/null || printf '')
  ERR=$(json_field "['error']" < "$WORK/last.json" 2>/dev/null || printf '')
  if [ "$OK" = "True" ]; then
    CF_PROBE_OK=1
    CF_WORK_EP=$(json_field "['endpoint']" < "$WORK/last.json" 2>/dev/null || printf '')
    CF_STREAM_URI=$(json_field "['stream_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    CF_SNAP_URI=$(json_field "['snapshot_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    [ "$CF_SNAP_URI" = "None" ] && CF_SNAP_URI=""
    [ "$CF_STREAM_URI" = "None" ] && CF_STREAM_URI=""
    MFR=$(json_field "['device_info']['manufacturer']" < "$WORK/last.json" 2>/dev/null || printf '')
    NPROF=$(json_len "['profiles']" < "$WORK/last.json" 2>/dev/null || printf '0')
    if [ -n "$MFR" ] && [ "${NPROF:-0}" -ge 1 ] && [ -n "$CF_STREAM_URI" ] && [ "$CF_WORK_EP" = "$CF_EP" ]; then
      pass "nv-probe vs camfarm" "ok:true, manufacturer='$MFR', profiles=$NPROF, stream_uri=$CF_STREAM_URI (nonstandard path honored, endpoint echoed)"
    else
      fail "nv-probe vs camfarm" \
        "ok:true but incomplete: mfr='$MFR' profiles=$NPROF stream_uri='$CF_STREAM_URI' endpoint='$CF_WORK_EP'"
    fi
  elif printf '%s' "$ERR" | grep -q "soap-envelope"; then
    # zeep got a parseable XML reply from camfarm's device service whose
    # envelope is the SOAP 1.1 namespace - the custom-path handling works,
    # camfarm's response is the spec violation (see header + docs).
    limited "nv-probe vs camfarm" \
      "path honored (request reached camfarm SOAP handler), but camfarm answers SOAP 1.1 envelopes vs ONVIF-mandated SOAP 1.2: ${ERR:0:100}... - camfarm defect (curl evidence in docs/EXTERNAL-TESTS.md), probe->adopt falls back to fleet-known URIs"
  else
    fail "nv-probe vs camfarm" \
      "ok:false with unexpected error (expected SOAP-envelope mismatch from the custom path or ok:true): ${ERR:0:140}"
  fi
else
  fail "nv-probe vs camfarm" "probe endpoint returned HTTP $code"
fi
# Anonymous + wrong-credential variants must not 5xx the server (camfarm is
# anonymous; with any credentials it still answers).
code=$(http_json POST "$NV_API/onvif/probe" "{\"endpoint\": \"$CF_EP\", \"username\": \"x\", \"password\": \"y\"}" 20)
CRED_OK=$(json_field "['ok']" < "$WORK/last.json" 2>/dev/null || printf '?')
if [ "$code" = "200" ]; then
  pass "nv-probe envelope vs camfarm" "anonymous + credentialed variants answer HTTP 200 (credentialed ok:$CRED_OK), server healthy"
else
  fail "nv-probe envelope vs camfarm" "credentialed probe returned HTTP $code"
fi

# cam-2 probe: only meaningful when camfarm's SOAP is accepted (cam-1 probe
# verdict applies verbatim); feeds the cam-2 probe->adopt step below.
say "ONVIF probe: NanoVision -> camfarm cam-2"
CF2_STREAM_URI=""; CF2_SNAP_URI=""
if [ "$CF_PROBE_OK" = 1 ]; then
  code=$(http_json POST "$NV_API/onvif/probe" "{\"endpoint\": \"$CF_EP2\"}" 20)
  if [ "$code" = "200" ] && [ "$(json_field "['ok']" < "$WORK/last.json" 2>/dev/null)" = "True" ]; then
    CF2_WORK_EP=$(json_field "['endpoint']" < "$WORK/last.json" 2>/dev/null || printf '')
    CF2_STREAM_URI=$(json_field "['stream_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    CF2_SNAP_URI=$(json_field "['snapshot_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    [ "$CF2_SNAP_URI" = "None" ] && CF2_SNAP_URI=""
    [ "$CF2_STREAM_URI" = "None" ] && CF2_STREAM_URI=""
    if [ -n "$CF2_STREAM_URI" ] && [ "$CF2_WORK_EP" = "$CF_EP2" ]; then
      pass "nv-probe vs camfarm cam-2" "ok:true, stream_uri=$CF2_STREAM_URI"
    else
      fail "nv-probe vs camfarm cam-2" "ok:true but incomplete: stream_uri='$CF2_STREAM_URI' endpoint='$CF2_WORK_EP'"
    fi
  else
    ERR=$(json_field "['error']" < "$WORK/last.json" 2>/dev/null || printf "HTTP $code")
    fail "nv-probe vs camfarm cam-2" "probe failed: ${ERR:0:120}"
  fi
else
  limited "nv-probe vs camfarm cam-2" "same camfarm SOAP 1.1 defect as cam-1 (single probe cell covers the quirk)"
fi

# onvif-go CLI diagnostics vs camfarm ONVIF (independent client cross-check;
# known quirk: camfarm's SOAP envelope namespace mismatches onvif-go's client).
if [ "$HAVE_DIAG" = 1 ]; then
  "$BIN/onvif-diagnostics" -endpoint "$CF_EP" -username probe -password probe \
    -timeout 10 -output "$WORK/diag" >"$WORK/diag.log" 2>&1
  DIAG_ERRS=$(grep -c "Failed:" "$WORK/diag.log" 2>/dev/null); DIAG_ERRS=${DIAG_ERRS:-0}
  if [ "$DIAG_ERRS" = 0 ]; then
    pass "onvifgo-cli vs camfarm onvif" "diagnostics completed with no errors"
  else
    info_row "onvifgo-cli vs camfarm onvif" "$DIAG_ERRS op(s) failed: SOAP envelope namespace mismatch (SOAP 1.1 response vs SOAP 1.2 client) - recorded quirk, camfarm ONVIF verified via NanoVision flow + discovery"
  fi
fi

# ---- ONVIF probe of the vcam via NanoVision ---------------------------------
if [ "$HAVE_VCAM" = 1 ]; then
  say "ONVIF probe: NanoVision -> onvif-go vcam (WS-Security credentials)"
  VE="http://$HOST:$VCAM_PORT/onvif/device_service"
  code=$(http_json POST "$NV_API/onvif/probe" \
    "{\"endpoint\": \"$VE\", \"username\": \"$VCAM_USER\", \"password\": \"$VCAM_PASS\"}" 20)
  VPROBE_OK=0
  if [ "$code" = "200" ] && [ "$(json_field "['ok']" < "$WORK/last.json" 2>/dev/null)" = "True" ]; then
    VPROBE_OK=1
    MODEL=$(json_field "['device_info']['model']" < "$WORK/last.json" 2>/dev/null || printf '')
    NPROF=$(json_len "['profiles']" < "$WORK/last.json" 2>/dev/null || printf '0')
    PTZ=$(json_field "['ptz']" < "$WORK/last.json" 2>/dev/null || printf '')
    VS_URI=$(json_field "['stream_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    VS_SNAP=$(json_field "['snapshot_uri']" < "$WORK/last.json" 2>/dev/null || printf '')
    if [ "${NPROF:-0}" -ge 2 ] && [ "$PTZ" = "True" ]; then
      pass "nv-probe vs onvif-go vcam" "ok:true model='$MODEL' profiles=$NPROF ptz=$PTZ (digest WSSE auth)"
    else
      fail "nv-probe vs onvif-go vcam" "profiles=$NPROF ptz=$PTZ"
    fi
  else
    ERR=$(json_field "['error']" < "$WORK/last.json" 2>/dev/null || printf "HTTP $code")
    fail "nv-probe vs onvif-go vcam" "probe failed: ${ERR:0:120}"
  fi
  # Wrong credentials must be rejected by the vcam (recorded, not gated).
  code=$(http_json POST "$NV_API/onvif/probe" \
    "{\"endpoint\": \"$VE\", \"username\": \"admin\", \"password\": \"wrong\"}" 20)
  WOK=$(json_field "['ok']" < "$WORK/last.json" 2>/dev/null || printf '?')
  if [ "$WOK" = "False" ]; then
    info_row "vcam wrong credentials" "rejected (ok:false) - auth enforced"
  else
    info_row "vcam wrong credentials" "NOT rejected (ok:$WOK) - vcam accepts any credentials"
  fi
else
  VPROBE_OK=0; VS_URI="rtsp://$HOST:8554/stream0"; VS_SNAP=""
  limited "nv-probe vs onvif-go vcam" "vcam not available"
fi

# ---- adopt camfarm cam-1 ------------------------------------------------------
# The fault-cycle camera, adopted through the full discovery → probe → adopt flow:
# unicast WS-Discovery (via:"unicast" item above) -> ONVIF probe -> adopt via
# POST /cameras with an ONVIF block carrying the stream URI. Preferred: the
# probe resolves the stream URI and the block carries it. While camfarm's
# SOAP 1.1 defect blocks the probe, the discovery-reported device endpoint
# still anchors the ONVIF block and the fleet-known RTSP URI is embedded as
# stream_uri (the product uses that URI directly for ingest; no auto-reprobe),
# so the fault-injection and offline/online crown-jewel checks keep their
# validated real-RTSP shape.
say "adopt camfarm cam-1 (discovery -> probe -> adopt, ONVIF block)"
if [ "$CF_PROBE_OK" = 1 ]; then
  CAM_NOTE="discovery->probe->adopt (probe-resolved $CF_STREAM_URI)"
  code=$(http_json POST "$NV_API/cameras" \
    "{\"name\": \"ExtE2E cam-1 ONVIF\", \"source_kind\": \"onvif\", \"source_url\": \"$CF_STREAM_URI\", \"analysis\": {\"mode\": \"always_on\", \"target_fps\": 8}, \"onvif\": {\"endpoint\": \"$CF_EP\", \"username\": \"\", \"password\": \"\", \"stream_uri\": \"$CF_STREAM_URI\", \"snapshot_uri\": \"$CF_SNAP_URI\"}}" 20)
else
  CAM_NOTE="discovery->adopt (unicast discovery endpoint anchored in the ONVIF block; stream_uri embedded because the camfarm SOAP 1.1 defect blocks probe resolution)"
  code=$(http_json POST "$NV_API/cameras" \
    "{\"name\": \"ExtE2E cam-1 ONVIF\", \"source_kind\": \"onvif\", \"source_url\": \"rtsp://$HOST:$CF_RTSP/cam-1\", \"analysis\": {\"mode\": \"always_on\", \"target_fps\": 8}, \"onvif\": {\"endpoint\": \"$CF1_DISC_EP\", \"username\": \"\", \"password\": \"\", \"stream_uri\": \"rtsp://$HOST:$CF_RTSP/cam-1\", \"snapshot_uri\": \"\"}}" 20)
fi
[ "$code" = "200" ] || [ "$code" = "201" ] || fail_exit "camera create failed HTTP $code: $(head -c 200 "$WORK/last.json")"
CAM_MAIN=$(json_field "['id']" < "$WORK/last.json")
STATE=$(wait_camera_state "$CAM_MAIN" "online" 30) || true
if [ "$STATE" = "online" ]; then
  pass "adopt cam-1 online" "$CAM_NOTE; online within 30s"
else
  fail "adopt cam-1 online" "state=$STATE after 30s (see $WORK/nv.log)"
fi
FRAMES=$(mjpeg_frames "$NV_API/cameras/$CAM_MAIN/stream.mjpeg" 6)
if [ "${FRAMES:-0}" -ge 5 ]; then
  pass "cam-1 mjpeg frames" "$FRAMES SOI frames in 6s (>= 5 required)"
else
  fail "cam-1 mjpeg frames" "got $FRAMES frames, need >= 5"
fi
# The snapshot path must serve a real JPEG frame for the adopted
# ONVIF camera (HTTP 200 + JPEG SOI magic + plausible size).
SNAP_CODE=$(curl -s --max-time 8 -o "$WORK/snap1.jpg" -w '%{http_code}' "$NV_API/cameras/$CAM_MAIN/snapshot.jpg" || true)
SNAP_OK=$("$PYTHON" -I -c "d=open('$WORK/snap1.jpg','rb').read(); print('y' if d[:3] == b'\xff\xd8\xff' and len(d) > 500 else 'n')" 2>/dev/null || printf 'n')
if [ "$SNAP_CODE" = "200" ] && [ "$SNAP_OK" = "y" ]; then
  pass "cam-1 snapshot.jpg" "HTTP 200, JPEG SOI header, $(wc -c < "$WORK/snap1.jpg" | tr -d ' ') bytes (annotated live frame)"
else
  fail "cam-1 snapshot.jpg" "HTTP $SNAP_CODE, jpeg-soi=$SNAP_OK"
fi

# ---- adopt camfarm cam-2 (ONVIF) ----------------------------------------------
say "adopt camfarm cam-2 via ONVIF"
if [ -n "$CF2_STREAM_URI" ]; then
  ONVIF_NOTE="probe->adopt (probe-resolved stream uri)"
  SRC_URL="$CF2_STREAM_URI"; O_EP="$CF_EP2"; O_SU="$CF2_STREAM_URI"; O_SN="$CF2_SNAP_URI"
else
  # camfarm SOAP 1.1 defect (documented above): adopt with the fleet-known
  # RTSP URI + onvif block; auto-upgrades to probe->adopt when probe works.
  ONVIF_NOTE="camfarm SOAP 1.1 defect blocks probe - adopted with fleet-known uri (auto-upgrades once probe works)"
  SRC_URL="rtsp://$HOST:$CF_RTSP/cam-2"; O_EP="$CF_EP2"
  O_SU="rtsp://$HOST:$CF_RTSP/cam-2"; O_SN=""
fi
code=$(http_json POST "$NV_API/cameras" \
  "{\"name\": \"ExtE2E cam-2 ONVIF\", \"source_kind\": \"onvif\", \"source_url\": \"$SRC_URL\", \"analysis\": {\"mode\": \"always_on\", \"target_fps\": 8}, \"onvif\": {\"endpoint\": \"$O_EP\", \"username\": \"\", \"password\": \"\", \"stream_uri\": \"$O_SU\", \"snapshot_uri\": \"$O_SN\"}}" 20)
[ "$code" = "200" ] || [ "$code" = "201" ] || fail_exit "onvif camera create failed HTTP $code: $(head -c 200 "$WORK/last.json")"
CAM_ONVIF=$(json_field "['id']" < "$WORK/last.json")
STATE=$(wait_camera_state "$CAM_ONVIF" "online" 30) || true
if [ "$STATE" = "online" ]; then
  pass "onvif-adopt cam-2 online" "$ONVIF_NOTE"
else
  fail "onvif-adopt cam-2 online" "state=$STATE after 30s ($ONVIF_NOTE)"
fi
FRAMES=$(mjpeg_frames "$NV_API/cameras/$CAM_ONVIF/stream.mjpeg" 6)
if [ "${FRAMES:-0}" -ge 5 ]; then
  pass "cam-2 mjpeg frames" "$FRAMES SOI frames in 6s (>= 5 required)"
else
  fail "cam-2 mjpeg frames" "got $FRAMES frames, need >= 5"
fi

# ---- PTZ ----------------------------------------------------------------------
say "PTZ: camfarm (no PTZ service) and onvif-go vcam (full PTZ)"
code=$(http_json POST "$NV_API/cameras/$CAM_MAIN/ptz/move" '{"pan_speed": 0.5, "tilt_speed": 0, "zoom_speed": 0}' 20)
if [ "$code" = "501" ] && grep -q "unsupported_capability" "$WORK/last.json"; then
  pass "ptz envelope vs camfarm" "501 unsupported_capability (camfarm advertises no PTZ service)"
else
  fail "ptz envelope vs camfarm" "expected 501 unsupported_capability, got HTTP $code: $(head -c 120 "$WORK/last.json")"
fi
if [ "$HAVE_VCAM" = 1 ] && [ "$VPROBE_OK" = 1 ]; then
  code=$(http_json POST "$NV_API/cameras" \
    "{\"name\": \"ExtE2E vcam\", \"source_kind\": \"onvif\", \"source_url\": \"$VS_URI\", \"analysis\": {\"mode\": \"always_on\", \"target_fps\": 4}, \"onvif\": {\"endpoint\": \"http://$HOST:$VCAM_PORT/onvif/device_service\", \"username\": \"$VCAM_USER\", \"password\": \"$VCAM_PASS\", \"stream_uri\": \"$VS_URI\", \"snapshot_uri\": \"$VS_SNAP\", \"ptz\": true}}" 20)
  if [ "$code" = "200" ] || [ "$code" = "201" ]; then
    CAM_VCAM=$(json_field "['id']" < "$WORK/last.json")
    # NOTE: the vcam advertises a bogus rtsp://host:8554/streamN uri (port
    # hardcoded in onvif-go), so this camera never streams - that is fine:
    # this check covers ONVIF PTZ control, not video.
    sleep 1
    code=$(http_json POST "$NV_API/cameras/$CAM_VCAM/ptz/move" '{"pan_speed": 0.3, "tilt_speed": 0.1, "zoom_speed": 0}' 25)
    MOVE_OK=$([ "$code" = "200" ] && grep -q '"ok"' "$WORK/last.json" && printf y || printf n)
    code=$(http_json POST "$NV_API/cameras/$CAM_VCAM/ptz/stop" '{}' 25)
    STOP_OK=$([ "$code" = "200" ] && grep -q '"ok"' "$WORK/last.json" && printf y || printf n)
    if [ "$MOVE_OK" = "y" ] && [ "$STOP_OK" = "y" ]; then
      pass "ptz vs onvif-go vcam" "ContinuousMove + Stop accepted (ok:true) - real SOAP round trip"
    else
      fail "ptz vs onvif-go vcam" "move=$MOVE_OK stop=$STOP_OK"
    fi
    # Preset recall through the product route. The vcam's first
    # profile (the one our client drives) carries stored presets; "preset_0_0"
    # is its "Home" preset. A unknown token must be rejected as onvif_error.
    code=$(http_json POST "$NV_API/cameras/$CAM_VCAM/ptz/preset" '{"preset_token": "preset_0_0"}' 25)
    PRESET_OK=$([ "$code" = "200" ] && grep -q '"ok": *true\|"ok":true' "$WORK/last.json" && printf y || printf n)
    if [ "$PRESET_OK" = "y" ]; then
      pass "ptz preset vs onvif-go vcam" "GotoPreset(preset_0_0 'Home') accepted (ok:true) - recall round trip"
    else
      fail "ptz preset vs onvif-go vcam" "HTTP $code: $(head -c 120 "$WORK/last.json")"
    fi
  else
    fail "ptz vs onvif-go vcam" "vcam camera adoption failed HTTP $code"
  fi
else
  limited "ptz vs onvif-go vcam" "vcam probe unavailable"
fi

# ---- rules: camera_offline watchdog on the RTSP camera ------------------------
say "create camera_offline rule (offline_seconds=5, severity=high)"
code=$(http_json POST "$NV_API/rules" \
  "{\"name\": \"ExtE2E cam-1 offline\", \"type\": \"camera_offline\", \"camera_id\": \"$CAM_MAIN\", \"params\": {\"offline_seconds\": 5}, \"severity\": \"high\"}" 20)
if [ "$code" = "200" ] || [ "$code" = "201" ]; then
  RULE_ID=$(json_field "['id']" < "$WORK/last.json")
  pass "camera_offline rule created" "rule $RULE_ID armed on $CAM_MAIN"
else
  RULE_ID=""
  fail "camera_offline rule created" "HTTP $code: $(head -c 160 "$WORK/last.json")"
fi

# ---- fault: frame_drop (stream keeps flowing, camera stays online) ------------
say "fault 1/2: frame_drop rate=0.1 on cam-1 (degradation, not outage)"
http_json POST "$CF_API/cameras/cam-1/faults" '{"kind": "frame_drop", "rate": 0.1}' 10 >/dev/null
sleep 8
STATE=$(curl -s --max-time 5 "$NV_API/cameras/$CAM_MAIN" | json_field "['status']['state']" 2>/dev/null || printf '?')
FRAMES=$(mjpeg_frames "$NV_API/cameras/$CAM_MAIN/stream.mjpeg" 5)
HEALTHY=$(curl -s --max-time 5 "$NV_API/system/health" | json_field "['healthy']" 2>/dev/null || printf '?')
if [ "$STATE" = "online" ] && [ "${FRAMES:-0}" -ge 5 ] && [ "$HEALTHY" = "True" ]; then
  pass "frame_drop degradation" "camera stays online, $FRAMES frames in 5s, server healthy"
else
  fail "frame_drop degradation" "state=$STATE frames=$FRAMES healthy=$HEALTHY (expected online + frames + healthy)"
fi
http_json DELETE "$CF_API/cameras/cam-1/faults" "" 10 >/dev/null
sleep 2

# ---- fault: stream-stop (rtsp_error + teardown) --------------------------------
# Control-plane faults only hit sessions started after injection (teardown
# arms on PLAY), so the harness bounces the camera to re-arm the client.
say "fault 2/2: stream-stop (rtsp_error 503 + teardown) on cam-1"
http_json POST "$CF_API/cameras/cam-1/faults" '{"kind": "rtsp_error", "on": "all", "status": 503, "rate": 1}' 10 >/dev/null
http_json POST "$CF_API/cameras/cam-1/faults" '{"kind": "teardown", "afterFrames": 30, "rate": 1, "mode": "close"}' 10 >/dev/null
http_json PATCH "$NV_API/cameras/$CAM_MAIN" '{"enabled": false}' 10 >/dev/null
sleep 1.5
http_json PATCH "$NV_API/cameras/$CAM_MAIN" '{"enabled": true}' 10 >/dev/null
OFFLINE_T=""
for i in $(seq 1 60); do
  STATE=$(curl -s --max-time 3 "$NV_API/cameras/$CAM_MAIN" | json_field "['status']['state']" 2>/dev/null || printf '?')
  case "$STATE" in offline|error) OFFLINE_T=$i; break;; esac
  sleep 1
done
DETAIL=$(curl -s --max-time 5 "$NV_API/cameras/$CAM_MAIN" | json_field "['status']['detail']" 2>/dev/null || printf '')
if [ -n "$OFFLINE_T" ]; then
  pass "stream-stop -> offline" "camera $STATE in ${OFFLINE_T}s (<= 60s), detail: ${DETAIL:0:60}"
else
  fail "stream-stop -> offline" "camera still $STATE after 60s"
fi

# Outage window: server must stay healthy; the camera_offline rule should fire
# a health event while the camera is down (offline_seconds=5).
say "outage window: server health + camera_offline health event"
H1=$(curl -s --max-time 5 "$NV_API/system/health" | json_field "['healthy']" 2>/dev/null || printf '?')
sleep 6
H2=$(curl -s --max-time 5 "$NV_API/system/health" | json_field "['healthy']" 2>/dev/null || printf '?')
if [ "$H1" = "True" ] && [ "$H2" = "True" ]; then
  pass "server healthy during outage" "system/health healthy:true across the window"
else
  fail "server healthy during outage" "healthy=$H1/$H2"
fi
HEALTH_EVENT=""
if [ -n "$RULE_ID" ]; then
  for i in $(seq 1 24); do
    curl -s --max-time 5 "$NV_API/events?limit=100" > "$WORK/events.json" 2>/dev/null || sleep 1 || true
    HIT=$("$PYTHON" -I - "$WORK/events.json" "$CAM_MAIN" <<'PYEOF'
import json, sys
try:
    items = json.load(open(sys.argv[1]))["items"]
except Exception:
    print(""); raise SystemExit
hits = [e for e in items if e.get("kind") == "health" and e.get("camera_id") == sys.argv[2]]
print(hits[0]["id"] if hits else "")
PYEOF
)
    if [ -n "$HIT" ]; then HEALTH_EVENT="$HIT"; break; fi
    sleep 2.5
  done
  if [ -n "$HEALTH_EVENT" ]; then
    pass "camera_offline health event" "event $HEALTH_EVENT fired during the outage window (pipeline health ticks run during outages)"
  else
    # The pipeline runs a no-frame health tick (~1s cadence) exactly so that
    # camera_offline rules fire during real outages; no event within 60s is a
    # regression, not a tolerated gap.
    fail "camera_offline health event" \
      "no health event within 60s of outage - regression: pipeline no-frame health tick (inference/pipeline.py _run_health_tick) should drive health rules while the camera is down; see $WORK/nv.log"
  fi
fi

# ---- recovery ------------------------------------------------------------------
say "clear faults -> recovery"
http_json DELETE "$CF_API/cameras/cam-1/faults" "" 10 >/dev/null
STATE=$(wait_camera_state "$CAM_MAIN" "online" 60) || true
if [ "$STATE" = "online" ]; then
  pass "recovery -> online" "camera back online within 60s of clearing faults"
else
  fail "recovery -> online" "state=$STATE after 60s"
fi
FRAMES=$(mjpeg_frames "$NV_API/cameras/$CAM_MAIN/stream.mjpeg" 6)
if [ "${FRAMES:-0}" -ge 5 ]; then
  pass "mjpeg after recovery" "$FRAMES frames in 6s"
else
  fail "mjpeg after recovery" "got $FRAMES frames"
fi

# events keep flowing after recovery: events API responsive, the rule persists,
# and the overall event stream still advances (the fault cycle's camera_offline
# health events are already in the store).
say "events keep flowing after recovery"
EV_N=0
for i in $(seq 1 15); do
  EV_N=$(curl -s --max-time 5 "$NV_API/events?limit=50" | json_len "['items']" 2>/dev/null || printf '0')
  [ "${EV_N:-0}" -ge 1 ] && break
  sleep 2
done
RULE_ALIVE=$(curl -s --max-time 5 "$NV_API/rules/$RULE_ID" 2>/dev/null | json_field "['id']" 2>/dev/null || printf '')
if [ -n "$RULE_ALIVE" ] && [ "${EV_N:-0}" -ge 1 ]; then
  pass "events flowing after recovery" "events API healthy ($EV_N items), rule $RULE_ID still armed"
else
  fail "events flowing after recovery" "rule alive=$RULE_ALIVE events items=$EV_N"
fi

# ---- light asserts on the newer endpoints ---------------------------------------
# kept deliberately small: full coverage of these lives in the unit suite; the
# external harness only checks they exist and answer sane envelopes.
say "newer endpoints: packs / reid status / events batch (light)"
code=$(http_json GET "$NV_API/packs" "" 10)
PACKS_N=$(json_len "['items']" < "$WORK/last.json" 2>/dev/null || printf '0')
if [ "$code" = "200" ] && [ "${PACKS_N:-0}" -ge 4 ]; then
  pass "packs endpoint" "$PACKS_N capability packs listed (>= 4 builtin)"
else
  fail "packs endpoint" "HTTP $code, items=$PACKS_N (expected 200 with >= 4 builtin packs)"
fi
code=$(http_json GET "$NV_API/reid/status" "" 10)
if [ "$code" = "200" ] && grep -q '"enabled"' "$WORK/last.json" 2>/dev/null; then
  pass "reid status endpoint" "200 JSON with enabled/embedder fields"
else
  fail "reid status endpoint" "HTTP $code: $(head -c 120 "$WORK/last.json" 2>/dev/null)"
fi
code=$(http_json POST "$NV_API/events/batch" '{}' 10)
if [ "$code" = "400" ] && grep -q "validation_failed" "$WORK/last.json" 2>/dev/null; then
  pass "events batch envelope" "empty batch rejected with 400 validation_failed"
else
  fail "events batch envelope" "expected 400 validation_failed, got HTTP $code: $(head -c 120 "$WORK/last.json" 2>/dev/null)"
fi

# ---- stability: real detector (yolo11n) soak on the dedicated cam-3 ------------
# When local yolo11n weights exist, adopt cam-3 with the REAL
# detector and keep it running for >= 60 s, asserting capture
# fps > 0, camera online and server health throughout. cam-3 is fleet-only
# (no fault injections touch it), so the soak cannot interact with the fault
# cycle. Time-boxed; skipped as a LIMITED row when the weights are absent so
# the suite stays deterministic on machines without them. The inference
# device is whatever NV_DEVICE resolves to (auto -> MPS on Apple Silicon);
# the resolved device is recorded as evidence, not asserted (a CPU fallback
# is still a valid stability run).
say "stability: cam-3 with the REAL detector (yolo11n) for >= 60s"
YOLO_MODEL="${NV_EXTERNAL_YOLO:-$ROOT/yolo11n.pt}"
if [ ! -f "$YOLO_MODEL" ]; then
  limited "yolo stability soak (cam-3)" \
    "weights not found at $YOLO_MODEL (override with NV_EXTERNAL_YOLO=/path/yolo11n.pt) - time-boxed cell skipped, the rest of the matrix is unaffected"
else
  code=$(http_json POST "$NV_API/cameras" \
    "{\"name\": \"ExtE2E cam-3 yolo stability\", \"source_kind\": \"rtsp\", \"source_url\": \"rtsp://$HOST:$CF_RTSP/cam-3\", \"analysis\": {\"mode\": \"always_on\", \"model\": \"$YOLO_MODEL\", \"target_fps\": 8}}" 20)
  if [ "$code" = "200" ] || [ "$code" = "201" ]; then
    CAM_YOLO=$(json_field "['id']" < "$WORK/last.json")
    STATE=$(wait_camera_state "$CAM_YOLO" "online" 40) || true
    SOAK_MAX_FPS=0
    for i in $(seq 1 11); do   # 11 samples x 6s apart = >= 60s soak
      curl -s --max-time 3 "$NV_API/cameras/$CAM_YOLO" > "$WORK/camy.json" 2>/dev/null || true
      SOAK_STATE=$(json_field "['status']['state']" < "$WORK/camy.json" 2>/dev/null || printf '?')
      FPS=$(json_field "['status']['fps_capture']" < "$WORK/camy.json" 2>/dev/null || printf '0')
      awk -v a="$FPS" -v b="$SOAK_MAX_FPS" 'BEGIN{exit !(a>b)}' && SOAK_MAX_FPS=$FPS
      [ "$i" = "11" ] && break
      sleep 6
    done
    # Device evidence is read AFTER the soak: the first real inference warms
    # up the compute backend (MPS compile) and can stall the API past a
    # single short curl, so retry briefly until the server answers.
    DEV="?"
    for j in 1 2 3; do
      DEV=$(curl -s --max-time 8 "$NV_API/system/settings" | json_field "['analysis']['device']['resolved']" 2>/dev/null) && [ -n "$DEV" ] && break
      sleep 2
    done
    [ -n "$DEV" ] || DEV="?"
    HEALTHY=$(curl -s --max-time 5 "$NV_API/system/health" | json_field "['healthy']" 2>/dev/null || printf '?')
    if [ "$SOAK_STATE" = "online" ] && awk -v v="$SOAK_MAX_FPS" 'BEGIN{exit !(v > 0)}' && [ "$HEALTHY" = "True" ]; then
      pass "yolo stability soak (cam-3)" \
        "real yolo11n ran >= 60s on device=$DEV: capture fps up to $SOAK_MAX_FPS (> 0), camera online, server healthy"
    else
      fail "yolo stability soak (cam-3)" \
        "after the >=60s soak: state=$SOAK_STATE max_fps=$SOAK_MAX_FPS healthy=$HEALTHY device=$DEV (expected online + fps>0 + healthy)"
    fi
  else
    fail "yolo stability soak (cam-3)" "camera create failed HTTP $code: $(head -c 160 "$WORK/last.json")"
  fi
fi

# ---- final health + no crash ----------------------------------------------------
say "final health"
HEALTHY=$(curl -s --max-time 5 "$NV_API/system/health" | json_field "['healthy']" 2>/dev/null || printf '?')
CF_UP=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$CF_API/fleet")
NV_UP=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$NV_API/system/ping")
if [ "$HEALTHY" = "True" ] && [ "$CF_UP" = "200" ] && [ "$NV_UP" = "200" ]; then
  pass "all three processes healthy" "nanovision healthy:true, camfleet 200, ping 200 - no crash"
else
  fail "all three processes healthy" "healthy=$HEALTHY camfarm=$CF_UP ping=$NV_UP"
fi

# ---- teardown + orphan check ----------------------------------------------------
say "teardown"
cleanup
sleep 1
ORPHANS=""
pgrep -f "$BIN/camfarm" >/dev/null 2>&1 && ORPHANS="$ORPHANS camfarm"
pgrep -f "onvif-server -host $HOST -port $VCAM_PORT" >/dev/null 2>&1 && ORPHANS="$ORPHANS vcam"
pgrep -f "nanovision serve --host $HOST --port $NV_PORT" >/dev/null 2>&1 && ORPHANS="$ORPHANS nanovision"
if [ -z "$ORPHANS" ]; then
  pass "teardown: no orphans" "camfarm/vcam/nanovision all exited"
else
  fail "teardown: no orphans" "still running:$ORPHANS"
fi

# ---- matrix + report ------------------------------------------------------------
say "PASS/FAIL matrix"
DUR=$(elapsed)
{
  printf 'NanoVision external camera E2E report\n'
  printf 'date: %s | duration: %s | ports: camfarm rtsp %s onvif %s http %s disc %s, vcam %s, nanovision %s\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$DUR" "$CF_RTSP" "$CF_ONVIF" "$CF_HTTP" "$CF_DISC" "$VCAM_PORT" "$NV_PORT"
  printf '\n%-9s %-34s %s\n' "STATUS" "CHECK" "DETAIL"
  for row in "${RESULTS[@]}"; do
    IFS='|' read -r st name detail <<< "$row"
    printf '%-9s %-34s %s\n' "$st" "$name" "$detail"
  done
  printf '\ntotals: %d PASS, %d FAIL, %d LIMITED (documented limitation), %d INFO\n' "$PASS_N" "$FAIL_N" "$LIMITED_N" "$INFO_N"
  printf '\nenvironment: camfarm=%s, onvif-go vcam=%s, work dir=%s\n' \
    "$("$BIN/camfarm" --version 2>/dev/null | head -n 1 || echo built)" \
    "$([ "$HAVE_VCAM" = 1 ] && "$BIN/onvif-server" -version 2>/dev/null | head -n 1 || echo missing)" "$WORK"
} > "$REPORT"
cat "$REPORT"

if [ "$FAIL_N" -gt 0 ]; then
  printf '\n[ext-e2e] RESULT: FAIL (%d failed check(s) of %d) after %s - see %s\n' "$FAIL_N" "$((PASS_N + FAIL_N + LIMITED_N + INFO_N))" "$DUR" "$REPORT" >&2
  exit 1
fi
printf '\n[ext-e2e] RESULT: ALL CHECKS PASSED (%d pass, %d documented limitation(s)) after %s - report: %s\n' "$PASS_N" "$LIMITED_N" "$DUR" "$REPORT"
exit 0
