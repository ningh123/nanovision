"""Process driver for the external camera test harness.

Boots and supervises the three E2E processes used by ``scripts/ext_e2e.sh``
and exposes the same assertions as small Python helpers, so
``tests/external/test_external_e2e.py`` can drive the identical scenario from
pytest:

- ``camfarm`` (``.external/bin/camfarm``): 3-camera synthetic fleet with real
  H.264 RTSP, an ONVIF device/media service, a unicast WS-Discovery responder
  and a dashboard API for fault injection.
- ``onvif-go`` virtual camera (``.external/bin/onvif-server``): an independent
  ONVIF implementation (device/media/PTZ, WS-Security auth) for cross-checking
  our client.
- NanoVision itself (``.venv/bin/nanovision serve``) on a throwaway data dir,
  running the default YOLO model (``NV_EXTERNAL_YOLO`` overrides the weights).

Everything here is stdlib-only (plus ``curl`` for MJPEG sampling, mirroring
the shell script). Nothing outside ``.external/`` and a temp dir is written.

Fixed ports (override via :data:`PORTS`): they are unlikely to collide and are
checked for being free before boot.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT_BIN = ROOT / ".external" / "bin"
PYTHON = ROOT / ".venv" / "bin" / "python"

HOST = "127.0.0.1"
PORTS = {
    "camfarm_rtsp": 8554,
    "camfarm_onvif": 8899,
    "camfarm_http": 8180,
    "camfarm_disc": 37020,
    "vcam": 8898,
    "nanovision": 8905,
}
VCAM_USER = "admin"
VCAM_PASS = "admin"
SEED = "42"
#: 3 fleet cameras: cam-1 (fault cycle), cam-2 (ONVIF adoption), cam-3 is
#: reserved for the real-detector stability soak so fault draws on cam-1
#: never interact with it.
CAMERAS = 3

#: Local yolo11n weights for the real-detector stability soak (override via
#: NV_EXTERNAL_YOLO); the soak tests skip gracefully when absent.
YOLO_MODEL = Path(os.environ.get("NV_EXTERNAL_YOLO", str(ROOT / "yolo11n.pt")))

ORPHAN_PATTERNS = {
    "camfarm": lambda: str(EXT_BIN / "camfarm"),
    "vcam": lambda: f"onvif-server -host {HOST} -port {PORTS['vcam']}",
    "nanovision": lambda: f"nanovision serve --host {HOST} --port {PORTS['nanovision']}",
}


class HarnessError(RuntimeError):
    """Raised when a boot step fails hard (the caller decides skip vs fail)."""


def binaries_present() -> tuple[bool, str]:
    """True when ext_setup.sh has produced the binaries we need."""
    camfarm = EXT_BIN / "camfarm"
    if not camfarm.is_file():
        return False, f"{camfarm} missing - run scripts/ext_setup.sh first"
    return True, "ok"


def ports_free() -> tuple[bool, str]:
    """True when every harness TCP port is unused (UDP discovery checked too)."""
    import contextlib

    busy: list[str] = []
    for name in ("camfarm_rtsp", "camfarm_onvif", "camfarm_http", "vcam", "nanovision"):
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            if s.connect_ex((HOST, PORTS[name])) == 0:
                busy.append(f"{name}:{PORTS[name]}")
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as s:
        with contextlib.suppress(OSError):
            s.bind((HOST, PORTS["camfarm_disc"]))
    if busy:
        return False, "ports already in use (another run or leaked process?): " + ", ".join(busy)
    return True, "ok"


class ExternalHarness:
    """Boot/supervise the external E2E processes and drive NanoVision's API."""

    def __init__(self, workdir: Path | None = None) -> None:
        self.workdir = Path(workdir) if workdir else Path(f"/tmp/nv-ext-pytest-{os.getpid()}")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.workdir / "nvdata"
        self.procs: list[subprocess.Popen] = []
        self.logs: dict[str, Path] = {}
        #: set by start_vcam(); False when the binary is missing (camfarm-only mode)
        self.vcam_available = False
        #: findings shared between tests in file order (probe results, adoption ids)
        self.notes: dict[str, object] = {}

    # -- process management --------------------------------------------------

    def _spawn(self, name: str, argv: list[str], env_extra: dict[str, str] | None = None) -> None:
        log = self.workdir / f"{name}.log"
        self.logs[name] = log
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        with log.open("w") as fh:
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        self.procs.append(proc)

    def start_camfarm(self) -> None:
        self._spawn(
            "camfarm",
            [
                str(EXT_BIN / "camfarm"),
                "--cameras", str(CAMERAS),
                "--seed", SEED,
                "--rtsp-port", str(PORTS["camfarm_rtsp"]),
                "--onvif-port", str(PORTS["camfarm_onvif"]),
                "--http-addr", f"{HOST}:{PORTS['camfarm_http']}",
                "--discovery", f"unicast:{HOST}:{PORTS['camfarm_disc']}",
            ],
        )
        if not self.wait_http(self.camfarm_url("/api/v1/fleet"), 20):
            raise HarnessError(f"camfarm never came up; log={self.logs['camfarm']}")

    def start_vcam(self) -> bool:
        """Boot the onvif-go virtual camera; False when the binary is absent."""
        exe = EXT_BIN / "onvif-server"
        if not exe.is_file():
            return False
        self.vcam_available = True
        self._spawn(
            "vcam",
            [
                str(exe),
                "-host", HOST,
                "-port", str(PORTS["vcam"]),
                "-username", VCAM_USER,
                "-password", VCAM_PASS,
                "-profiles", "3",
            ],
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            # Any HTTP answer (405/401/200) proves the SOAP endpoint is bound.
            if self.http("POST", self.vcam_url("/onvif/device_service"), {}, timeout=2)[0] != 0:
                return True
            time.sleep(0.5)
        raise HarnessError(f"vcam never came up; log={self.logs['vcam']}")

    def start_nanovision(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        env = {"NV_DATA_DIR": str(self.data_dir), "NV_LOG_LEVEL": "INFO"}
        if YOLO_MODEL.is_file():
            env["NV_MODEL"] = str(YOLO_MODEL)  # every adopted camera analyses with real weights
        self._spawn(
            "nanovision",
            [str(PYTHON), "-m", "nanovision", "serve", "--host", HOST, "--port", str(PORTS["nanovision"])],
            env_extra=env,
        )
        if not self.wait_http(self.nv_url("/api/v1/system/ping"), 60):
            raise HarnessError(f"NanoVision never became ready; log={self.logs['nanovision']}")

    def stop_all(self) -> None:
        for proc in self.procs:
            proc.terminate()
        deadline = time.monotonic() + 2
        for proc in self.procs:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.procs.clear()

    def orphans(self) -> list[str]:
        """Names of harness processes still alive after stop_all()."""
        alive: list[str] = []
        for name, pattern_fn in ORPHAN_PATTERNS.items():
            out = subprocess.run(
                ["pgrep", "-f", pattern_fn()], capture_output=True, text=True, timeout=10
            )
            if out.returncode == 0 and out.stdout.strip():
                alive.append(name)
        return alive

    # -- URL helpers ---------------------------------------------------------

    def camfarm_url(self, path: str) -> str:
        return f"http://{HOST}:{PORTS['camfarm_http']}{path}"

    def vcam_url(self, path: str) -> str:
        return f"http://{HOST}:{PORTS['vcam']}{path}"

    def nv_url(self, path: str) -> str:
        return f"http://{HOST}:{PORTS['nanovision']}{path}"

    @property
    def camfleet_endpoint(self) -> str:
        return f"http://{HOST}:{PORTS['camfarm_onvif']}/onvif/cam-1/device"

    @property
    def vcam_endpoint(self) -> str:
        return f"http://{HOST}:{PORTS['vcam']}/onvif/device_service"

    # -- HTTP ----------------------------------------------------------------

    @staticmethod
    def http(method: str, url: str, body: dict | None = None, timeout: float = 20.0) -> tuple[int, dict | bytes]:
        """One JSON request; returns (status, parsed-json-or-raw-bytes).

        Transport failures (connection refused, timeouts) come back as
        status 0 so polling callers can treat them uniformly.
        """
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                code = resp.status
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            code = exc.code
        except (urllib.error.URLError, OSError, TimeoutError):
            return 0, b""
        try:
            return code, json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            return code, raw

    def wait_http(self, url: str, budget_s: float = 30.0) -> bool:
        deadline = time.monotonic() + budget_s
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError):
                pass
            time.sleep(0.5)
        return False

    # -- WS-Discovery (raw unicast probe, same probe XML as NanoVision) ------

    def wsd_unicast_probe(self, timeout: float = 3.0) -> list[str]:
        """Send one Probe to camfarm's unicast responder; return XAddrs."""
        from nanovision.cameras.onvif_discovery import build_probe_xml, parse_probe_response

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        try:
            sock.sendto(build_probe_xml(str(uuid.uuid4())).encode(), (HOST, PORTS["camfarm_disc"]))
            found: list[str] = []
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    data, _ = sock.recvfrom(65535)
                except TimeoutError:
                    break
                except OSError:
                    continue
                match = parse_probe_response(data.decode("utf-8", "replace"))
                if match and match["xaddrs"]:
                    found.extend(match["xaddrs"].split())
            return found
        finally:
            sock.close()

    # -- NanoVision API wrappers ----------------------------------------------

    def nv_discover(
        self, timeout: float = 4.0, mode: str | None = None, targets: list[str] | None = None
    ) -> list[dict]:
        """POST /onvif/discover; ``mode``/``targets`` mirror the API body."""
        body: dict = {"timeout": timeout}
        if mode:
            body["mode"] = mode
        if targets:
            body["targets"] = targets
        _code, resp = self.http("POST", self.nv_url("/api/v1/onvif/discover"), body)
        items = resp.get("items", []) if isinstance(resp, dict) else []
        assert isinstance(items, list)
        return items

    def nv_probe(self, endpoint: str, username: str = "", password: str = "") -> dict:
        _code, body = self.http(
            "POST", self.nv_url("/api/v1/onvif/probe"),
            {"endpoint": endpoint, "username": username, "password": password},
        )
        assert isinstance(body, dict)
        return body

    def create_camera(self, payload: dict) -> str:
        code, body = self.http("POST", self.nv_url("/api/v1/cameras"), payload)
        if code not in (200, 201) or not isinstance(body, dict) or "id" not in body:
            raise HarnessError(f"camera create failed HTTP {code}: {str(body)[:200]}")
        return str(body["id"])

    def patch_camera(self, camera_id: str, body: dict) -> None:
        code, _ = self.http("PATCH", self.nv_url(f"/api/v1/cameras/{camera_id}"), body)
        if code != 200:
            raise HarnessError(f"camera PATCH failed HTTP {code}")

    def camera(self, camera_id: str) -> dict:
        code, body = self.http("GET", self.nv_url(f"/api/v1/cameras/{camera_id}"))
        assert isinstance(body, dict) and code == 200, f"camera GET HTTP {code}"
        return body

    def camera_state(self, camera_id: str) -> tuple[str, str]:
        status = self.camera(camera_id).get("status", {})
        return str(status.get("state", "?")), str(status.get("detail", ""))

    def wait_camera_state(self, camera_id: str, wants: set[str], budget_s: float = 30.0) -> str:
        """Poll until the camera reports one of ``wants``; returns state or ''."""
        deadline = time.monotonic() + budget_s
        while time.monotonic() < deadline:
            try:
                state, _detail = self.camera_state(camera_id)
            except HarnessError:
                state = "?"
            if state in wants:
                return state
            time.sleep(1)
        return ""

    def mjpeg_frames(self, camera_id: str, max_time: float = 6.0) -> int:
        """Count SOI markers in a bounded MJPEG sample (curl, like the shell)."""
        out = self.workdir / "mjpeg.bin"
        subprocess.run(
            ["curl", "-s", "--max-time", str(max_time), "-o", str(out),
             self.nv_url(f"/api/v1/cameras/{camera_id}/stream.mjpeg")],
            check=False, timeout=max_time + 10,
        )
        try:
            return out.read_bytes().count(b"\xff\xd8\xff")
        except OSError:
            return 0

    def snapshot(self, camera_id: str) -> tuple[int, bytes]:
        """GET /cameras/{id}/snapshot.jpg -> (status, raw-jpeg-bytes)."""
        code, body = self.http("GET", self.nv_url(f"/api/v1/cameras/{camera_id}/snapshot.jpg"))
        return code, body if isinstance(body, bytes) else b""

    def ptz(self, camera_id: str, op: str, body: dict) -> tuple[int, dict | bytes]:
        return self.http("POST", self.nv_url(f"/api/v1/cameras/{camera_id}/ptz/{op}"), body, timeout=25)

    def create_rule(self, payload: dict) -> str:
        code, body = self.http("POST", self.nv_url("/api/v1/rules"), payload)
        if code not in (200, 201) or not isinstance(body, dict) or "id" not in body:
            raise HarnessError(f"rule create failed HTTP {code}: {str(body)[:200]}")
        return str(body["id"])

    def events(self, limit: int = 100) -> list[dict]:
        code, body = self.http("GET", self.nv_url(f"/api/v1/events?limit={limit}"))
        if code != 200 or not isinstance(body, dict):
            return []
        items = body.get("items", [])
        return items if isinstance(items, list) else []

    def health_events(self, camera_id: str) -> list[dict]:
        return [e for e in self.events() if e.get("kind") == "health" and e.get("camera_id") == camera_id]

    def system_health(self) -> dict:
        code, body = self.http("GET", self.nv_url("/api/v1/system/health"))
        return body if isinstance(body, dict) else {}

    # -- camfarm API wrappers ---------------------------------------------------

    def inject_fault(self, cam_id: str, spec: dict) -> None:
        code, _ = self.http("POST", self.camfarm_url(f"/api/v1/cameras/{cam_id}/faults"), spec)
        if code != 200:
            raise HarnessError(f"fault inject {spec} rejected HTTP {code}")

    def clear_faults(self, cam_id: str) -> None:
        code, _ = self.http("DELETE", self.camfarm_url(f"/api/v1/cameras/{cam_id}/faults"))
        if code != 204:
            raise HarnessError(f"fault clear rejected HTTP {code}")
