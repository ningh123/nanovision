"""Command line entry point: ``python -m nanovision <command>``.

Commands
--------
- ``serve``   [--host H] [--port P]          run the uvicorn server
- ``doctor``                                 environment report (no torch/cv2 import)
- ``discover`` [--timeout S]                 ONVIF WS-Discovery to stdout
- ``version``                                print the package version
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

from nanovision import APP_NAME, __version__

PACKAGE_CHECKS = (
    "fastapi",
    "uvicorn",
    "pydantic",
    "opencv-python",
    "numpy",
    "ultralytics",
    "supervision",
    "onvif-zeep-async",
    "httpx",
    "anyio",
)


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the HTTP/WebSocket server (env overrides set before load_settings)."""
    if args.host:
        os.environ["NV_HOST"] = args.host
    if getattr(args, "port", None):
        os.environ["NV_PORT"] = str(args.port)

    from nanovision.config import load_settings  # after env overrides
    from nanovision.server.app import create_app

    settings = load_settings()
    import uvicorn

    print(f"{APP_NAME} {__version__} serving on http://{settings.host}:{settings.port}"
          )
    try:
        uvicorn.run(
            create_app(settings),
            host=settings.host,
            port=settings.port,
            log_level="info",
            access_log=False,
        )
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Print an environment report; heavy imports stay lazy and fault-tolerant."""
    from nanovision.config import load_settings

    settings = load_settings()
    lines: list[str] = []
    add = lines.append

    add(f"{APP_NAME} doctor")
    add("=" * 60)
    add(f"python      : {sys.version.split()[0]} ({sys.executable})")
    add(f"platform    : {platform.platform()}")
    add(f"nanovision  : {__version__}")
    add(f"venv        : {sys.prefix}")

    add("packages    :")
    for package in PACKAGE_CHECKS:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "MISSING"
        add(f"  - {package:<18} {version}")

    add(f"device      : requested={settings.device}")
    try:
        from nanovision.inference.device import resolve_torch_device

        requested, resolved = resolve_torch_device(settings)
        add(f"              resolved={resolved}")
    except Exception as exc:
        add(f"              resolution unavailable ({type(exc).__name__}: {exc})")

    try:
        settings.ensure_dirs()
        writable = os.access(settings.data_dir, os.W_OK)
        add(f"data_dir    : {settings.data_dir} ({'writable' if writable else 'NOT writable'})")
    except Exception as exc:
        add(f"data_dir    : {settings.data_dir} (FAILED: {exc})")
    add(f"logs_dir    : {settings.logs_dir}")
    add(f"snapshots   : {settings.snapshots_dir}")
    add(f"models_dir  : {settings.models_dir}")

    try:
        from nanovision.db import Database

        db = Database(settings.db_path)
        row = db.query_one("SELECT COUNT(*) AS n FROM cameras")
        rules_row = db.query_one("SELECT COUNT(*) AS n FROM rules")
        db.close()
        add(
            f"database    : ok at {settings.db_path} "
            f"({row['n'] if row else 0} cameras, {rules_row['n'] if rules_row else 0} rules)"
        )
    except Exception as exc:
        add(f"database    : FAILED ({type(exc).__name__}: {exc})")

    model = settings.model
    candidates = []
    if os.sep in model or "/" in model:
        candidates.append(Path(model).expanduser())
    candidates.extend([settings.models_dir / model, Path.cwd() / model, settings.data_dir / model])
    found = next((c for c in candidates if c.is_file()), None)
    if found is not None:
        add(f"model       : {model} -> found at {found}")
    else:
        add(f"model       : {model} not found locally (will download on first use)")

    print("\n".join(lines))
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    """Run ONVIF WS-Discovery and print the JSON device list."""
    try:
        from nanovision.cameras.onvif_discovery import discover_onvif
    except ImportError as exc:
        print(f"ONVIF discovery is unavailable: {exc}")
        return 1
    result = discover_onvif(args.timeout)
    if inspect.isawaitable(result):
        result = asyncio.run(result)
    print(json.dumps(list(result or []), indent=2, default=str))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanovision",
        description=f"{APP_NAME} - pure-Python video surveillance and AI analytics",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the NanoVision server")
    serve.add_argument("--host", default=None, help="bind address (default from NV_HOST)")
    serve.add_argument("--port", type=int, default=None, help="bind port (default from NV_PORT)")

    sub.add_parser("doctor", help="environment report (python, deps, device, model, paths)")

    discover = sub.add_parser("discover", help="discover ONVIF devices on the network")
    discover.add_argument("--timeout", type=float, default=3.0, help="discovery wait in seconds")

    sub.add_parser("version", help="print the NanoVision version")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "discover":
        return _cmd_discover(args)
    if args.command == "version":
        print(__version__)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
