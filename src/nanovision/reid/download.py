"""OSNet x0.25 weight downloader: ``python -m nanovision.reid.download``.

Tries known public URLs for the torchreid ``osnet_x0_25`` checkpoint (the
Google Drive id comes from ``docs/references/osnet_torchreid_reference.py``),
verifies that the payload actually loads as a torch state dict with OSNet
keys, and installs it atomically at ``data/models/osnet_x0_25.pth``.

This CLI is user-invoked only — the product never downloads weights on its
own. Failures (offline, 404, bad payload) exit 1 with a clear message and
never leave a partial file behind: every candidate is downloaded to a temp
name in the destination directory and either verified+renamed or removed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger("nanovision.reid.download")

__all__ = [
    "CANDIDATE_URLS",
    "download_to",
    "install_atomic",
    "main",
    "verify_state_dict",
]

#: (label, url) candidates tried in order. Each download is verified as an
#: OSNet state dict before it is installed, so an untrustworthy mirror can
#: never replace the weights with garbage — it simply fails verification.
CANDIDATE_URLS: tuple[tuple[str, str], ...] = (
    (
        "torchreid (Google Drive, official)",
        "https://drive.google.com/uc?id=1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
    ),
    (
        "torchreid (Google Drive direct)",
        "https://drive.usercontent.google.com/download?id=1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs&export=download&confirm=t",
    ),
    (
        "Hugging Face mirror",
        "https://huggingface.co/tommasocapelli/osnet_x0_25/resolve/main/osnet_x0_25.pth",
    ),
)

DOWNLOAD_TIMEOUT = 60.0  # seconds per URL


def _looks_like_osnet_state_dict(state) -> bool:
    """Sanity-check a loaded object: dict-like of tensor-ish OSNet keys."""
    if isinstance(state, dict):
        for key in ("state_dict", "model"):
            inner = state.get(key)
            if isinstance(inner, dict) and inner:
                state = inner
                break
    if not isinstance(state, dict) or not state:
        return False
    keys = [k for k in state.keys() if isinstance(k, str)]
    if len(keys) < 50:
        return False
    if not any(k.startswith("conv1.") for k in keys):
        return False
    tensors = [v for v in state.values()]
    if not all(hasattr(v, "shape") and hasattr(v, "dtype") for v in tensors):
        return False
    return True


def verify_state_dict(path: Path) -> tuple[bool, str]:
    """Verify ``path`` loads as a torch state dict with OSNet-style keys."""
    try:
        import torch
    except Exception as exc:  # verification needs torch; download is useless without it
        return False, f"torch is not importable ({exc}); cannot verify a state dict"
    if not path.is_file() or path.stat().st_size == 0:
        return False, f"file is missing or empty: {path}"
    try:
        try:
            loaded = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:
            loaded = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"torch.load failed: {type(exc).__name__}: {exc}"
    if not _looks_like_osnet_state_dict(loaded):
        kind = type(loaded).__name__
        n = len(loaded) if isinstance(loaded, dict) else -1
        return False, f"payload is not an OSNet state dict (type={kind}, entries={n})"
    return True, "ok"


def download_to(url: str, dest_tmp: Path, timeout: float = DOWNLOAD_TIMEOUT) -> tuple[bool, str]:
    """Stream ``url`` to ``dest_tmp``; returns ``(ok, message)``.

    Never leaves a partial file: the temp file is removed on any failure.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "nanovision-reid/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # file:// responses carry status=None (no HTTP status); treat as ok.
            status = getattr(response, "status", None)
            if status is None:
                status = getattr(response, "code", 200)
            if status is not None and status != 200:
                return False, f"HTTP {status}"
            tmp = Path(dest_tmp)
            tmp.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(tmp, "wb") as handle:
                    while True:
                        chunk = response.read(256 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            except OSError as exc:
                tmp.unlink(missing_ok=True)
                return False, f"write failed: {exc}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code} {exc.reason}"
    except urllib.error.URLError as exc:
        return False, f"unreachable ({exc.reason})"
    except (TimeoutError, OSError) as exc:
        return False, f"network error ({exc})"
    if not Path(dest_tmp).is_file():
        return False, "no data received"
    return True, "downloaded"


def install_atomic(src_tmp: Path, dest: Path) -> None:
    """Verify then atomically move the verified temp file onto ``dest``."""
    ok, reason = verify_state_dict(src_tmp)
    if not ok:
        src_tmp.unlink(missing_ok=True)
        raise ValueError(f"downloaded payload failed verification: {reason}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src_tmp, dest)  # atomic; readers never observe a partial file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code (0 ok, 1 failure)."""
    parser = argparse.ArgumentParser(
        prog="python -m nanovision.reid.download",
        description="Download torchreid osnet_x0_25 weights into data/models/.",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="target .pth path (default: <NV_DATA_DIR>/models/osnet_x0_25.pth)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="try a single custom URL first (must still pass state-dict verification)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DOWNLOAD_TIMEOUT,
        help=f"per-URL timeout in seconds (default {DOWNLOAD_TIMEOUT:.0f})",
    )
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.dest:
        dest = Path(args.dest).expanduser()
    else:
        try:
            from nanovision.config import load_settings

            dest = Path(load_settings().models_dir) / "osnet_x0_25.pth"
        except Exception:
            dest = Path(os.environ.get("NV_DATA_DIR", "data")) / "models" / "osnet_x0_25.pth"

    if dest.exists():
        ok, reason = verify_state_dict(dest)
        if ok:
            logger.info("weights already present and valid: %s", dest)
            return 0
        logger.warning("existing %s is invalid (%s); re-downloading", dest, reason)

    candidates: list[tuple[str, str]] = []
    if args.url:
        candidates.append(("custom", args.url))
    candidates.extend(CANDIDATE_URLS)

    tmp = dest.with_suffix(".pth.download-tmp")
    failures: list[str] = []
    for label, url in candidates:
        logger.info("trying %s: %s", label, url)
        tmp.unlink(missing_ok=True)
        try:
            ok, message = download_to(url, tmp, timeout=args.timeout)
        except Exception as exc:
            ok, message = False, f"{type(exc).__name__}: {exc}"
        if not ok:
            failures.append(f"{label}: {message}")
            logger.warning("download failed (%s): %s", label, message)
            continue
        try:
            install_atomic(tmp, dest)
        except ValueError as exc:
            failures.append(f"{label}: {exc}")
            logger.warning("verification failed (%s): %s", label, exc)
            continue
        logger.info("osnet_x0_25 weights installed at %s (from %s)", dest, label)
        return 0

    tmp.unlink(missing_ok=True)
    print(
        "ERROR: could not download osnet_x0_25.pth. Tried:",
        file=sys.stderr,
    )
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    print(
        f"\nManual fix: place a torchreid osnet_x0_25 state dict at {dest}\n"
        "(see docs/references/README.md). The colorhist embedder keeps ReID "
        "working without OSNet weights.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
