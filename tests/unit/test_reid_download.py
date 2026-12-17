"""Unit tests for the osnet weight downloader."""

from __future__ import annotations

from pathlib import Path

import pytest

from nanovision.reid import download as dl

# Local file:// URL used as a stand-in network source.
_FILE_URL_PREFIX = "file://"


@pytest.fixture()
def dest(tmp_path) -> Path:
    return tmp_path / "models" / "osnet_x0_25.pth"


@pytest.fixture()
def valid_state_dict_file(tmp_path):
    """A real (random-init) torchreid-shaped osnet_x0_25 state dict file."""
    torch = pytest.importorskip("torch")
    from nanovision.reid.embedder import _build_osnet_module

    model = _build_osnet_module(torch)(num_classes=1000)
    path = tmp_path / "fixture_osnet_x0_25.pth"
    torch.save(model.state_dict(), path)
    return path


class TestVerifyStateDict:
    def test_rejects_garbage_file(self, tmp_path):
        path = tmp_path / "garbage.pth"
        path.write_bytes(b"definitely not a torch file" * 100)
        ok, reason = dl.verify_state_dict(path)
        assert ok is False
        assert reason

    def test_rejects_missing_file(self, tmp_path):
        ok, reason = dl.verify_state_dict(tmp_path / "missing.pth")
        assert ok is False

    def test_accepts_osnet_state_dict(self, valid_state_dict_file):
        ok, reason = dl.verify_state_dict(valid_state_dict_file)
        assert ok is True
        assert reason == "ok"

    def test_rejects_wrong_key_layout(self, tmp_path):
        torch = pytest.importorskip("torch")
        path = tmp_path / "not_osnet.pth"
        torch.save({f"layer_{i}.weight": torch.zeros(2, 2) for i in range(60)}, path)
        ok, reason = dl.verify_state_dict(path)
        assert ok is False
        assert "not an OSNet state dict" in reason

    def test_verification_without_torch_fails_cleanly(self, tmp_path, monkeypatch):
        path = tmp_path / "whatever.pth"
        path.write_bytes(b"x" * 10)
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("no torch in CI")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        ok, reason = dl.verify_state_dict(path)
        assert ok is False
        assert "torch" in reason


class TestDownloadTo:
    def test_local_file_url_downloads(self, tmp_path, valid_state_dict_file):
        target = tmp_path / "out.bin"
        ok, message = dl.download_to(f"{_FILE_URL_PREFIX}{valid_state_dict_file}", target)
        assert ok is True
        assert target.is_file()
        assert target.read_bytes() == valid_state_dict_file.read_bytes()

    def test_failed_download_leaves_no_file(self, tmp_path):
        target = tmp_path / "out.bin"
        ok, message = dl.download_to(f"{_FILE_URL_PREFIX}/definitely/missing/file.bin", target)
        assert ok is False
        assert not target.exists()

    def test_unreachable_host(self, tmp_path):
        ok, message = dl.download_to(
            "https://127.0.0.1:9/nope.bin", tmp_path / "out.bin", timeout=2
        )
        assert ok is False


class TestInstallAtomic:
    def test_installs_verified_file(self, tmp_path, valid_state_dict_file, dest):
        tmp = tmp_path / "staged.pth"
        tmp.write_bytes(valid_state_dict_file.read_bytes())
        dl.install_atomic(tmp, dest)
        assert dest.is_file()
        assert not tmp.exists()  # renamed, never copied
        assert dl.verify_state_dict(dest)[0] is True

    def test_rejects_and_cleans_garbage(self, tmp_path, dest):
        tmp = tmp_path / "staged.pth"
        tmp.write_bytes(b"garbage")
        with pytest.raises(ValueError, match="verification"):
            dl.install_atomic(tmp, dest)
        assert not dest.exists()
        assert not tmp.exists()  # partial payload removed


class TestMain:
    def test_all_urls_fail_exit_1(self, tmp_path, monkeypatch, dest, capsys):
        monkeypatch.setattr(dl, "CANDIDATE_URLS", (("mirror", "https://offline.invalid/x.pth"),))
        monkeypatch.setattr(
            dl, "download_to", lambda url, t, timeout=60: (False, "network unreachable")
        )
        assert dl.main(["--dest", str(dest)]) == 1
        assert not dest.exists()
        # No temp leftovers next to the destination.
        assert not list(dest.parent.glob("*.download-tmp*"))
        assert "could not download" in capsys.readouterr().err

    def test_success_via_local_file_url(self, tmp_path, monkeypatch, dest, valid_state_dict_file):
        monkeypatch.setattr(
            dl,
            "CANDIDATE_URLS",
            (("local fixture", f"{_FILE_URL_PREFIX}{valid_state_dict_file}"),),
        )
        assert dl.main(["--dest", str(dest)]) == 0
        assert dest.is_file()
        assert dl.verify_state_dict(dest)[0] is True
        assert not list(dest.parent.glob("*.download-tmp*"))

    def test_skips_download_when_valid_weights_exist(
        self, tmp_path, monkeypatch, dest, valid_state_dict_file
    ):
        dest.parent.mkdir(parents=True)
        dest.write_bytes(valid_state_dict_file.read_bytes())
        monkeypatch.setattr(
            dl,
            "download_to",
            lambda url, t, timeout=60: (_ for _ in ()).throw(AssertionError("should not download")),
        )
        assert dl.main(["--dest", str(dest), "-q"]) == 0
        assert dest.is_file()

    def test_existing_invalid_weights_are_replaced(
        self, tmp_path, monkeypatch, dest, valid_state_dict_file
    ):
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"corrupt")
        monkeypatch.setattr(
            dl,
            "CANDIDATE_URLS",
            (("local fixture", f"{_FILE_URL_PREFIX}{valid_state_dict_file}"),),
        )
        assert dl.main(["--dest", str(dest)]) == 0
        assert dl.verify_state_dict(dest)[0] is True

    def test_url_list_shape(self):
        # Every candidate is an https mirror of the torchreid osnet_x0_25 id.
        labels, urls = zip(*dl.CANDIDATE_URLS, strict=True)
        assert len(set(urls)) == len(urls)  # no duplicates
        assert all(url.startswith("https://") for url in urls)
        assert any("1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs" in url for url in urls)


class TestNoAutoRun:
    def test_product_code_never_imports_download_side_effects(self):
        # The download CLI must stay user-invoked: importing the reid package
        # (what the product does) must not trigger any network activity.
        import nanovision.reid as reid_pkg

        assert hasattr(reid_pkg, "ReidStore")
        assert not hasattr(reid_pkg, "main")  # CLI lives in nanovision.reid.download
