"""Artifact fetcher: platform-aware presence, asset naming, payload layout.

The simulator payload ships ``win32``/``win64`` in git, so answering "does
``simulators/`` hold any file?" reported *present* on Linux and macOS while the
platform's own MODFLOW binaries were absent. That false positive made
``fetch_artifact`` print "already present", skip the download, and leave every
MODFLOW-backed test to die with ``FileNotFoundError``.

Two further defects were fixed in the same pass:

* the asset was requested as ``<name>_<tag>.tar.gz`` while
  ``tools/publish_artifacts.py`` publishes ``<tag>_<name>.tar.gz`` (404),
* archives are repo-root-relative, so unpacking at the target directory
  double-nested the payload under ``simulators/flopyarcade/simulators/``.

Everything here runs offline: the network download is replaced by tarballs
built in ``tmp_path``, and the fetcher is pointed at a throwaway package root.
"""

import io
import socket
import tarfile

import pytest

from flopyarcade import fetch


def _write(path, content=b"payload"):
    """Create *path* with *content*, making parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _write_tarball(dest, members):
    """Write a gzipped tarball from ``(member_name, content)`` pairs."""
    with tarfile.open(dest, "w:gz") as tf:
        for member_name, content in members:
            info = tarfile.TarInfo(member_name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))


def _simulator_members(platform, prefix="flopyarcade/"):
    """Repo-root-relative archive members for one platform's payload."""
    return [
        (f"{prefix}simulators/{platform}/{name}", name.encode())
        for name in fetch.REQUIRED_FILES[platform]
    ]


@pytest.fixture
def package_dir(tmp_path, monkeypatch):
    """Point the fetcher at a throwaway package root holding foreign payloads.

    The directory must be named ``flopyarcade`` because the published archives
    are repo-root-relative and the installer resolves the payload through it.
    """
    root = tmp_path / "flopyarcade"
    root.mkdir(parents=True, exist_ok=True)
    # The git-tracked Windows binaries are what used to fake "already present".
    for platform in ("win32", "win64"):
        for name in fetch.REQUIRED_FILES[platform]:
            _write(root / "simulators" / platform / name, platform.encode())
    monkeypatch.setattr(fetch, "PACKAGE_DIR", root)
    return root


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the network download with a locally built archive.

    Returns ``(calls, state)``; ``state['members']`` decides what the synthetic
    archive contains, ``calls`` records every requested URL.

    The synthetic archive stands in for a downloaded release asset, so it has
    to satisfy the published-digest check as well. Recording the real hash of
    the bytes just written keeps ``verify_tarball_digest`` in the exercised
    path instead of stubbing it away -- ``test_fetch_digest.py`` owns the
    integrity contract itself, and these tests own payload installation.
    """
    calls = []
    state = {"members": [], "digests": {}}

    def _fake_download(url, dest, description):
        calls.append((url, description))
        _write_tarball(dest, state["members"])
        asset = url.rsplit("/", 1)[-1]
        state["digests"][asset] = f"sha256:{fetch._sha256(dest)}"

    monkeypatch.setattr(fetch, "_download", _fake_download)
    monkeypatch.setattr(
        fetch, "_release_asset_digests", lambda tag: state["digests"]
    )
    return calls, state


class TestPresenceIsPlatformAware:
    """"Any file in the directory" was the wrong question for simulators."""

    def test_tracked_windows_payload_does_not_count(self, package_dir):
        """Foreign Windows binaries must not satisfy a Linux/macOS check."""
        assert (package_dir / "simulators" / "win32").is_dir()
        assert fetch.artifact_ready("simulators") is False

    def test_complete_platform_payload_is_ready(self, package_dir):
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        for name in fetch.REQUIRED_FILES[platform]:
            _write(package_dir / "simulators" / platform / name, name.encode())
        assert fetch.artifact_ready("simulators") is True

    def test_zero_byte_binary_is_not_ready(self, package_dir):
        """An empty placeholder file must not be mistaken for an install."""
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        names = fetch.REQUIRED_FILES[platform]
        for name in names[:-1]:
            _write(package_dir / "simulators" / platform / name, name.encode())
        _write(package_dir / "simulators" / platform / names[-1], b"")
        assert fetch.artifact_ready("simulators") is False

    def test_absent_directory_is_not_ready(self, tmp_path, monkeypatch):
        empty = tmp_path / "flopyarcade"
        empty.mkdir()
        monkeypatch.setattr(fetch, "PACKAGE_DIR", empty)
        assert fetch.artifact_ready("simulators") is False

    def test_unknown_artifact_is_reported_missing(self, package_dir):
        assert fetch.artifact_ready("nope") is False
        assert fetch.verify_artifact("nope") is False
        with pytest.raises(ValueError):
            fetch.fetch_artifact("nope")

    def test_verify_mirrors_platform_check(self, package_dir):
        assert fetch.verify_artifact("simulators") == fetch.artifact_ready("simulators")


class TestAssetNaming:
    """``publish_artifacts.py`` names assets ``<tag>_<name>.tar.gz``."""

    def test_asset_url_uses_tag_prefix(self, package_dir, fake_download, monkeypatch):
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        calls, state = fake_download
        state["members"] = _simulator_members(platform)

        fetch.fetch_artifact("simulators", tag="v0.8.0")

        assert len(calls) == 1
        url = calls[0][0]
        assert url == f"{fetch.BASE_URL}/v0.8.0/v0.8.0_simulators.tar.gz"
        # The pre-fix form does not exist on the release and 404s.
        assert "simulators_v0.8.0" not in url


class TestPayloadInstallation:
    """Only this platform's subtree may land, and never double-nested."""

    def test_installs_only_current_platform(self, package_dir, fake_download):
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        calls, state = fake_download
        state["members"] = _simulator_members(platform)

        fetch.fetch_artifact("simulators", tag="v0.8.0")

        for name in fetch.REQUIRED_FILES[platform]:
            installed = package_dir / "simulators" / platform / name
            assert installed.is_file(), f"{name} was not installed"
        # Foreign platforms keep their git-tracked bytes untouched.
        assert (package_dir / "simulators" / "win32" / "mf2005.exe").read_bytes() == b"win32"

    def test_no_double_nesting(self, package_dir, fake_download):
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        calls, state = fake_download
        state["members"] = _simulator_members(platform)

        fetch.fetch_artifact("simulators", tag="v0.8.0")

        assert not (package_dir / "simulators" / "flopyarcade").exists()
        assert not (package_dir / "simulators" / platform / "flopyarcade").exists()

    def test_tolerates_package_relative_archive(self, package_dir, fake_download):
        """An archive without the ``flopyarcade/`` prefix still installs."""
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        calls, state = fake_download
        state["members"] = _simulator_members(platform, prefix="")

        fetch.fetch_artifact("simulators", tag="v0.8.0")

        for name in fetch.REQUIRED_FILES[platform]:
            installed = package_dir / "simulators" / platform / name
            assert installed.is_file(), f"{name} was not installed"

    def test_path_traversal_is_rejected(self, package_dir, fake_download, tmp_path):
        calls, state = fake_download
        state["members"] = [("../evil", b"x")]

        with pytest.raises(RuntimeError, match="Unsafe path"):
            fetch.fetch_artifact("simulators", tag="v0.8.0")

        assert not (tmp_path / "evil").exists()

    def test_archive_without_payload_is_rejected(self, package_dir, fake_download):
        calls, state = fake_download
        state["members"] = []

        with pytest.raises(RuntimeError, match="payload directory"):
            fetch.fetch_artifact("simulators", tag="v0.8.0")

    def test_unsupported_platform_is_rejected(self, package_dir, fake_download, monkeypatch):
        calls, state = fake_download
        state["members"] = _simulator_members("linux")
        monkeypatch.setattr(fetch, "platform_subdir", lambda: None)

        with pytest.raises(RuntimeError, match="this platform"):
            fetch.fetch_artifact("simulators", tag="v0.8.0")


class TestEnsureArtifact:
    """``ensure_artifact`` must never raise: tests skip, runs do not crash."""

    @pytest.fixture(autouse=True)
    def _clear_opt_out(self, monkeypatch):
        """Exercise the fetch path regardless of the ambient environment.

        These tests monkeypatch ``fetch_artifact``, so they stay offline; an
        exported ``FLOPYARCADE_NO_AUTO_FETCH=1`` would otherwise silently skip
        the fetch and make the results depend on how pytest was invoked.
        """
        monkeypatch.delenv("FLOPYARCADE_NO_AUTO_FETCH", raising=False)

    def test_opt_out_disables_fetching(self, package_dir, fake_download, monkeypatch):
        calls, state = fake_download
        monkeypatch.setenv("FLOPYARCADE_NO_AUTO_FETCH", "1")

        assert fetch.ensure_artifact("simulators") is False
        assert calls == []

    def test_download_failure_degrades_to_false(self, package_dir, monkeypatch):
        def _boom(name):
            raise OSError("connection reset")

        monkeypatch.setattr(fetch, "fetch_artifact", _boom)

        assert fetch.ensure_artifact("simulators") is False

    def test_ready_artifact_short_circuits(self, package_dir, fake_download, monkeypatch):
        calls, state = fake_download
        platform = fetch.platform_subdir()
        if platform is None:
            pytest.skip("artifact payload is not published for this platform")
        for name in fetch.REQUIRED_FILES[platform]:
            _write(package_dir / "simulators" / platform / name, name.encode())

        def _boom(name):
            raise AssertionError("must not download an already-ready artifact")

        monkeypatch.setattr(fetch, "fetch_artifact", _boom)

        assert fetch.ensure_artifact("simulators") is True
        assert calls == []

    def test_socket_timeout_is_restored(self, package_dir, monkeypatch):
        monkeypatch.setattr(socket, "setdefaulttimeout", lambda *_: None)
        called = []
        monkeypatch.setattr(fetch, "fetch_artifact", lambda name: called.append(name))

        previous = socket.getdefaulttimeout()
        fetch.ensure_artifact("simulators", timeout=5)

        assert called == ["simulators"]
        assert socket.getdefaulttimeout() == previous
