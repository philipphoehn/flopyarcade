"""Artifact download integrity: the digest verification contract.

``tarfile.is_tarfile`` only proves a payload is *a* tarball; a truncated or
substituted download can still look like one. The fetcher therefore verifies
the downloaded bytes against the sha256 digest GitHub publishes for the
release asset.

Every test here is network-free: the published-digest lookup is monkeypatched.
A test that reached the real release API would belong in the advisory tier,
not the merge gate, because an outage would show up as a code defect.

The last test pins the *wiring*. ``_sha256`` already existed in ``fetch.py``
and was never called by anything -- an integrity check nobody invokes is not
an integrity check.
"""

import io
import tarfile

import pytest

from flopyarcade import fetch

ASSET = "v0.8.0_simulators.tar.gz"
TAG = "v0.8.0"


@pytest.fixture()
def tarball(tmp_path):
    """A real, valid but tiny tar.gz to hash."""
    path = tmp_path / ASSET
    payload = b"fake simulator payload"
    with tarfile.open(path, "w:gz") as handle:
        info = tarfile.TarInfo(name="fake.txt")
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    return path


def test_matching_digest_passes(tarball, monkeypatch, capsys):
    """Bytes matching the published digest are accepted."""
    published = f"sha256:{fetch._sha256(tarball)}"
    monkeypatch.setattr(
        fetch, "_release_asset_digests", lambda tag: {ASSET: published}
    )

    result = fetch.verify_tarball_digest(tarball, TAG, ASSET)

    assert result == published
    assert "digest verified" in capsys.readouterr().out


def test_mismatched_digest_raises(tarball, monkeypatch):
    """A corrupt or replaced download must never be extracted."""
    monkeypatch.setattr(
        fetch, "_release_asset_digests", lambda tag: {ASSET: "sha256:" + "0" * 64}
    )

    with pytest.raises(RuntimeError, match="corrupt or was replaced"):
        fetch.verify_tarball_digest(tarball, TAG, ASSET)


def test_unpublished_digest_raises(tarball, monkeypatch):
    """A release with no digest for the asset fails closed.

    Passing here would mean the check silently protects nothing for exactly
    the releases that never published a digest.
    """
    monkeypatch.setattr(fetch, "_release_asset_digests", lambda tag: {})

    with pytest.raises(RuntimeError, match="publishes no digest"):
        fetch.verify_tarball_digest(tarball, TAG, ASSET)


def test_wrong_asset_name_raises(tarball, monkeypatch):
    """A digest recorded under another asset name is not this asset's proof."""
    monkeypatch.setattr(
        fetch,
        "_release_asset_digests",
        lambda tag: {"v0.8.0_surrogates.tar.gz": "sha256:" + "f" * 64},
    )

    with pytest.raises(RuntimeError, match="publishes no digest"):
        fetch.verify_tarball_digest(tarball, TAG, ASSET)


def test_unreachable_release_raises(tarball, monkeypatch):
    """An API outage fails the download instead of trusting unverified bytes."""

    def boom(tag):
        raise OSError("api unreachable")

    monkeypatch.setattr(fetch, "_release_asset_digests", boom)

    with pytest.raises(RuntimeError, match="could not read release"):
        fetch.verify_tarball_digest(tarball, TAG, ASSET)


def test_opt_out_skips_verification(tarball, monkeypatch, capsys):
    """Air-gapped mirrors can opt out explicitly, and it is reported."""
    monkeypatch.setenv("FLOPYARCADE_NO_DIGEST_VERIFY", "1")
    monkeypatch.setattr(
        fetch,
        "_release_asset_digests",
        lambda tag: pytest.fail("opt-out must not query the release API"),
    )

    assert fetch.verify_tarball_digest(tarball, TAG, ASSET) == ""
    assert "digest verification disabled" in capsys.readouterr().out


def test_published_digest_lookup_requests_the_release_tag(monkeypatch):
    """The lookup must ask GitHub for the tag being installed."""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return (
                b'{"assets": [{"name": "' + ASSET.encode()
                + b'", "digest": "sha256:abc"}]}'
            )

    def fake_urlopen(req, *args, **kwargs):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        return _Resp()

    monkeypatch.setattr(fetch, "urlopen", fake_urlopen)

    digests = fetch._release_asset_digests(TAG)

    assert digests == {ASSET: "sha256:abc"}
    assert captured["url"].endswith(f"/releases/tags/{TAG}")
    assert any(k.lower() == "user-agent" for k in captured["headers"])


def test_fetch_verifies_digest_before_extracting(monkeypatch, tmp_path):
    """The download path must call the verifier between download and extract.

    This is the guard against an integrity check that exists but is never
    invoked, which is how ``_sha256`` sat unused in ``fetch.py``.
    """
    calls = []
    monkeypatch.setattr(fetch, "PACKAGE_DIR", tmp_path)
    monkeypatch.setattr(fetch, "artifact_ready", lambda name: False)

    def fake_download(url, dest, description):
        calls.append("download")
        payload = b"bytes"
        with tarfile.open(dest, "w:gz") as handle:
            info = tarfile.TarInfo(name="fake.txt")
            info.size = len(payload)
            handle.addfile(info, io.BytesIO(payload))

    def fake_verify(path, tag, asset_name):
        calls.append("verify")
        assert asset_name == ASSET
        return "sha256:stub"

    monkeypatch.setattr(fetch, "_download", fake_download)
    monkeypatch.setattr(fetch, "verify_tarball_digest", fake_verify)
    monkeypatch.setattr(
        fetch, "_extract_payload", lambda *a, **k: calls.append("extract")
    )

    # Extraction is stubbed, so the final "did anything land?" guard fires.
    with pytest.raises(RuntimeError, match="Extraction produced no files"):
        fetch.fetch_artifact("simulators", tag=TAG)

    assert calls == ["download", "verify", "extract"]
