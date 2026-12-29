"""Fetch large artifacts (simulators, surrogates, policy models) from GitHub Releases.

Usage:
    python -m flopyarcade.fetch --all
    python -m flopyarcade.fetch --simulators
    python -m flopyarcade.fetch --surrogates
    python -m flopyarcade.fetch --policymodels
    flopyarcade-fetch --all   (if installed as a console script)
"""

import argparse
import hashlib
import os
import shutil
import socket
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

PACKAGE_DIR = Path(__file__).resolve().parent
GITHUB_REPO = "philipphoehn/FloPyArcade"
BASE_URL = f"https://github.com/{GITHUB_REPO}/releases/download"

# Artifact name -> (target subdirectory relative to package dir, description)
ARTIFACTS = {
    "simulators": (
        "simulators",
        "MODFLOW standalone binaries (~130 MB)",
    ),
    "surrogates": (
        "surrogates/data",
        "Green's-function lookup tables (~275 MB)",
    ),
    "policymodels": (
        "examples/policymodels",
        "Pre-trained Ray policy checkpoints (~35 MB)",
    ),
}


# Payload files each platform subdirectory must hold. ``win32``/``win64`` are
# tracked in git; ``linux`` and ``mac`` only ever arrive through the release
# tarball, so "does this directory hold any file?" was the wrong question for
# those two platforms.
REQUIRED_FILES = {
    "linux": ("mf2005", "mp6", "libmf6.so"),
    "mac": ("mf2005", "mp6", "libmf6.so"),
    "win32": ("mf2005.exe", "mp6.exe", "libmf6.dll"),
    "win64": ("mf2005.exe", "mp6.exe", "libmf6.dll"),
}


def platform_subdir():
    """Return the artifact subdirectory for the current platform, or None."""
    from platform import machine, system

    name = system()
    if name == "Windows":
        return "win32" if machine().lower().endswith(("32", "86")) else "win64"
    if name == "Linux":
        return "linux"
    if name == "Darwin":
        return "mac"
    return None


def artifact_ready(name: str) -> bool:
    """True when *name* is usable on THIS platform.

    ``simulators/`` ships ``win32`` and ``win64`` in git, so a Linux or macOS
    checkout already holds files there while its own MODFLOW binaries are
    missing. Counting any file as "present" made the fetcher print "already
    present", skip the download, and leave the platform binaries absent --
    which is why MODFLOW-backed tests died with FileNotFoundError.
    """
    if name not in ARTIFACTS:
        return False
    target_dir = PACKAGE_DIR / ARTIFACTS[name][0]
    if not target_dir.is_dir():
        return False
    if name == "simulators":
        sub = platform_subdir()
        if sub is None:
            return False
        platform_dir = target_dir / sub
        if not platform_dir.is_dir():
            return False
        for required in REQUIRED_FILES[sub]:
            candidate = platform_dir / required
            if not candidate.is_file() or candidate.stat().st_size == 0:
                return False
        return True
    return any(f.is_file() and f.stat().st_size > 0 for f in target_dir.rglob("*"))


def _extract_payload(tarball: Path, target_rel: str, name: str) -> None:
    """Install only this platform's payload from a repo-root-relative archive.

    ``tools/publish_artifacts.py`` archives with
    ``arcname = f.relative_to(REPO_ROOT)``, so every member starts with
    ``flopyarcade/``. Unpacking at ``target_dir`` double-nests the payload and
    unpacking at the package parent would overwrite the git-tracked
    ``win32``/``win64`` binaries. Staging first and copying the current
    platform's subtree avoids both.
    """
    with tempfile.TemporaryDirectory() as staging_dir:
        with tarfile.open(tarball, "r:gz") as tf:
            # Security: ensure no absolute paths or .. traversal
            members = tf.getmembers()
            for member in members:
                if member.name.startswith("/") or ".." in member.name.split("/"):
                    raise RuntimeError(f"Unsafe path in tarball: {member.name}")
            # ``filter="tar"`` keeps the archive's own mode bits -- the
            # MODFLOW binaries must stay executable -- and silences the
            # DeprecationWarning for Python 3.14, which will otherwise
            # apply the restrictive ``data`` filter by default. The
            # keyword only exists on builds that ship the filter
            # feature, hence the capability check.
            if hasattr(tarfile, "data_filter"):
                tf.extractall(staging_dir, filter="tar")
            else:
                tf.extractall(staging_dir)

        staging = Path(staging_dir)
        payload = staging / PACKAGE_DIR.name / target_rel
        if not payload.is_dir():
            # Tolerate archives that are already relative to the package dir.
            payload = staging / target_rel
        if not payload.is_dir():
            raise RuntimeError(
                f"Archive is missing its payload directory: {target_rel}")

        if name == "simulators":
            sub = platform_subdir()
            if sub is None:
                raise RuntimeError(
                    "No simulator artifact published for this platform")
            src_root = payload / sub
            dst_root = PACKAGE_DIR / target_rel / sub
            if not src_root.is_dir():
                raise RuntimeError(
                    f"Archive has no payload for platform '{sub}'")
        else:
            src_root = payload
            dst_root = PACKAGE_DIR / target_rel

        dst_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_root, dst_root, dirs_exist_ok=True, symlinks=True)



def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _release_asset_digests(tag: str) -> dict:
    """Return asset-name to published-digest mapping for release *tag*.

    The digests come from the GitHub release API rather than from local files,
    so they are published provenance: checking against them detects a corrupt
    or replaced download. A manifest generated from this machine's copy would
    only detect in-repo substitution, which is not the risk here.
    """
    import json

    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{tag}"
    req = Request(
        api_url,
        headers={
            "User-Agent": "flopyarcade-fetch/0.8",
            "Accept": "application/vnd.github.v3+json",
        },
    )
    with urlopen(req) as resp:
        data = json.loads(resp.read())
    return {
        asset.get("name"): asset["digest"]
        for asset in data.get("assets", [])
        if asset.get("digest")
    }


def verify_tarball_digest(tarball: Path, tag: str, asset_name: str) -> str:
    """Raise unless *tarball* matches the digest GitHub publishes for it.

    ``tarfile.is_tarfile`` only proves the bytes are *a* tarball; a truncated
    or substituted download can still be a valid-looking archive. This check
    fails closed: a mismatch, a release with no published digest, and an
    unreachable API all raise instead of passing silently.

    Set ``FLOPYARCADE_NO_DIGEST_VERIFY=1`` to skip it (air-gapped mirrors).
    """
    if os.environ.get("FLOPYARCADE_NO_DIGEST_VERIFY"):
        print("  ! digest verification disabled (FLOPYARCADE_NO_DIGEST_VERIFY=1)")
        return ""

    try:
        published = _release_asset_digests(tag)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot verify the digest of {asset_name}: could not read release "
            f"{tag} ({exc}). Refusing to trust unverified bytes."
        ) from exc

    expected = published.get(asset_name)
    if not expected:
        raise RuntimeError(
            f"GitHub publishes no digest for {asset_name} on release {tag}. "
            "Refusing to trust unverified bytes; set "
            "FLOPYARCADE_NO_DIGEST_VERIFY=1 to override."
        )

    actual = f"sha256:{_sha256(tarball)}"
    if actual != expected:
        raise RuntimeError(
            f"Digest mismatch for {asset_name}. The download is corrupt or was "
            f"replaced; refusing to extract it. published={expected} "
            f"downloaded={actual}"
        )

    print(f"  digest verified ({expected.split(':', 1)[-1][:16]}...)")
    return actual


def _download(url: str, dest: Path, description: str) -> None:
    """Download a file from *url* to *dest* with a progress bar."""
    print(f"  Downloading {description}...")
    print(f"  URL: {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = Request(url, headers={"User-Agent": "flopyarcade-fetch/0.7"})
        with urlopen(req) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)", end="", flush=True)
        if total:
            print()  # newline after progress
        tmp.rename(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def fetch_artifact(name: str, tag: str = "latest") -> Path:
    """Download and extract a single named artifact. Returns the target dir."""
    if name not in ARTIFACTS:
        raise ValueError(f"Unknown artifact '{name}'. Choose from: {', '.join(ARTIFACTS)}")

    target_rel, description = ARTIFACTS[name]
    target_dir = PACKAGE_DIR / target_rel

    # Skip only when this platform's payload is already usable.
    if artifact_ready(name):
        print(f"  ✓ {name} already present at {target_dir}")
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)

    # Determine the tag: "latest" means use the release/latest redirect
    if tag == "latest":
        # Use the GitHub API to find the latest release tag
        import json
        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
        req = Request(api_url, headers={"User-Agent": "flopyarcade-fetch/0.7", "Accept": "application/vnd.github.v3+json"})
        with urlopen(req) as resp:
            data = json.loads(resp.read())
        tag = data["tag_name"]
        print(f"  Latest release: {tag}")

    # Release assets are named "<tag>_<name>.tar.gz" (see
    # tools/publish_artifacts.py). "<name>_<tag>" does not exist and 404s.
    artifact_filename = f"{tag}_{name}.tar.gz"
    url = f"{BASE_URL}/{tag}/{artifact_filename}"

    # Download to temp, then extract
    with tempfile.TemporaryDirectory() as tmpdir:
        tarball = Path(tmpdir) / artifact_filename
        _download(url, tarball, description)

        # Prove the bytes are the ones GitHub published, before extracting.
        # ``is_tarfile`` only proves the payload is *a* tarball; a truncated
        # or substituted download can still be a valid-looking archive.
        verify_tarball_digest(tarball, tag, artifact_filename)

        # Verify it's a valid tarball
        if not tarfile.is_tarfile(tarball):
            raise RuntimeError(f"Downloaded file is not a valid tar.gz: {url}")

        target_dir.mkdir(parents=True, exist_ok=True)
        _extract_payload(tarball, target_rel, name)

    # Verify extraction
    if not any(target_dir.iterdir()):
        raise RuntimeError(f"Extraction produced no files in {target_dir}")

    print(f"  ✓ {name} installed to {target_dir}")
    return target_dir


def verify_artifact(name: str) -> bool:
    """Check whether a named artifact is usable on the current platform."""
    return artifact_ready(name)


def ensure_artifact(name: str, timeout: float = 900.0) -> bool:
    """Fetch *name* on demand. Never raises.

    Returns whether the artifact is usable afterwards. Network outages, rate
    limits and unknown releases degrade to ``False`` so callers skip instead of
    failing a run. ``FLOPYARCADE_NO_AUTO_FETCH=1`` disables fetching entirely
    (offline CI, sandboxed runs, or CI that restores the binaries itself).
    """
    if artifact_ready(name):
        return True
    if os.environ.get("FLOPYARCADE_NO_AUTO_FETCH"):
        return False
    previous = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(timeout)
        fetch_artifact(name)
    except Exception as exc:
        print(f"  ! auto-fetch of '{name}' failed: {exc}", file=sys.stderr)
        return False
    finally:
        socket.setdefaulttimeout(previous)
    return artifact_ready(name)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="flopyarcade-fetch",
        description="Download large FloPyArcade artifacts (simulators, surrogates, policy models) from GitHub Releases.",
    )
    parser.add_argument("--simulators", action="store_true", help="Fetch MODFLOW standalone binaries")
    parser.add_argument("--surrogates", action="store_true", help="Fetch Green's-function lookup tables")
    parser.add_argument("--policymodels", action="store_true", help="Fetch pre-trained Ray policy checkpoints")
    parser.add_argument("--all", action="store_true", help="Fetch all artifacts")
    parser.add_argument("--verify", action="store_true", help="Only verify presence, do not download")
    parser.add_argument("--tag", default="latest", help="Release tag (default: latest)")
    args = parser.parse_args()

    if args.verify:
        names = list(ARTIFACTS.keys()) if args.all else [
            n for n, flag in [("simulators", args.simulators), ("surrogates", args.surrogates), ("policymodels", args.policymodels)] if flag
        ]
        if not names:
            print("Usage: flopyarcade-fetch --verify --all")
            return 1
        all_ok = True
        for name in names:
            ok = verify_artifact(name)
            status = "✓ OK" if ok else "✗ MISSING"
            print(f"  {status}  {name}")
            if not ok:
                all_ok = False
        return 0 if all_ok else 1

    names = []
    if args.all:
        names = list(ARTIFACTS.keys())
    else:
        for name, flag in [("simulators", args.simulators), ("surrogates", args.surrogates), ("policymodels", args.policymodels)]:
            if flag:
                names.append(name)

    if not names:
        parser.print_help()
        return 1

    print(f"\nFloPyArcade artifact fetcher  (repo: {GITHUB_REPO})")
    print(f"{'=' * 60}")

    failed = []
    for name in names:
        _, description = ARTIFACTS[name]
        print(f"\n[{name}] {description}")
        try:
            fetch_artifact(name, tag=args.tag)
        except Exception as exc:
            print(f"  ✗ FAILED: {exc}", file=sys.stderr)
            failed.append(name)

    if failed:
        print(f"\n❌ Failed: {', '.join(failed)}")
        return 1

    print(f"\n✅ All {len(names)} artifact(s) fetched successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
