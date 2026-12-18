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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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

    # Skip if already present
    if target_dir.exists() and any(target_dir.iterdir()):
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

    artifact_filename = f"{name}_{tag}.tar.gz"
    url = f"{BASE_URL}/{tag}/{artifact_filename}"

    # Download to temp, then extract
    with tempfile.TemporaryDirectory() as tmpdir:
        tarball = Path(tmpdir) / artifact_filename
        _download(url, tarball, description)

        # Verify it's a valid tarball
        if not tarfile.is_tarfile(tarball):
            raise RuntimeError(f"Downloaded file is not a valid tar.gz: {url}")

        # Extract into target_dir
        with tarfile.open(tarball, "r:gz") as tf:
            # Security: ensure no absolute paths or .. traversal
            for member in tf.getmembers():
                if member.name.startswith("/") or ".." in member.name.split("/"):
                    raise RuntimeError(f"Unsafe path in tarball: {member.name}")
            tf.extractall(target_dir)

    # Verify extraction
    if not any(target_dir.iterdir()):
        raise RuntimeError(f"Extraction produced no files in {target_dir}")

    print(f"  ✓ {name} installed to {target_dir}")
    return target_dir


def verify_artifact(name: str) -> bool:
    """Check whether a named artifact is present and non-empty."""
    if name not in ARTIFACTS:
        return False
    target_rel, _ = ARTIFACTS[name]
    target_dir = PACKAGE_DIR / target_rel
    if not target_dir.exists():
        return False
    files = [f for f in target_dir.rglob("*") if f.is_file()]
    return len(files) > 0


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
