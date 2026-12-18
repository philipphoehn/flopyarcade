"""Publish large artifacts as tar.gz files to a GitHub Release.

Usage:
    python tools/publish_artifacts.py --tag v0.8.0 --all
    python tools/publish_artifacts.py --tag v0.8.0 --simulators
    python tools/publish_artifacts.py --tag v0.8.0 --surrogates
    python tools/publish_artifacts.py --tag v0.8.0 --policymodels

Requires:
    - GITHUB_TOKEN env var (or --token) with `repo` scope
"""

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS = {
    "simulators": {
        "src_dir": "flopyarcade/simulators",
        "tarball": "{tag}_simulators.tar.gz",
        "description": "MODFLOW standalone binaries",
    },
    "surrogates": {
        "src_dir": "flopyarcade/surrogates/data",
        "tarball": "{tag}_surrogates.tar.gz",
        "description": "Green's-function lookup tables",
    },
    "policymodels": {
        "src_dir": "flopyarcade/examples/policymodels",
        "tarball": "{tag}_policymodels.tar.gz",
        "description": "Pre-trained Ray policy checkpoints",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tarball(name: str, tag: str, out_dir: Path) -> Path:
    """Create a tar.gz for one artifact. Returns the tarball path."""
    info = ARTIFACTS[name]
    src = REPO_ROOT / info["src_dir"]
    if not src.exists():
        raise FileNotFoundError(f"{src} does not exist")

    out_dir.mkdir(parents=True, exist_ok=True)
    tarball_path = out_dir / info["tarball"].format(tag=tag)

    print(f"  Building {tarball_path.name} from {src}")
    with tarfile.open(tarball_path, "w:gz") as tf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                arcname = f.relative_to(REPO_ROOT)
                tf.add(f, arcname=str(arcname))

    size_mb = tarball_path.stat().st_size / 1e6
    sha = _sha256(tarball_path)
    print(f"  OK {tarball_path.name}  ({size_mb:.1f} MB, sha256: {sha[:16]}...)")
    return tarball_path


def upload_to_release(tarball: Path, tag: str, token: str) -> None:
    """Upload a tarball as an attachment to the GitHub release for *tag*."""
    api = "https://api.github.com/repos/philipphoehn/FloPyArcade/releases"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }

    # Try to find existing release
    req = urllib.request.Request(f"{api}/tags/{tag}", headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            release = json.loads(resp.read())
            upload_url = release["upload_url"].split("{?name,label}")[0]
    except urllib.error.HTTPError:
        body = json.dumps({"tag_name": tag, "name": tag, "draft": False}).encode()
        req = urllib.request.Request(api, data=body, headers={**headers, "Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as resp:
            release = json.loads(resp.read())
            upload_url = release["upload_url"].split("{?name,label}")[0]

    # Upload asset
    filename = tarball.name
    upload_headers = {
        "Authorization": f"token {token}",
        "Content-Type": "application/gzip",
    }
    with open(tarball, "rb") as f:
        data = f.read()
    req = urllib.request.Request(
        f"{upload_url}?name={filename}",
        data=data,
        headers=upload_headers,
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        asset = json.loads(resp.read())
        print(f"  OK Uploaded {filename} to release {tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and publish FloPyArcade artifacts to a GitHub Release.")
    parser.add_argument("--tag", required=True, help="Release tag, e.g. v0.8.0")
    parser.add_argument("--all", action="store_true", help="Build and upload all artifacts")
    parser.add_argument("--simulators", action="store_true")
    parser.add_argument("--surrogates", action="store_true")
    parser.add_argument("--policymodels", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Build tarballs locally, do not upload")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="GitHub PAT (or set GITHUB_TOKEN)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "dist"), help="Output directory for tarballs")
    args = parser.parse_args()

    names = []
    if args.all:
        names = list(ARTIFACTS.keys())
    else:
        for n, flag in [("simulators", args.simulators), ("surrogates", args.surrogates), ("policymodels", args.policymodels)]:
            if flag:
                names.append(n)
    if not names:
        parser.print_help()
        return 1

    out_dir = Path(args.out_dir)
    print(f"\nFloPyArcade artifact publisher  (tag: {args.tag})")
    print("=" * 60)

    for name in names:
        print(f"\n[{name}] {ARTIFACTS[name]['description']}")
        try:
            tarball = build_tarball(name, args.tag, out_dir)
            if not args.build_only:
                if not args.token:
                    print("  WARN --token / GITHUB_TOKEN required for upload (use --build-only to skip)")
                    continue
                upload_to_release(tarball, args.tag, args.token)
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            return 1

    print("\nDONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
