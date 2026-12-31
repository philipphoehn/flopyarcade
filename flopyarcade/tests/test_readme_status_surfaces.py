"""Guards for the two externally visible README surfaces: badges and PyPI.

Both defects this file protects against were invisible inside the repository and
only showed up on the rendered page.

1. A coverage badge pinned to a branch name goes stale the moment the default
   branch is renamed or the branch stops receiving uploads. This repository was
   renamed ``master`` -> ``main``; the badge kept the old segment, so the GitHub
   main page rendered ``0%`` while Codecov reported 78% for the same repository.
   Codecov's branch-agnostic endpoint (``/gh/<owner>/<repo>/graph/badge.svg``)
   has no branch segment to go stale and always reports the value the badge's
   click-through target shows.

2. ``pyproject.toml`` declares ``readme = "README.md"``, so PyPI renders the
   same file GitHub does. The published description therefore always lags the
   checkout by one release, which is expected; what must not happen is a second
   long-description source (``long_description`` in metadata, a ``setup.py``, a
   ``README.rst``) that could drift from ``README.md`` unnoticed.

The checks read repository files only. They issue no network requests and
launch no simulation code; one check runs ``git ls-files`` to prove a link
target is committed rather than merely present on this disk.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SLUG = "philipphoehn/flopyarcade"
README_FILES = ("README.md", "README_legacy.md")

# Badge endpoints that carry no branch segment.
BRANCH_AGNOSTIC_BADGE = f"https://codecov.io/gh/{SLUG}/graph/badge.svg"

# Any codecov badge URL with a branch segment is a staleness candidate.
CODECOV_URL = re.compile(rf"https://codecov\.io/gh/{re.escape(SLUG)}/[^)\s\"]*")
BRANCH_SEGMENT = re.compile(r"/branch/|/trees/|/commit/")

# Repo references to a hardcoded branch that is not the default one. ``master``
# no longer exists as a ref, so such links resolve only through a legacy alias.
HARD_PINNED_LINK = re.compile(rf"github(?:usercontent)?\.com/{re.escape(SLUG)}/(?:raw/)?(?:blob/)?master\b")

# A nested badge is ``[![label](image_url)](click_through_url)``, so this must match
# a *target*, not an image. An image-only pattern consumes the inner URL and never
# sees the outer target -- which is how a relative ``LICENSE`` link escaped this
# check while the module still reported green.
MD_LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(?:```|~~~)")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _markdown_lines(path: Path):
    """Yield (line_number, text) for lines outside fenced code blocks."""
    fenced = False
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            yield number, line


def _readme_files():
    return [REPO_ROOT / name for name in README_FILES]


class TestCoverageBadgeIsBranchAgnostic:
    """The coverage badge must report the official Codecov value permanently."""

    def test_every_codecov_url_is_branch_agnostic(self):
        offenders = []
        for readme in _readme_files():
            for number, line in _markdown_lines(readme):
                for match in CODECOV_URL.finditer(line):
                    url = match.group(0)
                    if BRANCH_SEGMENT.search(url):
                        offenders.append(f"{readme.name}:{number}: {url}")
        assert not offenders, (
            "Codecov badge URLs must not carry a branch segment; a renamed or "
            "un-uploaded branch renders 0% while the dashboard shows the real "
            "value. Use " + BRANCH_AGNOSTIC_BADGE + ". Found: " + ", ".join(offenders)
        )

    def test_branch_agnostic_badge_is_present(self):
        present = [
            readme.name
            for readme in _readme_files()
            if BRANCH_AGNOSTIC_BADGE in readme.read_text(encoding="utf-8")
        ]
        assert "README.md" in present, "README.md must carry the branch-agnostic coverage badge"

    def test_badge_click_through_target_is_the_codecov_repo_page(self):
        """Badge image and click-through target must come from the same source.

        A badge markup is nested: ``[![label](image_url)](click_through_url)``.
        If those two disagree, the number shown on GitHub and the number on the
        page a reader clicks through to can differ, which is exactly the report
        that started this check.
        """
        text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        target = f"https://codecov.io/gh/{SLUG}"
        expected = f"[![Coverage]({BRANCH_AGNOSTIC_BADGE})]({target})"
        assert expected in text, (
            "The coverage badge image must be the branch-agnostic endpoint and "
            "must link to " + target + " so the badge and the click-through "
            "page report the same number. Expected: " + expected
        )


class TestNoStaleBranchReferences:
    """A default-branch rename must not leave dead links behind."""

    def test_no_hard_pinned_master_links_in_markdown(self):
        offenders = []
        for readme in _readme_files():
            for number, line in _markdown_lines(readme):
                for match in HARD_PINNED_LINK.finditer(line):
                    offenders.append(f"{readme.name}:{number}: {match.group(0)}")
        assert not offenders, (
            "Tracked markdown must not pin the removed 'master' branch. Use the "
            "rename-proof 'HEAD' ref or the branch-agnostic badge. Found: "
            + ", ".join(offenders)
        )


class TestReadmeRelativeTargetsResolve:
    """Relative links are what PyPI cannot resolve from the repository root."""

    def _relative_targets(self, readme: Path):
        for number, line in _markdown_lines(readme):
            for match in MD_LINK_TARGET.finditer(line):
                target = match.group(1)
                if target.startswith("#") or SCHEME.match(target):
                    continue
                path = target.split("#", 1)[0].strip()
                if not path:
                    continue
                yield number, path.rstrip("/")

    def test_every_relative_target_exists_in_the_checkout(self):
        missing = []
        for readme in _readme_files():
            for number, path in self._relative_targets(readme):
                if not (REPO_ROOT / path).exists():
                    missing.append(f"{readme.name}:{number}: {path}")
        assert not missing, (
            "README link targets must exist in the repository; a target that is "
            "missing renders as a dead link on GitHub and on PyPI. Found: "
            + ", ".join(missing)
        )

    def test_relative_targets_are_committed(self):
        """An on-disk target that git does not track still breaks for readers."""
        import subprocess

        untracked = []
        paths = sorted({path for readme in _readme_files()
                        for _number, path in self._relative_targets(readme)})
        if not paths:
            return
        result = subprocess.run(
            ["git", "ls-files", "--", *paths],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            return  # not a git checkout: nothing to assert
        tracked = {line.strip() for line in result.stdout.splitlines() if line.strip()}
        for path in paths:
            covered = any(name == path or name.startswith(path + "/") for name in tracked)
            if not covered:
                untracked.append(path)
        assert not untracked, (
            "These README link targets are not tracked by git, so they are "
            "absent from the checkout readers see: " + ", ".join(untracked)
        )


class TestPypiReadmeIsSingleSourced:
    """PyPI and GitHub must render one and the same file."""

    def test_pyproject_declares_readme_md(self):
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert re.search(r'^readme\s*=\s*"README\.md"', text, re.MULTILINE), (
            "pyproject.toml must set readme = \"README.md\" so PyPI renders the "
            "same file GitHub does"
        )

    def test_no_competing_long_description_source(self):
        """A second description source could drift from README.md unnoticed."""
        assert not (REPO_ROOT / "setup.py").exists(), (
            "setup.py must not reappear alongside pyproject.toml; it is a second "
            "source for the long description"
        )
        assert not (REPO_ROOT / "setup.cfg").exists(), (
            "setup.cfg must not reappear alongside pyproject.toml; long_description "
            "there is a second source for the PyPI README"
        )
        assert not (REPO_ROOT / "README.rst").exists(), (
            "README.rst would compete with README.md as the published description"
        )

    def test_published_readme_is_markdown(self):
        """The declared content type must match what the file actually is."""
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(
            r'^\[project\](.*?)(?=^\[)', text, re.MULTILINE | re.DOTALL
        )
        assert match is not None, "[project] table not found in pyproject.toml"
        block = match.group(1)
        if "description-content-type" in block:
            declared = re.search(
                r'^description-content-type\s*=\s*"([^"]+)"', block, re.MULTILINE
            )
            assert declared is not None
            assert declared.group(1) == "text/markdown", (
                "README.md is Markdown; the declared content type must agree"
            )


# Absolute repository URLs. The ``HEAD`` ref is resolved by GitHub and
# raw.githubusercontent.com to whatever the default branch currently is, so
# these survive a default-branch rename.
REPO_URL = re.compile(
    rf"https://(?:raw\.githubusercontent\.com|github\.com)/{re.escape(SLUG)}"
    rf"/(?:(blob/)?HEAD/)([^)\s]+)"
)
# The same host and repository, but with a hardcoded branch instead of HEAD.
PINNED_REPO_URL = re.compile(
    rf"https://(?:raw\.githubusercontent\.com|github\.com)/{re.escape(SLUG)}"
    rf"/(?:blob|raw)/(?!HEAD/)[^)\s]+"
)


class TestRepoAssetUrlsAreAbsolute:
    """PyPI renders README.md verbatim and cannot resolve repo-relative paths.

    Measured on the published page: PyPI proxies images through its Camo
    service and forwards the repository-relative path unchanged, and Camo
    returns 404 for it, while every absolute URL returns 200. The published
    README therefore has to carry absolute URLs.
    """

    def _targets(self, readme: Path):
        for number, line in _markdown_lines(readme):
            for match in MD_LINK_TARGET.finditer(line):
                target = match.group(1)
                if target.startswith("#"):
                    continue
                yield number, target

    def test_readme_md_has_no_relative_targets(self):
        """README.md is the file PyPI publishes; relative paths break there."""
        relative = [
            f"{number}: {target}"
            for number, target in self._targets(REPO_ROOT / "README.md")
            if not SCHEME.match(target)
        ]
        assert not relative, (
            "Repo-relative targets are unresolvable on PyPI, which publishes "
            "README.md verbatim. Use absolute URLs on the HEAD ref. Found: "
            + ", ".join(relative)
        )

    def test_no_branch_pinned_repo_urls(self):
        """A hardcoded branch name is what made the Codecov badge read 0%."""
        offenders = []
        for readme in _readme_files():
            for number, line in _markdown_lines(readme):
                for match in PINNED_REPO_URL.finditer(line):
                    offenders.append(f"{readme.name}:{number}: {match.group(0)}")
        assert not offenders, (
            "Repository URLs must use the rename-proof 'HEAD' ref rather than a "
            "hardcoded branch name. Found: " + ", ".join(offenders)
        )

    def test_every_absolute_repo_url_resolves_to_a_file_in_the_checkout(self):
        """An absolute URL is only correct if the file it names really exists."""
        broken = []
        checked = 0
        for readme in _readme_files():
            for number, line in _markdown_lines(readme):
                for match in REPO_URL.finditer(line):
                    checked += 1
                    if not (REPO_ROOT / match.group(2)).exists():
                        broken.append(f"{readme.name}:{number}: {match.group(2)}")
        assert checked > 0, "expected absolute repository URLs in the READMEs"
        assert not broken, (
            "These absolute repository URLs name files that are absent from the "
            "checkout, so they are broken links: " + ", ".join(broken)
        )


# Version declaration sites. The same release is written in four places, and when
# they disagree the version on PyPI, in the built docs, in the installed package
# and in the changelog stop describing one artifact. This is not hypothetical:
# releasing 0.8.13 moved ``pyproject.toml`` while ``docs/conf.py`` and
# ``flopyarcade/__init__.py`` still fell back to 0.8.12.
PYPROJECT_VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)
DOCS_RELEASE = re.compile(r'^\s*release\s*=\s*"([^"]+)"', re.MULTILINE)
PACKAGE_FALLBACK = re.compile(r"^\s*return\s+'([0-9][^']*)'\s*$", re.MULTILINE)
CHANGELOG_RELEASE = re.compile(r"^##\s+\[([^\]]+)\]", re.MULTILINE)

# The PyPI badge must query PyPI when it is rendered. A static badge such as
# ``shields.io/badge/version-0.8.13-orange`` freezes the number at publish time
# and can never be synchronised again, which is the defect this pair guards.
PYPI_BADGE_URL = "https://img.shields.io/pypi/v/flopyarcade.svg"
PYPI_PROJECT_URL = "https://pypi.org/project/flopyarcade/"
BADGE_IMAGE_URL = re.compile(r"https://img\.shields\.io/[^)\s]*")
SEMVER_LITERAL = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def _declared_version(path: Path, pattern, source: str) -> str:
    match = pattern.search(path.read_text(encoding="utf-8"))
    assert match is not None, f"no version declaration matched in {source}"
    return match.group(1)


class TestVersionSitesAreSynchronized:
    """One release must be declared identically wherever it is declared."""

    def test_pyproject_docs_and_package_report_one_version(self):
        sites = {
            "docs/conf.py": _declared_version(
                REPO_ROOT / "docs" / "conf.py", DOCS_RELEASE, "docs/conf.py"),
            "flopyarcade/__init__.py": _declared_version(
                REPO_ROOT / "flopyarcade" / "__init__.py",
                PACKAGE_FALLBACK, "flopyarcade/__init__.py"),
        }
        reference = _declared_version(
            REPO_ROOT / "pyproject.toml", PYPROJECT_VERSION, "pyproject.toml")
        drift = {name: value for name, value in sites.items() if value != reference}
        assert not drift, (
            "The release declared in pyproject.toml (" + reference + ") must equal "
            "the docs release and the package fallback. Otherwise the version "
            "published to PyPI, built into the docs and reported by the installed "
            "package describe different artifacts. Found: "
            + ", ".join(f"{name}={value}" for name, value in drift.items())
        )

    def test_changelog_documents_the_current_release(self):
        """A changelog leading with an older release means the bump went undocumented."""
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        match = CHANGELOG_RELEASE.search(changelog)
        assert match is not None, "CHANGELOG.md must carry a '## [version]' heading"
        reference = _declared_version(
            REPO_ROOT / "pyproject.toml", PYPROJECT_VERSION, "pyproject.toml")
        assert match.group(1) == reference, (
            "The newest CHANGELOG.md entry must be the release being published. "
            "Expected [" + reference + "], found [" + match.group(1) + "]"
        )


class TestPypiBadgeTracksThePublishedVersion:
    """The badge must read PyPI at render time, never carry a frozen version."""

    def test_pypi_badge_is_the_live_pypi_endpoint(self):
        text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        expected = f"[![PyPI]({PYPI_BADGE_URL})]({PYPI_PROJECT_URL})"
        assert expected in text, (
            "The PyPI badge must query the package name at render time and link to "
            "the project page so it always shows the latest release. Expected: "
            + expected
        )

    def test_no_badge_image_url_carries_a_version_literal(self):
        """A literal version can never synchronise with the next release."""
        seen = 0
        offenders = []
        for readme in _readme_files():
            for number, line in _markdown_lines(readme):
                for match in BADGE_IMAGE_URL.finditer(line):
                    seen += 1
                    if SEMVER_LITERAL.search(match.group(0)):
                        offenders.append(f"{readme.name}:{number}: {match.group(0)}")
        assert seen > 0, "expected badge image URLs in the READMEs"
        assert not offenders, (
            "Badge image URLs must not contain a version literal; freeze the "
            "number and it stops tracking the release on PyPI. Found: "
            + ", ".join(offenders)
        )
