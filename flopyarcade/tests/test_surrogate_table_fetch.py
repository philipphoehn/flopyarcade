"""Green's-table acquisition: a gitignored data directory cannot be raw-downloaded.

``.gitignore`` prunes ``flopyarcade/surrogates/data/``, so the Green's-function
tables were never committed and ``raw.githubusercontent.com`` can only answer
404 for them. The previous ``_download_table`` pinned the removed ``master``
branch there, which turned the "auto-download" path into dead code whose only
output was a misleading "download failed" error.

``flopyarcade.fetch`` is the channel that exists: it resolves the latest
release and verifies the asset against the digest GitHub publishes for it.

Every test here is network-free -- ``flopyarcade.fetch`` is monkeypatched -- so
a GitHub outage can never surface as a merge-gate failure.
"""

import ast
from pathlib import Path

import pytest

from flopyarcade import fetch
from flopyarcade.surrogates import greens_predict as gp

RELEASES_URL = "https://github.com/philipphoehn/FloPyArcade/releases"


def test_release_artifacts_url_is_a_single_releases_page() -> None:
    """The hint must name one releases page, not a doubled path."""
    url = gp._release_artifacts_url()
    assert url == RELEASES_URL
    assert url.count("/releases") == 1


@pytest.mark.parametrize(
    "table_name,expected_envtype",
    [
        ("greens_3s_d_100x100.npz", "3s-d"),
        ("greens_6s_d.npz", "6s-d"),
        ("greens_1r_c_50x50.npz", "1r-c"),
    ],
)
def test_hint_recovers_the_envtype_from_the_table_name(
    table_name: str, expected_envtype: str
) -> None:
    """The build command in the hint must be runnable for that environment."""
    hint = gp._missing_table_hint(Path("/tmp") / table_name)
    assert f"--envtype {expected_envtype}" in hint


def test_hint_names_both_routes_and_no_raw_file_url() -> None:
    """A missing table must be explained, not just reported."""
    hint = gp._missing_table_hint(Path("/tmp") / "greens_3s_d_100x100.npz")
    assert "flopyarcade.fetch --surrogates" in hint
    assert "greens_build" in hint
    assert "gitignored" in hint
    assert "raw.githubusercontent.com" not in hint
    assert RELEASES_URL in hint


def _executed_strings(module_path: Path) -> list[str]:
    """String literals and identifiers the module actually executes.

    Docstrings are excluded on purpose: this module quotes the removed URL in
    prose to explain why raw downloads cannot work for a gitignored
    directory. A guard that read comments would reject the very explanation
    that stops someone reintroducing the defect, so it reads code only.
    """
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    compound = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    docstrings = set()
    for node in ast.walk(tree):
        if not isinstance(node, compound) or not node.body:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                found.append(node.value)
        elif isinstance(node, ast.Name):
            found.append(node.id)
        elif isinstance(node, ast.Attribute):
            found.append(node.attr)
    return found


def test_no_raw_file_url_is_used_for_the_gitignored_data_dir() -> None:
    """Regression guard for the defect that made auto-download dead code.

    A raw file URL can never serve ``flopyarcade/surrogates/data/`` because
    ``.gitignore`` prunes it, so re-adding one reintroduces dead code whose
    only output is a misleading "download failed" error.
    """
    executed = _executed_strings(Path(gp.__file__))
    offenders = [
        text for text in executed
        if "raw.githubusercontent.com" in text or "urlretrieve" in text
    ]
    assert not offenders, f"gitignored data must not be raw-downloaded: {offenders}"


def test_download_table_uses_the_release_artifact_channel(monkeypatch) -> None:
    """A missing table is obtained through ``flopyarcade.fetch``."""
    calls = []
    target = Path("/tmp") / "greens_probe_3s_d_100x100.npz"

    def ensure_then_materialise(name, *args, **kwargs):
        calls.append(name)
        target.write_bytes(b"npz")
        return True

    monkeypatch.setattr(fetch, "ensure_artifact", ensure_then_materialise)
    monkeypatch.delenv("FLOPYARCADE_NO_AUTO_FETCH", raising=False)
    try:
        assert gp._download_table(target) == target
    finally:
        target.unlink(missing_ok=True)
    assert calls == ["surrogates"]


def test_download_table_honours_the_auto_fetch_opt_out(monkeypatch) -> None:
    """``FLOPYARCADE_NO_AUTO_FETCH=1`` must not reach the network."""
    calls = []
    monkeypatch.setattr(
        fetch,
        "ensure_artifact",
        lambda *a, **k: calls.append(a) or True,
    )
    monkeypatch.setenv("FLOPYARCADE_NO_AUTO_FETCH", "1")

    with pytest.raises(FileNotFoundError) as excinfo:
        gp._download_table(Path("/tmp") / "greens_3s_d_100x100.npz")

    assert calls == []
    assert "flopyarcade.fetch --surrogates" in str(excinfo.value)


def test_download_table_raises_when_the_artifact_still_lacks_the_table(
    monkeypatch,
) -> None:
    """A successful fetch that does not yield the table still raises."""
    monkeypatch.setattr(fetch, "ensure_artifact", lambda *a, **k: False)
    monkeypatch.delenv("FLOPYARCADE_NO_AUTO_FETCH", raising=False)

    missing = Path("/tmp") / "greens_6s_d.npz"
    missing.unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError) as excinfo:
        gp._download_table(missing)
    assert "6s-d" in str(excinfo.value)


def test_find_table_error_explains_how_to_obtain_the_table(
    monkeypatch, tmp_path
) -> None:
    """The top-level error must name the environment, grid and both routes."""
    monkeypatch.setattr(gp, "_DATA_DIR", tmp_path)
    monkeypatch.setenv("FLOPYARCADE_NO_AUTO_FETCH", "1")

    with pytest.raises(FileNotFoundError) as excinfo:
        gp._find_table("3s-d", 100, 100)

    msg = str(excinfo.value)
    assert "3s-d" in msg
    assert "100x100" in msg
    assert "flopyarcade.fetch --surrogates" in msg
    assert "greens_build" in msg
    assert "raw.githubusercontent.com" not in msg


def test_find_table_returns_a_local_table_without_any_fetch(monkeypatch) -> None:
    """A table that is already present must never trigger a download."""
    monkeypatch.setattr(
        fetch,
        "ensure_artifact",
        lambda *a, **k: pytest.fail("a local table must not trigger a download"),
    )
    monkeypatch.delenv("FLOPYARCADE_NO_AUTO_FETCH", raising=False)

    directory = Path("/tmp") / "greens_probe_dir"
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "greens_probe_1x1.npz"
    table.write_bytes(b"npz")
    try:
        monkeypatch.setattr(gp, "_DATA_DIR", directory)
        assert gp._find_table("probe", 1, 1) == table
    finally:
        table.unlink(missing_ok=True)
        directory.rmdir()
