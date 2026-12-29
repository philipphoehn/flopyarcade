"""Golden-oracle provenance and reachability contract.

A golden baseline is only an oracle if it is reproducible and reachable. Two
defects have already cost real CI time on this repo:

* An unexplained baseline. ``test_solver_parity.py`` asserted an episode length
  that the reference solver legitimately did not produce, and stayed red for 40
  runs because nobody could tell which side was wrong.
* A baseline nobody can regenerate, so a legitimate change looks like a defect.

These tests pin the provenance sidecar to ``golden_outputs.json`` and assert
that every recorded step count is achievable, so a false oracle fails here with
an explanation instead of in a parity test with a cryptic assertion.
"""

import json
import math
import pathlib

import pytest

TESTS_DIR = pathlib.Path(__file__).parent
GOLDEN_PATH = TESTS_DIR / "golden_outputs.json"
META_PATH = TESTS_DIR / "golden_outputs.meta.json"


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN_PATH) as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def meta():
    with open(META_PATH) as handle:
        return json.load(handle)


def test_sidecar_exists_and_documents_regeneration(meta):
    """Every baseline must state how it is regenerated and within what tolerance."""
    assert meta.get("regenerate"), "provenance must record the regenerate command"
    assert isinstance(meta.get("tolerance"), (int, float))
    assert meta["tolerance"] > 0, "tolerance must be positive"
    assert meta.get("environments"), "provenance must cover the environments"


def test_sidecar_covers_exactly_the_golden_environments(golden, meta):
    """A missing sidecar entry means an unexplained oracle for that environment."""
    assert set(meta["environments"]) == set(golden), (
        "golden_outputs.meta.json and golden_outputs.json describe different "
        "environment sets; regenerate both together"
    )


def test_recorded_step_counts_are_achievable(golden, meta):
    """The sidecar must not claim a step count the baseline does not hold.

    This is the exact class of the 50-versus-47 defect: a length asserted
    somewhere that the producing reference never reaches. The sidecar is the
    authority on what was actually recorded, so the two must agree.
    """
    for key, entry in golden.items():
        recorded = meta["environments"][key]["n_steps"]
        actual = len(entry["steps"])
        assert recorded == actual, (
            f"{key}: provenance records {recorded} steps but the baseline holds "
            f"{actual}; the oracle is not reproducible"
        )


def test_every_recorded_step_is_a_finite_complete_observation(golden, meta):
    """A recorded step must be finite and consistently shaped.

    A NaN or a ragged observation vector would make the golden file an oracle
    for a crash rather than for the model.

    The observation width is checked for internal consistency and against the
    recorded provenance width. It is deliberately NOT compared with
    ``action_space_shape``: that field describes the *action* space. Treating it
    as the observation width was a wrong oracle of the same class as the
    50-versus-47 episode length -- an assertion the data never claimed.
    """
    for key, entry in golden.items():
        widths = set()
        for index, step in enumerate(entry["steps"]):
            assert "reward" in step, f"{key} step {index} has no reward"
            reward = step["reward"]
            assert math.isfinite(reward), f"{key} step {index}: non-finite reward {reward!r}"
            obs = step["obs"]
            assert isinstance(obs, list) and obs, f"{key} step {index}: empty observation"
            for position, value in enumerate(obs):
                assert math.isfinite(value), (
                    f"{key} step {index} obs[{position}]: non-finite value {value!r}"
                )
            widths.add(len(obs))
        assert len(widths) == 1, (
            f"{key}: observation width varies across steps {sorted(widths)}; the "
            f"baseline is not a consistent oracle"
        )
        recorded = meta["environments"][key].get("obs_width")
        assert recorded is not None, f"{key}: provenance records no observation width"
        assert widths == {recorded}, (
            f"{key}: baseline observation width {sorted(widths)} does not match the "
            f"recorded provenance width {recorded}; regenerate the sidecar"
        )

def test_termination_is_recorded_and_consistent(golden, meta):
    """Termination flags must exist and match the provenance summary.

    Termination is why episode lengths differ between backends. Recording it
    here stops a future test from asserting a length that a boundary condition
    legitimately cuts short.
    """
    for key, entry in golden.items():
        for index, step in enumerate(entry["steps"]):
            assert "terminated" in step, f"{key} step {index} has no terminated flag"
            assert "truncated" in step, f"{key} step {index} has no truncated flag"
            assert isinstance(step["terminated"], bool)
            assert isinstance(step["truncated"], bool)

        last = entry["steps"][-1]
        summary = meta["environments"][key]
        assert summary["ends_terminated"] == bool(last["terminated"]), (
            f"{key}: provenance ends_terminated disagrees with the baseline"
        )
        assert summary["ends_truncated"] == bool(last["truncated"]), (
            f"{key}: provenance ends_truncated disagrees with the baseline"
        )


def test_sidecar_seed_matches_baseline(golden, meta):
    """Provenance must name the seed that produced the baseline."""
    for key, entry in golden.items():
        assert meta["environments"][key]["seed"] == entry["seed"], (
            f"{key}: provenance seed does not match the baseline seed"
        )
