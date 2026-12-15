#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Headless multi-frame render test for surrogate mode.

Verifies that a surrogate episode VERIFIABLY animates:
  (a) runs 3 steps
  (b) shows the particle moving (particleCoords change)
  (c) shows time/score advancing
  (d) produces 3 rgb_array frames that are NOT byte-identical (max pixel diff > 1)
  (e) emits no 'Ignoring fixed y limits' spam
"""
import os
import sys
import logging
import numpy as np
import pytest

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib
matplotlib.use('Agg')

from flopyarcade import FloPyEnv


@pytest.fixture(autouse=True)
def _no_matplotlib_warnings():
    """Suppress and capture matplotlib warnings for assertion."""
    import io
    captured = io.StringIO()
    old_stderr = sys.stderr
    sys.stderr = captured
    yield captured
    sys.stderr = old_stderr


def _run_env(envtype, seed=42, n_steps=3):
    """Run a surrogate env for n_steps and collect frames + metadata."""
    env = FloPyEnv(ENVTYPE=envtype, surrogate='greens', flagRender=True)
    obs, info = env.reset(seed=seed)
    actions = [env.actionSpace[i % len(env.actionSpace)] for i in range(n_steps)]

    frames = []
    particle_coords = [list(env.particleCoords)]  # include initial position
    time_steps = [env.timeStep]

    for i in range(n_steps):
        obs, reward, terminated, truncated, info = env.step(actions[i])
        particle_coords.append(list(env.particleCoords))
        time_steps.append(env.timeStep)
        frame = env.render(mode='rgb_array')
        assert frame is not None, f"{envtype}: render() returned None at step {i+1}"
        assert frame.ndim == 3 and frame.shape[2] >= 3, (
            f"{envtype}: bad frame shape {frame.shape} at step {i+1}"
        )
        frames.append(frame)

    return env, frames, particle_coords, time_steps


class TestSurrogateRenderFrames:
    """Verify surrogate episodes animate (distinct frames, moving particle, advancing time)."""

    @pytest.mark.parametrize('envtype', ['3s-d', '4s-d'])
    def test_surrogate_animates(self, envtype, _no_matplotlib_warnings):
        """Core success criteria for surrogate rendering."""
        env, frames, particle_coords, time_steps = _run_env(envtype)

        # (a) ran 3 steps
        assert len(frames) == 3

        # (b) particle moved (at least one coordinate changed across steps)
        flat = [tuple(pc) for pc in particle_coords]
        unique_positions = set(flat)
        assert len(unique_positions) >= 2, (
            f"{envtype}: particle never moved: {particle_coords}"
        )

        # (c) time advancing
        assert time_steps[0] < time_steps[1] < time_steps[2], (
            f"{envtype}: time not advancing: {time_steps}"
        )
        # format_time shows > 0 days
        time_str = env.format_time()
        assert not time_str.startswith('0 d'), f"{envtype}: time shows 0 d: {time_str}"

        # (d) frames are NOT byte-identical (max pixel diff > 1)
        for i in range(len(frames) - 1):
            diff = np.abs(frames[i].astype(np.int16) - frames[i + 1].astype(np.int16))
            maxdiff = int(diff.max())
            assert maxdiff > 1, (
                f"{envtype}: frames {i} and {i+1} are byte-identical (maxdiff={maxdiff})"
            )

        # (e) no 'Ignoring fixed y limits' spam
        captured = _no_matplotlib_warnings.getvalue()
        assert 'Ignoring fixed' not in captured, (
            f"{envtype}: 'Ignoring fixed' warning detected in output: {captured[:200]}"
        )

    @pytest.mark.parametrize('envtype', ['3s-d', '4s-d'])
    def test_head_field_changes(self, envtype, _no_matplotlib_warnings):
        """Head field min/max should change between steps."""
        env = FloPyEnv(ENVTYPE=envtype, surrogate='greens', flagRender=True)
        env.reset(seed=42)
        head_ranges = []
        for i in range(3):
            action = env.actionSpace[i % len(env.actionSpace)]
            env.step(action)
            h = np.squeeze(env.heads)
            head_ranges.append((float(h.min()), float(h.max())))

        # At least one range should differ (well rate changed)
        ranges_changed = any(
            abs(r1[0] - r2[0]) > 1e-6 or abs(r1[1] - r2[1]) > 1e-6
            for r1, r2 in zip(head_ranges, head_ranges[1:])
        )
        assert ranges_changed, f"{envtype}: head field identical across all steps: {head_ranges}"

    @pytest.mark.parametrize('envtype', ['3s-d', '4s-d'])
    def test_save_pngs(self, envtype, _no_matplotlib_warnings):
        """Save comparison PNGs for visual verification."""
        outdir = '/tmp/render_verify'
        os.makedirs(outdir, exist_ok=True)
        _, frames, _, _ = _run_env(envtype)
        from PIL import Image
        for i, f in enumerate(frames):
            path = os.path.join(outdir, f'{envtype.replace("-", "")}_frame_{i}.png')
            Image.fromarray(f[:, :, :3]).save(path)
        assert all(
            os.path.exists(os.path.join(outdir, f'{envtype.replace("-", "")}_frame_{i}.png'))
            for i in range(3)
        )
