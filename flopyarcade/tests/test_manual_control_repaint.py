#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Regression tests for the manual-control rendering freeze.

Symptom: with a surrogate (steps of ~3 ms instead of seconds) the 2D window
showed only the first frame while the CLI episode ran to completion.

Root cause (verified against matplotlib's own source):

* MANUALCONTROL paces the loop via `renderUserInterAction`, which called
  `matplotlib.pyplot.waitforbuttonpress` ->
  `Figure.waitforbuttonpress` -> `_blocking_input.blocking_input_loop`
  -> `canvas.start_event_loop(timeout)`.
* `start_event_loop` only *pumps events* (`flush_events` + sleep); it never
  repaints. So the canvas kept showing frame 0 forever.
* The non-manual path used `pyplot.pause`, which calls `draw_idle()` first,
  which is why it never showed this bug.

Secondary cause of the long white-canvas delay: `_plot_environment` added one
`Rectangle` artist per inactive ibound cell on every frame (O(nRow*nCol)
artists/frame, up to 10 000 on large grids).

These tests assert both fixes against the real code paths.
"""

import numpy as np
from unittest.mock import MagicMock

import pytest

from flopyarcade.render import RenderMixin


# Sub-render methods called by _plot_environment; shadowed per instance so
# the test exercises only the head-field / ibound drawing logic.
_SUB_RENDER_METHODS = (
    'renderWellSafetyZone', 'renderContourLines',
    'renderIdealParticleTrajectory', 'renderTextOnCanvasPumpingRate',
    'renderTextOnCanvasGameOutcome', 'renderParticle',
    'renderParticleTrajectory', 'renderTextOnCanvasTimeAndScore',
    'renderActionBar', 'renderRewardBar', 'renderRemoveAxesTicks',
    'renderSetAxesLimits', 'renderAddAxesTextLabels',
)


class _Canvas:
    """Minimal canvas double recording draw / flush / connect calls."""

    def __init__(self):
        self.draw_calls = 0
        self.flush_calls = 0
        self.connect_calls = []

    def draw(self):
        self.draw_calls += 1

    def flush_events(self):
        self.flush_calls += 1

    def mpl_connect(self, event, callback):
        self.connect_calls.append(event)
        return len(self.connect_calls)

    def mpl_disconnect(self, cid):
        pass


class _Fig:
    def __init__(self, canvas):
        self.canvas = canvas


def _make_env(**overrides):
    """Build a RenderMixin instance wired to a fake figure/canvas."""
    env = object.__new__(RenderMixin)
    canvas = _Canvas()
    env.fig = _Fig(canvas)
    env.canvas = canvas
    env.timeStep = 0
    env.MANUALCONTROL = True
    env.MANUALCONTROLTIME = 0.01
    env.flagFromIPythonNotebook = False
    env.keyPressed = None
    env.captureKeyPress = lambda event: None
    env._key_press_connected = False
    for key, value in overrides.items():
        setattr(env, key, value)
    return env


class TestManualControlRepaints:
    """The manual-control display path must repaint on every frame."""

    def test_draw_called_once_per_frame(self):
        """canvas.draw() must run every frame, not just the first one."""
        env = _make_env()
        draws = []
        for step in range(5):
            env.timeStep = step
            env.renderUserInterAction()
            draws.append(env.canvas.draw_calls)

        assert draws == [1, 2, 3, 4, 5], (
            'canvas.draw() must be called once per frame; got %s' % draws
        )
        assert env.canvas.flush_calls >= 5

    def test_draw_happens_even_when_waitforbuttonpress_never_times_out(self):
        """Reproduces the freeze: waitforbuttonpress returns without redrawing."""
        import flopyarcade.render as render_mod

        env = _make_env()
        real_wait = render_mod.waitforbuttonpress
        render_mod.waitforbuttonpress = lambda timeout=None: None
        try:
            for step in range(3):
                env.timeStep = step
                env.renderUserInterAction()
        finally:
            render_mod.waitforbuttonpress = real_wait

        assert env.canvas.draw_calls == 3

    def test_key_press_handler_connected_once(self):
        """key_press_event must not be re-connected on every frame."""
        env = _make_env()
        for step in range(20):
            env.timeStep = step
            env.renderUserInterAction()

        assert env.canvas.connect_calls.count('key_press_event') == 1


def _env_for_plot_environment(nrow, ncol, ibound):
    """RenderMixin instance with just enough state for _plot_environment."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure

    env = object.__new__(RenderMixin)
    env.fig = Figure(figsize=(3, 3))
    env.ax = env.fig.add_subplot(1, 1, 1)
    env.ax2 = env.ax
    env.ax3 = env.ax
    env.nRow = nrow
    env.nCol = ncol
    env.minX = 0.0
    env.minY = 0.0
    env.extentX = float(ncol)
    env.extentY = float(nrow)
    env.dRow = 1.0
    env.dCol = 1.0
    env.heads = np.zeros((1, nrow, ncol), dtype=np.float64)
    env.ibound = ibound
    env._action_bar_enabled = False
    for name in _SUB_RENDER_METHODS:
        setattr(env, name, MagicMock())
    return env


def _count_artists(env, cls_name):
    return sum(1 for a in env.ax.get_children()
               if type(a).__name__ == cls_name)


class TestIboundOverlayCost:
    """Inactive-cell drawing must be O(1) artists, not O(cells)."""

    def test_inactive_cells_add_one_artist_regardless_of_count(self):
        """1 inactive cell and 40 inactive cells cost the same."""
        cheap = _env_for_plot_environment(10, 10, np.ones((1, 10, 10)))
        cheap._plot_environment()
        n_cheap = _count_artists(cheap, 'QuadMesh')

        ibound = np.ones((1, 10, 10))
        ibound[0, :4, :10] = 0          # 40 inactive cells
        rich = _env_for_plot_environment(10, 10, ibound)
        rich._plot_environment()
        n_rich = _count_artists(rich, 'QuadMesh')

        assert n_cheap == 1              # head field only
        assert n_rich == 2, (
            'inactive-cell overlay must add exactly one artist; got %d'
            % n_rich
        )

    def test_no_rectangle_per_inactive_cell(self):
        """The old loop added one Rectangle per inactive cell.

        matplotlib always contributes exactly one Rectangle child (the
        `Axes` background patch), so the assertion is relative: a grid with
        400 inactive cells must not produce 400 extra Rectangles.
        """
        base_ibound = np.ones((1, 20, 20))  # 0 inactive cells
        base = _env_for_plot_environment(20, 20, base_ibound)
        base._plot_environment()
        base_rects = _count_artists(base, 'Rectangle')

        ibound = np.zeros((1, 20, 20))  # 400 inactive cells
        env = _env_for_plot_environment(20, 20, ibound)
        env._plot_environment()

        assert _count_artists(env, 'Rectangle') == base_rects, (
            'inactive cells must be drawn as a single overlay, not as '
            'per-cell Rectangle patches'
        )

    def test_head_field_rendered_each_call(self):
        """_plot_environment must read self.heads every call."""
        ibound = np.ones((1, 5, 5))
        env = _env_for_plot_environment(5, 5, ibound)

        env.heads = np.zeros((1, 5, 5))
        env._plot_environment()
        first = env.headsplot.get_array()

        env.heads = np.full((1, 5, 5), 42.0)
        env._plot_environment()
        second = env.headsplot.get_array()

        assert not np.array_equal(first, second)
