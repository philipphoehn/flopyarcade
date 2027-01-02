Tutorial: Green's-Function Surrogate Mode
=========================================

Surrogate mode replaces the per-step MODFLOW solve with a precomputed
Green's-function head field, so a step becomes table lookup plus a NumPy
RK4 advection instead of a MODFLOW/MODPATH subprocess round trip.

This page shows how to enable it, how the step pipeline dispatches, which
tables ship with the package, how to build your own and when the approximation
is acceptable.

Enable surrogate mode
---------------------

The environment keyword is ``surrogate``, with values ``'none'`` (default) and
``'greens'``:

.. code-block:: python

    import flopyarcade

    env = flopyarcade.FloPyEnv(ENVTYPE='4s-d', _seed=42, surrogate='greens')
    obs, info = env.reset(seed=42)
    obs, reward, done, truncated, info = env.step(int(env.action_space.sample()))

There is no ``surrogateMode`` keyword and no ``verbose`` keyword on ``FloPyEnv``.

The same backend can be selected from the command line. ``flopyarcade.play``
exposes ``--surrogatesimulator``, whose help text reads ``surrogate backend:
none, greens (future: mlp, rom)``:

.. code-block:: bash

    python -m flopyarcade.play --envtype 4s-d --surrogatesimulator greens

``flopyarcade/arcade.py`` passes that string through to
``FloPyEnv(surrogate=self.SURROGATESIMULATOR)``, so both routes end at the same
code path.

``'greens'`` needs ``scipy`` (``flopyarcade[surrogates]``): the surrogate uses
``scipy.interpolate.RegularGridInterpolator``. ``env_base._init_surrogate``
raises ``ImportError`` with a ``pip install flopyarcade[surrogates]`` message if
it is missing, and raises ``ValueError`` for any other string value.

Install and check the tables
----------------------------

.. code-block:: bash

    pip install "flopyarcade[surrogates]"
    python -m flopyarcade.fetch --surrogates
    python -m flopyarcade.fetch --verify --surrogates

``fetch --verify`` prints one line per requested artifact group, for example:

.. code-block:: text

      ✓ OK  surrogates

Tables live in the package data directory and are named after the environment
and grid size:

.. code-block:: text

    flopyarcade/surrogates/data/greens_{envtype with _}_{nrow}x{ncol}.npz

For example ``greens_4s_d_100x100.npz``. ``flopyarcade/surrogates/greens_predict.py``
looks for ``greens_{envtype}_{nrow}x{ncol}.npz`` first, then
``greens_{envtype}.npz``, and only then tries to download the file from GitHub.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Question
     - Command
   * - Are the tables present?
     - ``python -m flopyarcade.fetch --verify --surrogates``
   * - Which tables ship here?
     - ``ls flopyarcade/surrogates/data/``
   * - Does my environment have one?
     - ``ls flopyarcade/surrogates/data/ | grep greens_<envtype>``

Twenty ``.npz`` tables live in the package data directory. They total about
280 MB and are gitignored, so neither a fresh clone nor a wheel carries them;
they ship as the ``surrogates`` GitHub release artifact and are fetched on
demand. The environment types without one are ``0s-c``, ``5r-d``, ``5s-d``,
``5s-c-cost``, ``6r-d`` and ``6s-d`` - building them locally is the reliable
route:

.. code-block:: bash

    python -m flopyarcade.surrogates.greens_build --envtype 6s-d
    python -m flopyarcade.surrogates.greens_build --all

``--all`` builds every environment type except ``0s-c``. Each build runs MODFLOW
once per well position, so it takes time on the first run.

If no table matches the environment and grid, ``_find_table`` asks the
``surrogates`` release artifact for it through ``flopyarcade.fetch``, which
resolves the latest release and verifies the download against the digest GitHub
publishes for the asset. A table that is still absent then raises
``FileNotFoundError`` naming the environment, the grid, the
``python -m flopyarcade.fetch --surrogates`` command and the ``greens_build``
command to run. The tables are never served as raw files, because git does not
track them, so a missing table always ends in a ``FileNotFoundError`` that tells
you how to obtain it.

What actually happens per step
------------------------------

``env_base._step_run_simulation`` chooses the solver:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Per-step behaviour
   * - ``surrogate='greens'``, ``nHelperWells == 0``
     - ``run_direct_solver()`` only - sparse LU solve of the head field, no
       MODFLOW-2005 subprocess and no MODPATH particle tracking
   * - ``surrogate='greens'``, helper-well environment (``4*``/``5*``/``6*``)
     - ``GreensSurrogate.predict_from_env`` bilinearly interpolates the
       Green's table for the current well positions/rates, then
       ``rk4_darcy_step`` advects the particle in NumPy
   * - ``surrogate='none'`` (default)
     - ``solver_backend`` decides: MODFLOW subprocess + MODPATH (``'mf2005'``),
       ``'mf6_prt'``, ``'numba'`` (PCG) or ``'direct'`` (SuperLU)

So for the single-well, boundary-action environments (``1s-d``, ``2s-d``,
``3s-d``) surrogate mode is not a lookup at all: ``_step_run_surrogate``
delegates to the direct LU solver. The speed gain there comes from dropping the
MODFLOW and MODPATH subprocesses per step, and the head field is still an exact
linear solve.

The lookup path is used only by the helper-well environments, where one discrete
action moves several wells at once and the head field is superposed from the
table. ``flopyarcade.surrogates`` also exports ``GreensLookupTable`` (exact
dict lookup for single-well / boundary-shift cases), but nothing in the
to-the-environment pipeline imports it - only ``surrogates/__init__.py``
re-exports it.

Measured cost
-------------

Wall-clock per ``step()`` in one container, default 100x100 grid, 20 steps for
the ``1s-d`` rows and 10 steps for the ``4s-d``/``6s-d`` rows, Python 3.13 with
the MODFLOW-2005 executable present:

.. list-table::
   :header-rows: 1
   :widths: 30 24 24

   * - Environment / setting
     - ms per step
     - What runs
   * - ``1s-d`` ``solver_backend='mf2005'``
     - 45.8
     - MODFLOW subprocess + MODPATH
   * - ``1s-d`` ``solver_backend='direct'``
     - 39.7
     - SuperLU solve + MODPATH
   * - ``1s-d`` ``surrogate='greens'``
     - 7.5
     - SuperLU solve, no MODPATH
   * - ``4s-d`` ``solver_backend='mf2005'``
     - 46.9
     - MODFLOW subprocess + MODPATH
   * - ``4s-d`` ``surrogate='greens'``
     - 5.1
     - table interpolation + RK4
   * - ``6s-d`` ``surrogate='greens'``
     - not available
     - no shipped table; build it first

These are timings of one machine with a warm file cache, not a benchmark
protocol; use ``flopyarcade-benchmark`` with the same settings on both modes if
you need a number you can publish.

Accuracy trade-off
------------------

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Use surrogate mode for
     - Because
     - Caveat
   * - Long RL training sweeps on helper-well environments (``4*``/``5*``/``6*``)
     - Every step avoids a MODFLOW subprocess
     - Head field comes from interpolation of a table built on a fixed
       well-position grid (``--ngrid`` default 50) at a fixed grid size
   * - Hyperparameter search on single-well environments
     - Removes MODFLOW/MODPATH subprocess overhead per step
     - MODPATH is not run, so particle-derived observations and rewards are
       not the same as in the default path
   * - Quick smoke tests of a new training script
     - Seconds to first step
     - Not a substitute for the MODFLOW path when reporting results

Stay on the default ``solver_backend='mf2005'`` path when you are validating
hydraulics against an analytical solution, comparing against ``LEADERBOARD.md``
numbers, or using rewards that read head values directly. In that case a
different solver changes the answer, not just the speed.

See also
--------

- :doc:`/concepts` - environments, observations, rewards and the solve path
- :doc:`/troubleshooting` - missing tables and solver errors
- :doc:`/configuration` - ``ENVTYPE`` entries and solver settings
- :doc:`/tutorials/first_env` - running an environment without a surrogate
- :doc:`/tutorials/benchmark_model` - scoring an agent with ``flopyarcade-benchmark``
