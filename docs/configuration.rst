===============
Configuration
===============

This page documents every keyword argument of ``flopyarcade.FloPyEnv``, the
``env_config`` override dictionary, solver and surrogate selection, and the
effect of naming arguments on files written to disk. Defaults below were
verified by introspecting the signature in ``flopyarcade/env_base.py``
(``EnvBaseMixin.__init__``).

Keyword arguments
-----------------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Argument
     - Default
     - Purpose
   * - ``ENVTYPE``
     - ``'1s-d'``
     - Environment variant; see :doc:`/concepts` for the naming convention and the 26 keys in ``ENV_CONFIG``
   * - ``PATHMF2005``
     - ``None``
     - Override path to the MODFLOW-2005 executable. When ``None``, FloPyArcade expects it under ``flopyarcade/simulators/<platform>/``
   * - ``PATHMP6``
     - ``None``
     - Override path to the MODPATH 6 executable; same lookup rule as ``PATHMF2005``
   * - ``MODELNAME``
     - ``'FloPyArcade'``
     - Model name; truncated to 15 characters and used as the workspace subdirectory name under ``flopyarcade/models/``
   * - ``ANIMATIONFOLDER``
     - ``'FloPyArcade'``
     - Subdirectory name under ``flopyarcade/runs/`` where saved plots are written
   * - ``_seed``
     - ``None``
     - Random seed for reproducibility; see `_seed and determinism`_ below
   * - ``flagSavePlot``
     - ``False``
     - Save observation plots during the episode
   * - ``flagManualControl``
     - ``False``
     - Enable manual keyboard control instead of agent actions
   * - ``manualControlTime``
     - ``0.1``
     - Time interval (seconds) between manual-control steps
   * - ``flagRender``
     - ``False``
     - Render matplotlib frames during the episode
   * - ``NAGENTSTEPS``
     - ``200``
     - Maximum steps per episode
   * - ``nLay``
     - ``1``
     - Number of model layers
   * - ``nRow``
     - ``100``
     - Number of model rows (grid dimension)
   * - ``nCol``
     - ``100``
     - Number of model columns (grid dimension)
   * - ``OBSPREP``
     - ``'perceptron'``
     - Observation preparation: ``'perceptron'`` builds the flattened vector observation, ``'convolution'`` passes the full head field (see :doc:`/concepts`)
   * - ``initWithSolution``
     - ``True``
     - Run one ``keep`` step during initialization so the environment starts from a solved state
   * - ``PATHMF6DLL``
     - ``None``
     - Override path to the MODFLOW 6 shared library used by the ``mf6_prt`` backend
   * - ``solver_backend``
     - ``'mf2005'``
     - Per-step flow solver; values in the table below
   * - ``env_config``
     - ``None``
     - Dictionary of overrides merged onto the keyword defaults (see below)
   * - ``surrogate``
     - ``'none'``
     - ``'none'`` runs the selected solver backend each step; ``'greens'`` replaces it with Green's-function lookup tables (see :doc:`/concepts`)

``env_config`` overrides
------------------------

``_init_env_config`` in ``flopyarcade/env_base.py`` builds a defaults
dictionary from the keyword arguments above, then merges your dictionary:

.. code-block:: python

   self.env_config = {**defaults, **env_config}

Every merged key also becomes an instance attribute, so an override such as
``env_config={'solver_backend': 'numba'}`` behaves the same as passing the
keyword argument directly. The result is available as ``env.env_config``.

``solver_backend`` values
-------------------------

The dispatch happens per step in ``flopyarcade/env_base.py``
(``_step_run_simulation``):

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Value
     - Behavior
   * - ``'mf2005'`` (default)
     - Runs MODFLOW-2005 and MODPATH 6 as external subprocesses every step
   * - ``'mf6_prt'``
     - Runs MODFLOW 6 GWF with PRT particle tracking as one coupled simulation (``flopyarcade/mf6_prt_runner.py``)
   * - ``'numba'``
     - In-process Numba JIT PCG solver (``flopyarcade/numba_solver.py``). Module docstring: valid for single-layer, uniform-K, CHD-boundary environments (``1s-d``, ``1s-c``, ``1r-d``, ``1r-c``)
   * - ``'direct'``
     - In-process SciPy sparse LU solve (``flopyarcade/direct_solver.py``). Same valid scope as ``numba``

Guidance: start with the default ``'mf2005'``. Use ``'numba'`` or ``'direct'``
only within the documented scope of the ``1*`` families to remove the
subprocess overhead; ``'mf6_prt'`` requires a MODFLOW 6 library
(``PATHMF6DLL`` or the fetched simulator artifact).

``surrogate='greens'``
-----------------------

``_init_surrogate`` in ``flopyarcade/env_base.py`` raises ``ImportError`` if
the ``flopyarcade[surrogates]`` extra is missing and ``FileNotFoundError`` if
no lookup table exists for the environment/grid combination. Build or fetch the
table first:

.. code-block:: bash

   # Option 1: download pre-built tables
   python -m flopyarcade.fetch --surrogates

   # Option 2: build a table for one environment
   python -m flopyarcade.surrogates.greens_build --envtype 6r-c --ngrid 50

Table discovery matches ``greens_<envtype>_<nrow>x<ncol>.npz`` first, then a
bare ``greens_<envtype>.npz`` fallback, inside the surrogate data directory
(``flopyarcade/surrogates/greens_lookup.py``).

File-layout effects
-------------------

- ``MODELNAME`` is truncated to 15 characters (``MODELNAME[:15]``) and names
  the per-run workspace directory ``flopyarcade/models/<MODELNAME>/``, which
  is created on initialization. Different ``MODELNAME`` values therefore keep
  MODFLOW/MODPATH input and output files apart.
- ``ANIMATIONFOLDER`` names the plot output directory
  ``flopyarcade/runs/<ANIMATIONFOLDER>/`` created when plots are saved.

``_seed`` and determinism
-------------------------

``_seed`` is stored and re-applied on ``reset(seed=None)``: the reset path
seeds ``numpy.random`` (``numpySeed``) and, via ``env.seed()``, also the
Python ``random`` module and TensorFlow when installed. For reproducible runs
pass an explicit ``_seed`` (for example ``_seed=42``) or seed every reset call
directly; the benchmark CLI defaults to ``--seed 42``. Seeding controls the
package's random number generators; identical scores across different solver
backends are not guaranteed.

See also
--------

- :doc:`/concepts` - environment types, spaces, solvers, surrogates
- :doc:`/cli` - command line tools
- :doc:`/troubleshooting` - common failure modes
