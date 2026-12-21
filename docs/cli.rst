Command Line Interface
=======================

FloPyArcade exposes four working command line entry points plus one entry point
that is currently broken. Every flag on this page is read from the argument
parser of the corresponding module.

.. list-table:: Entry points
   :header-rows: 1
   :widths: 38 62

   * - Command
     - Implementation
   * - ``flopyarcade-benchmark``
     - console script ``flopyarcade.benchmark:_cli_main``
   * - ``python -m flopyarcade.fetch``
     - ``flopyarcade/fetch.py`` -> ``main()``
   * - ``python -m flopyarcade.play``
     - ``flopyarcade/play.py`` -> ``main()``
   * - ``python -m flopyarcade.surrogates.greens_build``
     - ``flopyarcade/surrogates/greens_build.py`` -> ``main()``
   * - ``flopyarcade-view3d``
     - console script ``flopyarcade.webgl_viewer:main`` - see Known issues below

flopyarcade-benchmark
---------------------

Runs a trained policy against a FloPyArcade environment and prints reward
statistics. Also runnable as ``python -m flopyarcade.benchmark``.

.. list-table:: Flags
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Purpose
   * - ``--model PATH``
     - *(required)*
     - Model file (``.keras``, ``.h5``, ``.model``, ``.p``, ``.pickle``) or an RLlib checkpoint directory
   * - ``--envtype NAME``
     - ``1s-d``
     - Environment type to benchmark against
   * - ``--games N``
     - ``1000``
     - Number of games to play
   * - ``--seed N``
     - ``42``
     - Base random seed; game ``i`` uses ``seed + i``
   * - ``--steps N``
     - ``200``
     - Maximum steps per game (maps to ``NAGENTSTEPS``)
   * - ``--output PATH``
     - ``None``
     - Write results to a JSON file; the file adds a ``per_game_rewards`` list that stdout does not contain
   * - ``--quiet``
     - off
     - Suppress progress output
   * - ``--solver-backend NAME``
     - ``None``
     - ``numba`` or ``direct`` instead of the MODFLOW subprocess default

Examples
~~~~~~~~

.. code-block:: bash

    # 1000 games on the fixed-layout single-well environment
    flopyarcade-benchmark --model flopyarcade/examples/policymodels/model_3s-d.p \
        --envtype 3s-d --games 1000 --seed 42 --steps 200

    # Short smoke run against a continuous-action environment, results to disk
    flopyarcade-benchmark --model ./checkpoint_dir --envtype 6r-c --games 100 \
        --steps 200 --output results.json --quiet

    # Fetch the pre-trained checkpoints first; they are not in the git tree
    python -m flopyarcade.fetch --policymodels

.. note::

   ``--model`` accepts a bare file name. ``_resolve_model_path`` falls back to
   ``flopyarcade/examples/policymodels/<basename>`` and then to a path relative
   to the package parent when the given path does not exist.

python -m flopyarcade.fetch
---------------------------

Downloads large binary artifacts from the GitHub releases of
``philipphoehn/FloPyArcade``. Each artifact is a release asset named
``<name>_<tag>.tar.gz`` that is extracted into a directory inside the installed
package.

.. list-table:: Flags
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Purpose
   * - ``--simulators``
     - off
     - Fetch MODFLOW standalone binaries (~130 MB)
   * - ``--surrogates``
     - off
     - Fetch Green's-function lookup tables (~275 MB)
   * - ``--policymodels``
     - off
     - Fetch pre-trained Ray policy checkpoints (~35 MB)
   * - ``--all``
     - off
     - Fetch all three artifacts
   * - ``--verify``
     - off
     - Only check presence, download nothing; exit status 1 if anything is missing
   * - ``--tag TAG``
     - ``latest``
     - Release tag to download from; ``latest`` is resolved through the GitHub API

.. list-table:: Artifacts
   :header-rows: 1
   :widths: 24 38 38

   * - Name
     - Contents
     - Install location
   * - ``simulators``
     - MODFLOW standalone binaries
     - ``flopyarcade/simulators``
   * - ``surrogates``
     - Green's-function lookup tables used by ``surrogate='greens'``
     - ``flopyarcade/surrogates/data``
   * - ``policymodels``
     - Pre-trained Ray policy checkpoints
     - ``flopyarcade/examples/policymodels``

.. code-block:: bash

    python -m flopyarcade.fetch --all
    python -m flopyarcade.fetch --verify --all
    # --tag defaults to latest, resolved through the GitHub API
    python -m flopyarcade.fetch --simulators --tag latest

Artifacts are skipped when the target directory already contains files, and the
tarball is rejected if any member path escapes the target directory.

python -m flopyarcade.play
--------------------------

Plays one or more games interactively or against a saved agent model.
Boolean flags accept ``true/false``, ``1/0``, ``yes/no``, ``t/f``, ``y/n``.

.. list-table:: Flags
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Purpose
   * - ``--envtype NAME``
     - ``3s-d``
     - Environment type
   * - ``--seedenv N``
     - ``1``
     - Environment seed for reproducibility
   * - ``--nlay N``
     - ``1``
     - Model layers
   * - ``--nrow N``
     - ``100``
     - Grid rows
   * - ``--ncol N``
     - ``100``
     - Grid columns
   * - ``--saveplot BOOL``
     - ``False``
     - Save the game animation
   * - ``--manualcontrol BOOL``
     - ``False``
     - Drive the environment from the keyboard instead of the agent
   * - ``--render BOOL``
     - ``True``
     - Display runs
   * - ``--blit BOOL``
     - ``True``
     - Matplotlib blitting for higher frame rates
   * - ``--smooth-frames N``
     - ``4``
     - Sub-frames for smooth particle transition; ``1`` disables
   * - ``--smooth-subdiv N``
     - ``10``
     - PCHIP subdivision factor for trajectory smoothing
   * - ``--split-screen BOOL``
     - ``False``
     - Two-player split-screen mode (left: WASD, right: arrows)
   * - ``--action-bar BOOL``
     - ``True``
     - Show the action bar and reward indicator overlay
   * - ``--modelnameload NAME``
     - ``None``
     - Name of a saved agent model to load and play
   * - ``--modelname NAME``
     - ``FloPyArcade``
     - Model basename used for saved output
   * - ``--pathmf2005 PATH``
     - ``None``
     - Local MODFLOW-2005 executable
   * - ``--pathmp6 PATH``
     - ``None``
     - Local MODPATH 6 executable
   * - ``--surrogatesimulator NAME``
     - ``None``
     - Surrogate backend name; ``none`` and ``greens`` are wired, ``mlp`` and ``rom`` are listed as future
   * - ``--ngames N``
     - ``100``
     - Number of games played in a row
   * - ``--nagentsteps N``
     - ``200``
     - Steps taken per game

Examples
~~~~~~~~

.. code-block:: bash

    # Headless batch play against a saved model
    python -m flopyarcade.play --envtype 3s-d --modelnameload model_3s-d.p \
        --ngames 10 --render False

    # Manual keyboard control with plots written to disk
    python -m flopyarcade.play --envtype 1s-d --manualcontrol True --saveplot True

    # Surrogate-accelerated simulation
    python -m flopyarcade.play --envtype 4s-c --surrogatesimulator greens

``--split-screen`` dispatches to ``flopyarcade.play_split.SplitScreenGame`` and
ignores the agent/model flags, because both seats are human controlled.

python -m flopyarcade.surrogates.greens_build
----------------------------------------------

Builds the Green's-function lookup tables used by ``surrogate='greens'``. Each
table is produced by running MODFLOW for every well position on a grid, which
is why the number of solves scales with ``--ngrid`` squared.

.. list-table:: Flags
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Purpose
   * - ``--envtype NAME``
     - ``None``
     - Build a single environment type
   * - ``--envtypes NAME [NAME ...]``
     - ``None``
     - Build a specific list, e.g. ``4s-c 6r-c``
   * - ``--all``
     - off
     - Build every environment type in the script's ``ALL_ENVTYPES`` list
   * - ``--nrow N``
     - ``100``
     - Grid rows
   * - ``--ncol N``
     - ``100``
     - Grid columns
   * - ``--ngrid N``
     - ``50``
     - Well-position grid points per axis (``ngrid x ngrid`` solves)
   * - ``--output DIR``
     - package ``data/``
     - Output directory for the ``.npz`` tables
   * - ``--seed N``
     - ``42``
     - Random seed

Output files are named ``greens_<envtype>_<nrow>x<ncol>.npz`` with hyphens in
the environment type replaced by underscores, for example
``flopyarcade/surrogates/data/greens_4s_c_100x100.npz``.

``ALL_ENVTYPES`` contains 20 of the 26 environment types in
``flopyarcade/env_config.py``. Missing from it: ``0s-c``, ``5s-d``, ``5r-d``,
``5s-c-cost``, ``6s-d`` and ``6r-d``. Pass those through ``--envtype`` if you
need a table for them.

.. code-block:: bash

    python -m flopyarcade.surrogates.greens_build --envtype 4s-c --ngrid 50
    python -m flopyarcade.surrogates.greens_build --envtypes 4s-c 6r-c
    python -m flopyarcade.surrogates.greens_build --all --nrow 100 --ncol 100

Known issues
------------

``flopyarcade-view3d`` is broken on ``main``. The console script declared in
``pyproject.toml`` points at ``flopyarcade.webgl_viewer:main``, and the module
``flopyarcade/webgl_viewer.py`` does not exist in the package, so the entry point
cannot be resolved. This is tracked as a known issue and is not fixed in the
documentation.

``flopyarcade-benchmark`` currently raises on startup at every invocation on
``main`` (commit ``ab3eabf``):

.. code-block:: text

    TypeError: FloPyArcade.__init__() got an unexpected keyword argument 'solverBackend'

``flopyarcade/benchmark.py`` forwards ``solverBackend=`` to ``FloPyArcade``,
whose constructor has no such parameter and no ``**kwargs``. This affects all
flags, including runs that omit ``--solver-backend``. Tracked as a known issue.

See also
--------

* :doc:`development` for the test and lint setup behind these tools
* :doc:`tutorials/benchmark_model` for a benchmark walkthrough
* ``LEADERBOARD.md`` in the repository root for reported benchmark numbers
