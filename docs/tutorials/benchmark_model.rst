Tutorial: Benchmark a Trained Model
===================================

This tutorial evaluates a trained FloPyArcade policy with
``flopyarcade-benchmark``: what the tool runs, which model formats it loads,
what the JSON result contains, and how the numbers relate to the project
leaderboard.

Step 1: Get a model
-------------------

``flopyarcade-benchmark`` loads one of these shapes:

.. list-table:: Accepted model paths for --model
   :header-rows: 1
   :widths: 34 66

   * - Format
     - Loader
   * - ``.keras`` / ``.h5`` / ``.model``
     - Keras native ``load_model(..., compile=False)``
   * - ``.p`` / ``.pickle``
     - RLlib policy weight dict unpickled and rebuilt as a ``Sequential`` model
   * - Directory containing ``.tune_metadata``
     - Scanned for a ``.p``/``.pickle``/``.npz`` weight file inside

If the path does not exist, the loader falls back to
``flopyarcade/examples/policymodels/<basename>`` and then to a path relative to
the package parent, so a bare file name works when the artifact is installed.

The pre-trained checkpoints are release artifacts, not part of the git tree:

.. code-block:: bash

    python -m flopyarcade.fetch --policymodels

Step 2: Run the benchmark
-------------------------

Reproduce the leaderboard measurement (1000 games, base seed 42, 200 steps per
game):

.. code-block:: bash

    flopyarcade-benchmark \
        --model flopyarcade/examples/policymodels/model_3s-d.p \
        --envtype 3s-d \
        --games 1000 \
        --seed 42 \
        --steps 200 \
        --output results.json

Flags used above and their defaults:

.. list-table:: Flags
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Purpose
   * - ``--model``
     - *(required)*
     - Model file or RLlib checkpoint directory
   * - ``--envtype``
     - ``1s-d``
     - Environment type to benchmark
   * - ``--games``
     - ``1000``
     - Number of games
   * - ``--seed``
     - ``42``
     - Base seed; game ``i`` runs with ``seed + i``
   * - ``--steps``
     - ``200``
     - Maximum steps per game (``NAGENTSTEPS``)
   * - ``--output``
     - ``None``
     - Path for the JSON result file
   * - ``--quiet``
     - off
     - Suppress progress output
   * - ``--solver-backend``
     - ``None``
     - ``numba`` or ``direct`` instead of the MODFLOW subprocess

Step 3: What runs
-----------------

``run_benchmark`` loads the model once, builds a single ``FloPyArcade`` game with
``flagRender=False`` and ``NAGENTSTEPS=<--steps>``, then plays ``--games`` games
in a loop. Each game is a separate call:

.. code-block:: python

    arcade.play(ENVTYPE=envtype, seed=seed + i, returnReward=True, verbose=False)

Two behaviours matter when reading results:

* Every game gets a distinct seed (``--seed + i``), so ``--games 1000
  --seed 42`` covers seeds 42-1041.
* If a game raises, the failure is recorded as reward ``0.0`` and the loop
  continues. With progress output enabled, the first five failures are printed as
  ``[WARN] Game N failed: ...``.

Progress output prints a line every 5% of the games (``n_games // 20``) with the
running mean, elapsed time and ETA.

Step 4: Read the result
-----------------------

The final summary is printed to stdout after a ``=== RESULTS JSON ===`` marker
and, when ``--output`` is given, written to the JSON file. The file contains the
same keys plus one extra list.

.. list-table:: Result keys
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Meaning
   * - ``envtype``
     - Environment type used
   * - ``model``
     - Base name of the model file, or the directory path
   * - ``n_games``
     - Games played
   * - ``seed_base``
     - Base seed
   * - ``n_steps``
     - Maximum steps per game
   * - ``mean_reward``
     - Mean reward over all games, rounded to 2 decimals
   * - ``std_reward``
     - Standard deviation, rounded to 2 decimals
   * - ``min_reward`` / ``max_reward``
     - Extremes over all games
   * - ``median_reward``
     - Median reward
   * - ``pct_nonzero``
     - Percentage of games with a non-zero reward
   * - ``avg_runtime_s``
     - Mean wall-clock seconds per game
   * - ``total_runtime_s``
     - Total wall-clock seconds
   * - ``per_game_rewards``
     - **Only in the ``--output`` file**: raw reward per game, in play order

Reward statistics are computed with ``numpy`` over the collected reward list, and
rewards that come back as ``None`` are counted as ``0.0``.

Step 5: Compare against the leaderboard
---------------------------------------

``LEADERBOARD.md`` states its metric as mean cumulative reward over 1000 games
(seeds 42-1041) with a maximum of 200 steps per game, on a 2 vCPU / 7 GB runner.
The matching local command is therefore ``--games 1000 --seed 42 --steps 200``;
comparing numbers across different game counts, step limits or hardware is not an
apples-to-apples comparison.

The leaderboard also documents the submission path: train a model, save it as
``.keras``, ``.h5`` or an RLlib ``.p`` pickle, then open a GitHub issue with the
model attached (10 MB or smaller) or provide a Hugging Face / Kaggle link. The CI
benchmark workflow uploads the JSON result as an artifact and appends a row to
``LEADERBOARD.md`` when it is dispatched manually.

Useful variations
-----------------

.. code-block:: bash

    # Continuous-action environment, fewer games, no progress noise
    flopyarcade-benchmark --model my_model.keras --envtype 6r-c \
        --games 100 --seed 7 --quiet --output results.json

    # RLlib checkpoint directory
    flopyarcade-benchmark --model ./dqn_checkpoint --envtype 3s-d --games 100

    # Compare solver backends (see Known issue below)
    flopyarcade-benchmark --model my_model.keras --envtype 1s-d \
        --games 100 --solver-backend numba

Known issue
-----------

On ``main`` (commit ``ab3eabf``) ``flopyarcade-benchmark`` fails before the first
game with

.. code-block:: text

    TypeError: FloPyArcade.__init__() got an unexpected keyword argument 'solverBackend'

``flopyarcade/benchmark.py`` forwards ``solverBackend=`` to ``FloPyArcade``,
which does not accept that keyword. The failure is independent of ``--model`` and
occurs for every invocation, so the commands on this page describe the intended
interface and documented flags rather than a run that currently completes. Track
the issue before relying on numbers from this tool.

See also
--------

* :doc:`/cli` for the full flag reference of every entry point
* :doc:`/tutorials/training_ray` for training a policy to benchmark
* ``LEADERBOARD.md`` in the repository root for published results
