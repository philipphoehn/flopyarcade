Tutorial: Training with Ray RLlib
=================================

FloPyArcade ships two RLlib example scripts, ``flopyarcade/examples/
train_rllib_ppo.py`` and ``train_rllib_apexdqn.py``. This page documents the
flags they accept, what each one actually trains, where results are written and
how to evaluate a run with ``flopyarcade-benchmark``.

Both example scripts are legacy code and, with the current Ray release, neither
trains a FloPyArcade policy out of the box. The sections below state what is
documented from the source and what currently fails, so you know which parts you
can rely on.

Prerequisites
-------------

.. code-block:: bash

    pip install "flopyarcade[ray]"
    python -c "import ray; print(ray.__version__)"
    python -m flopyarcade.fetch --simulators

The ``ray`` extra installs ``ray[all]``, ``ray[tune]`` and ``ray[rllib]`` with a
minimum of ``2.43``. The behaviour described below was observed with Ray
``2.56.1`` on Python 3.13.

Command-line flags
------------------

Both scripts define the same argument parser, so their flags and defaults are
identical:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Flag
     - Default
     - Meaning
   * - ``--envtype``
     - ``1s-d``
     - FloPyArcade environment name passed to ``FloPyEnv``
   * - ``--suffix``
     - empty
     - String appended to the RLlib run name
   * - ``--cpus``
     - ``1``
     - Parsed by both scripts, but not used by their active configuration
   * - ``--gpus``
     - ``0``
     - Passed through to the config as ``num_gpus``
   * - ``--playbenchmark``
     - ``False``
     - Selects the restore-and-play branch instead of training
   * - ``--external``
     - ``True``
     - Helper switch; in the play benchmark branch it re-launches the other
       script as a subprocess

Verify the parser works with ``--help``:

.. code-block:: bash

    python -m flopyarcade.examples.train_rllib_ppo --help

``train_rllib_ppo.py`` runs; ``train_rllib_apexdqn.py`` does not even reach its
argument parser (see the status table below).

What each script does
---------------------

Both scripts build an environment factory from the parsed ``--envtype``:

.. code-block:: python

    def env_creator(env_config):
        env_config = {}
        env_config['ENVTYPE'] = ENVTYPE
        env = FloPyEnv(env_config=env_config, initWithSolution=False)  # ppo
        return env

Note that ``env_creator`` ignores the ``env_config`` argument it receives and
overwrites it, so RLlib cannot inject per-worker configuration into it. In
``train_rllib_apexdqn.py`` the same factory is created with
``initWithSolution=True``.

Current status of the two scripts
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Script
     - Behaviour with Ray ``2.56.1``
   * - ``train_rllib_ppo.py``
     - Fails with ``NameError: name 'abspath' is not defined`` at the first line
       of its ``__main__`` block. ``abspath`` is not imported, although
       ``from os.path import exists, join`` is. The module-level code up to that
       point (parser, ``config`` dict, factories) executes normally.
   * - ``train_rllib_apexdqn.py``
     - Fails at import time: ``from ray.rllib.algorithms.dqn import ApexTrainer``
       raises ``ImportError`` because APEX is no longer part of the installed
       RLlib. Nothing in the script runs.

Two further points matter if you fix the ``NameError`` locally:

- The active ``__main__`` branch of ``train_rllib_ppo.py`` registers the Gymnasium
  environment ``"MountainCarContinuous"`` and trains PPO on it, with
  ``local_dir="D:\\ray_results_temp"``. The FloPyArcade training calls are
  present in the file but commented out. It therefore does not train
  FloPyArcade as shipped, regardless of ``--envtype``.
- ``--cpus`` has no effect in either script. ``train_rllib_ppo.py`` computes a
  ``num_workers`` value in a module-level ``config`` dict that its ``__main__``
  block never uses (it builds a ``PPOConfig`` with
  ``config.num_rollout_workers = 15``); in ``train_rllib_apexdqn.py`` the
  ``num_workers`` line is commented out. ``--gpus`` is passed to the config dict
  as ``num_gpus`` in both files.

A minimal PPO run you can adapt
-------------------------------

Rather than editing the shipped scripts, create your own script that registers a
FloPyArcade environment and trains PPO. This is the shortest path that works with
a current Ray release:

.. code-block:: python

    import flopyarcade
    import ray
    from ray import air, train
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.tune.registry import register_env

    ENVTYPE = '1s-d'

    def env_creator(env_config):
        return flopyarcade.FloPyEnv(ENVTYPE=ENVTYPE, initWithSolution=False)

    register_env('flopyarcade_env', env_creator)

    config = PPOConfig()
    config.num_rollout_workers = 2
    config = config.environment(env='flopyarcade_env')

    ray.init(ignore_reinit_error=True)
    tune_result = ray.tune.Tuner(
        'PPO',
        run_config=air.RunConfig(
            stop={'episode_reward_mean': 990},
            local_dir='/tmp/flopyarcade_ray_results',
            checkpoint_config=train.CheckpointConfig(
                checkpoint_frequency=1, checkpoint_at_end=True),
        ),
        param_space=config.to_dict(),
    ).fit()

Checkpoint locations
--------------------

Where checkpoints land depends entirely on ``local_dir``:

- The shipped scripts intend ``join(wrkspc, 'temp', 'ray_results')`` where
  ``wrkspc`` is the directory of the script, i.e.
  ``flopyarcade/examples/temp/ray_results/``. That line is the one that raises
  ``NameError`` today, so the directories are not created by the shipped code.
- ``train_rllib_ppo.py`` hardcodes the Windows path ``D:\\ray_results_temp``
  in its active branch; on Linux this becomes a relative directory in the
  working directory.
- In the snippet above results are written under
  ``/tmp/flopyarcade_ray_results/<run>/checkpoint_<iter>/``.

Because the environment changes the process working directory to the package
directory (see :doc:`/tutorials/first_env`), prefer an absolute ``local_dir`` so
you always know where your runs are stored.

Evaluating a run
----------------

``flopyarcade-benchmark`` accepts either a Keras/HDF5/pickle model file or an
RLlib checkpoint directory:

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Flag
     - Default
     - Meaning
   * - ``--model``
     - required
     - ``.keras``/``.h5``/``.p`` file or RLlib checkpoint directory
   * - ``--envtype``
     - ``1s-d``
     - Environment used for the rollout
   * - ``--games``
     - ``1000``
     - Number of games
   * - ``--seed``
     - ``42``
     - Base random seed
   * - ``--steps``
     - ``200``
     - Maximum steps per game
   * - ``--output``
     - none
     - Path for the JSON results file
   * - ``--quiet``
     - off
     - Suppress progress output
   * - ``--solver-backend``
     - MODFLOW subprocess
     - ``numba`` (PCG) or ``direct`` (SuperLU)

.. code-block:: bash

    flopyarcade-benchmark \
        --model /tmp/flopyarcade_ray_results/<run>/checkpoint_000010 \
        --envtype 1s-d --games 100 --seed 42 --steps 200 \
        --output /tmp/flopyarcade_benchmark.json

Start with a small ``--games`` value to check that the checkpoint loads, then run
the full ``1000`` games when you want a number comparable to
``LEADERBOARD.md``. See :doc:`/tutorials/benchmark_model` for interpreting the
result file.

CPU and GPU
-----------

- ``--gpus`` is forwarded as ``num_gpus`` inside the config dicts of both
  scripts. ``0`` keeps everything on the CPU; Ray then needs no GPU and the
  TensorFlow framework falls back to CPU tensors.
- ``--cpus`` is accepted but unused in the active code paths, so controlling
  parallelism means setting ``num_rollout_workers`` (or
  ``config.num_rollout_workers``) yourself, as in the snippet above.
- Ray prints CUDA stub warnings when no GPU is present; they are informational
  and do not stop a CPU run.

See also
--------

- :doc:`/cli` - ``flopyarcade-benchmark`` and the other command-line tools
- :doc:`/tutorials/first_env` - building and running environments directly
- :doc:`/tutorials/surrogate_mode` - speeding up the inner solve during training
- :doc:`/concepts` - what the observation and action spaces mean
