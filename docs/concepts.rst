===============
Core concepts
===============

This page describes the environment naming convention, the environment
families, action and observation spaces, the transport objective, reward
types, solver backends and surrogate modes. Every statement was checked
against the source on branch ``main``.

ENVTYPE naming convention
-------------------------

Environment type strings follow the pattern ``<n><layout>-<actions>``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Segment
     - Meaning
   * - Leading digit ``n``
     - Number of pumping wells (``0``-``6``)
   * - ``s``
     - Fixed well layout
   * - ``r``
     - Random well layout
   * - ``-d``
     - Discrete action space
   * - ``-c``
     - Continuous action space

Example: ``3r-d`` means three pumping wells, random layout, discrete actions.
``flopyarcade/actions.py`` derives the action type from the suffix: ``-d``
yields ``Discrete`` action spaces, ``-c`` yields ``Box`` action spaces; an
``ENVTYPE`` containing neither suffix raises ``ValueError``.

Environment families
--------------------

``flopyarcade/env_config.py`` defines 26 keys in ``ENV_CONFIG``:

``0s-c``, ``1r-c``, ``1r-d``, ``1s-c``, ``1s-d``, ``2r-c``, ``2r-d``,
``2s-c``, ``2s-d``, ``3r-c``, ``3r-d``, ``3s-c``, ``3s-d``, ``4r-c``,
``4r-d``, ``4s-c``, ``4s-d``, ``5r-c``, ``5r-d``, ``5s-c``, ``5s-c-cost``,
``5s-d``, ``6r-c``, ``6r-d``, ``6s-c``, ``6s-d``

.. list-table::
   :header-rows: 1
   :widths: 8 26 66

   * - Family
     - Types
     - Control and reward
   * - ``0*``
     - ``0s-c``
     - Experimental: 0 pumping wells, continuous ``up``/``down`` actions; no surrogate table (see note below)
   * - ``1*``
     - ``1s-d``, ``1s-c``, ``1r-d``, ``1r-c``
     - One pumping well. ``-d``: ``['down', 'up', 'keep']``; ``-c``: ``['up', 'down']``. Reward ``trajectory``
   * - ``2*``
     - ``2s-d``, ``2s-c``, ``2r-d``, ``2r-c``
     - Two pumping wells; same action sets as the ``1*`` family. Reward ``trajectory``
   * - ``3*``
     - ``3s-d``, ``3s-c``, ``3r-d``, ``3r-c``
     - Three pumping wells. ``-d``: ``['right', 'up', 'keep', 'down', 'left']``; ``-c``: ``['up', 'down', 'left', 'right']``. Reward ``trajectory``
   * - ``4*``
     - ``4s-d``, ``4s-c``, ``4r-d``, ``4r-c``
     - Helper-well position control (``X``, ``Y``), ``action_range`` 2.5. Reward ``trajectory``
   * - ``5*``
     - ``5s-d``, ``5s-c``, ``5s-c-cost``, ``5r-d``, ``5r-c``
     - Helper-well discharge control (``Q``), ``action_range_q`` 100. Reward ``trajectory``; ``5s-c-cost`` uses reward ``operation_cost``
   * - ``6*``
     - ``6s-d``, ``6s-c``, ``6r-d``, ``6r-c``
     - Combined position and discharge control (``X``, ``Y``, ``Q``); the README describes these as multi-objective. ``-d`` variants: 8 discrete choices, ``action_range_q`` 100; ``-c`` variants: 6 continuous choices, ``action_range_q`` 50

.. note::

   ``0s-c`` is experimental and asymmetric with the other families: it has no
   pumping wells and a continuous ``up``/``down`` action space, and it is
   absent from ``ALL_ENVTYPES`` in ``flopyarcade/surrogates/greens_build.py``,
   so no Green's-function surrogate table ships for it.

Objective: particle transport
-----------------------------

Per the README, the objective in all transport environments: safely move a
virtual particle from the western to the eastern boundary following advection,
protect the wells from capture, and keep the particle out of the head-boundary
cells (north/south). A higher score means a shorter route or one closer to the
shortest.

Reward types
------------

``ENV_CONFIG`` assigns each environment a reward strategy, dispatched through
``REWARD_DISPATCH`` in ``flopyarcade/env_config.py``:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Reward
     - Method in ``flopyarcade/reward.py``
   * - ``trajectory`` (default for 25 of 26 environments)
     - ``calculateGameRewardTrajectory`` - scores the particle route
   * - ``operation_cost`` (``5s-c-cost`` only)
     - ``calculateGameRewardOperationCost`` - adds pumping-cost pressure

``flopyarcade/reward.py`` additionally provides
``calculateGameRewardHeadChange`` and ``get_reward_normalized``.

Action spaces
-------------

Discrete environments accept both integer indices and action-name strings in
``step()``. Observed spaces (runtime introspection on ``main``):

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ENVTYPE
     - ``action_space``
   * - ``1s-d``
     - ``Discrete(3)`` - ``['down', 'up', 'keep']``
   * - ``3s-d``
     - ``Discrete(5)`` - ``['right', 'up', 'keep', 'down', 'left']``
   * - ``4s-d``
     - ``Discrete(25)`` (observed at runtime)
   * - ``1s-c``
     - ``Box(0.0, 1.0, (2,), float32)``
   * - ``5s-c-cost``
     - ``Box(0.0, 1.0, (40,), float32)``

Observation spaces
------------------

Every environment exposes a ``gymnasium.spaces.Box`` with bounds ``-25.0`` to
``25.0`` and ``float64`` dtype; the vector length depends on the environment
family (verified: ``(1165,)`` for ``1s-d`` and ``3s-d``, ``(1241,)`` for
``4s-d`` and ``5s-c-cost``).

``flopyarcade/observations.py`` builds head observations based on the
``OBSPREP`` keyword argument:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - ``OBSPREP``
     - Head observations
   * - ``perceptron`` (default)
     - Family-specific head scalars (for example two North/South values for the ``1*`` family) concatenated with the flattened sampled head field
   * - ``convolution``
     - The full head field instead of the flattened vector

Solver backends
---------------

``FloPyEnv(solver_backend=...)`` selects how each step is simulated; the
dispatch lives in ``flopyarcade/env_base.py``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Backend
   * - ``mf2005`` (default)
     - MODFLOW-2005 plus MODPATH 6 as external subprocesses
   * - ``mf6_prt``
     - MODFLOW 6 GWF with PRT particle tracking in one coupled simulation
   * - ``numba``
     - In-process Numba JIT PCG solver; valid for single-layer, uniform-K, CHD-boundary environments (``1s-d``, ``1s-c``, ``1r-d``, ``1r-c``)
   * - ``direct``
     - In-process SciPy sparse LU solve; same valid scope as ``numba``

``flopyarcade-benchmark --solver-backend`` only accepts ``None``, ``numba``
or ``direct``.

Surrogate modes
---------------

``FloPyEnv(surrogate=...)`` switches the per-step simulation:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behavior
   * - ``none`` (default)
     - Real MODFLOW (and MODPATH) solve on every step
   * - ``greens``
     - Green's-function lookup table plus RK4 Darcy advection; requires the ``flopyarcade[surrogates]`` extra and a pre-built ``.npz`` table

Tables are auto-discovered per environment type and grid size; a missing table
raises ``FileNotFoundError`` with build instructions. See :doc:`/configuration`
and :doc:`/troubleshooting`.

See also
--------

- :doc:`/configuration` - every ``FloPyEnv`` keyword argument
- :doc:`/cli` - command line tools
- :doc:`/troubleshooting` - common failure modes
