================================
FloPyArcade Documentation
================================

FloPyArcade provides simulated groundwater-flow environments for reinforcement
learning: every environment wraps a MODFLOW model of a pumping well and exposes
it through the Gymnasium API, so standard RL agents learn against physically
computed heads instead of a hand-written toy dynamics model. 26 environment
types are named by the number of pumping wells (0-6), the well layout (fixed or
random), the action space (discrete or continuous) and optional helper-well control.

.. image:: ../flopyarcade/examples/environments/1s-d.gif
   :alt: FloPyArcade 1s-d environment showing the agent's pumping actions and the computed head field

Features
--------

* **26 environment types.** The leading digit is the number of pumping wells,
  ``s`` is a fixed well layout and ``r`` a random one, ``-d`` is a discrete and
  ``-c`` a continuous action space. See :doc:`/concepts`.
* **Gymnasium API.** Environments implement ``reset()`` and ``step()``;
  ``1s-d`` returns ``Discrete(3)`` actions and observations of shape
  ``(1165,)``.
* **Selectable flow solver.** ``solver_backend='mf2005'`` runs MODFLOW as a
  subprocess by default, with ``numba`` and ``direct`` alternatives and an
  optional Green's-function surrogate.
* **Training examples.** RLlib (PPO, APPO, IMPALA, Ape-X DQN, ES) and
  neuroevolution trainers ship with the package; see
  :doc:`/tutorials/training_ray` and :doc:`/tutorials/surrogate_mode`.
* **Benchmarking.** The ``flopyarcade-benchmark`` command scores a trained
  model over a configurable number of games.

Quickstart
----------

.. code-block:: bash

    pip install flopyarcade
    python -m flopyarcade.fetch --simulators

.. code-block:: python

    import flopyarcade

    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d', solver_backend='mf2005')

    obs, info = env.reset()          # obs: ndarray, shape (1165,), float64
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    print(env.action_space)           # Discrete(3)

``FloPyEnv`` takes the environment name as ``ENVTYPE`` (not ``envType``) and
follows the standard Gymnasium reset/step contract; see :doc:`/quickstart` for
the full parameter list and :doc:`/tutorials/first_env` for a guided walkthrough.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :hidden:

   install
   quickstart
   tutorials/first_env
   tutorials/training_ray
   tutorials/surrogate_mode
   tutorials/benchmark_model

.. toctree::
   :maxdepth: 2
   :caption: User Guide
   :hidden:

   concepts
   configuration
   cli
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   api
   development
   ../CHANGELOG
   ../ROADMAP
   ../LEADERBOARD
   ../CONTRIBUTING

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

See also
--------

* :doc:`/install` - supported Python, extras and artifact fetching
* :doc:`/quickstart` - first environment and first training run
* :doc:`/concepts` - environment naming, actions, observations and rewards
