Quickstart
==========

This guide takes you from zero to your first trained agent in under 5 minutes.

Prerequisites
-------------

The default ``solver_backend='mf2005'`` runs MODFLOW-2005 as a subprocess, so
fetch the simulator binaries once:

.. code-block:: bash

    python -m flopyarcade.fetch --simulators

To avoid the subprocess entirely, pass ``solver_backend='numba'`` or
``solver_backend='direct'``. See :doc:`/install` for all options.

Create an environment
---------------------

.. code-block:: python

    import flopyarcade

    # Create a 1-layer steady-state drawdown environment
    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d')

    # Reset and inspect the observation space
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")   # (1165,)
    print(f"Action space:      {env.action_space}")
    print(f"Info keys:         {list(info.keys())}")

Take a step
-----------

.. code-block:: python

    import numpy as np

    # Choose a random action (pumping rate for the well)
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, info = env.step(action)
    print(f"Reward: {reward:.4f}")

Render
------

.. code-block:: python

    # Interactive window (default mode='human')
    env.render()

    # Or capture frames as an RGB array for GIF/MP4 export
    frame = env.render(mode='rgb_array')  # numpy array, shape (H, W, 3)

Train with a simple RL loop
---------------------------

.. code-block:: python

    import flopyarcade
    import numpy as np

    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d')
    obs, _ = env.reset()

    total_reward = 0.0
    for step in range(100):
        action = env.action_space.sample()  # replace with your policy
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            obs, _ = env.reset()

    print(f"Total reward over 100 steps: {total_reward:.4f}")

Train with Ray / RLlib
----------------------

See :doc:`tutorials/training_ray` for a full RLlib PPO training example.

Next steps
----------

* Explore different environment types: ``'1s-d'``, ``'2s-d'``, ``'3s-d'``, ``'4s-d'``, ``'5s-d'``, ``'6s-d'``, ``'6r-c'``, etc.
* Try the cost-penalised variant: ``'5s-c-cost'`` (the only cost environment that ships)
* Use surrogate mode for 10-100x faster steps: see :doc:`tutorials/surrogate_mode`
* Inspect the full API reference: :doc:`api`
