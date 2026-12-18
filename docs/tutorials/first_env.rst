Tutorial: Your First Environment
================================

In this tutorial you will create a FloPyArcade environment, explore its
observation/action spaces, run a short episode, and visualise the result.

Step 1: Install and verify
--------------------------

.. code-block:: bash

    pip install flopyarcade[solvers]
    python -m flopyarcade.fetch --simulators

Step 2: Create the environment
------------------------------

.. code-block:: python

    import flopyarcade

    # '1s-d' = 1 well, steady-state, drawdown objective
    env = flopyarcade.FloPyEnv(
        envType='1s-d',
        verbose=0,
        flagSavePlot=False,
    )
    print(env.envSettings['NROWS'], env.envSettings['NCOLS'])  # grid size

Step 3: Run an episode
----------------------

.. code-block:: python

    import numpy as np

    obs, info = env.reset()
    for t in range(env.envSettings['NAGENTSTEPS']):
        # Simple heuristic: always pump at medium rate
        action = np.array([0.5])
        obs, reward, done, trunc, info = env.step(action)

    print(f"Episode reward: {info.get('total_reward', 'N/A')}")

Step 4: Visualise
-----------------

.. code-block:: python

    fig = env.render()
    fig.savefig('my_first_env.png', dpi=150)
    print('Saved my_first_env.png')

Step 5: Try a different environment
-----------------------------------

.. code-block:: python

    # 3 wells, steady-state, cost objective
    env3 = flopyarcade.FloPyEnv(envType='3s-d-cost')
    obs, _ = env3.reset()
    print(f"3s-d-cost observation shape: {obs.shape}")

Congratulations! You have run your first groundwater RL environment.
