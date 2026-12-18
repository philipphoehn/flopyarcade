Tutorial: Surrogate Green's-Function Mode
=========================================

Surrogate mode replaces the inner MODFLOW solve with a precomputed
Green's-function lookup, giving **10-100x speedup** per step.

Prerequisites
-------------

.. code-block:: bash

    pip install flopyarcade[surrogates]
    python -m flopyarcade.fetch --surrogates

Using surrogate mode
--------------------

.. code-block:: python

    import flopyarcade

    env = flopyarcade.FloPyEnv(
        envType='6s-d',
        surrogateMode=True,       # enable Green's-function lookup
        verbose=0,
    )
    obs, _ = env.reset()
    obs, reward, done, trunc, info = env.step(env.action_space.sample())
    print(f"Reward: {reward:.4f}  (surrogate: {info.get('surrogate', False)})")

Building your own tables
------------------------

For custom grids or boundary conditions, rebuild the lookup tables:

.. code-block:: bash

    python -m flopyarcade.surrogates.greens_build --envtype 6s-d --size 100

The resulting ``.npz`` files are stored under ``flopyarcade/surrogates/data/``.

When to use surrogate mode
--------------------------

* Benchmarking / leaderboard runs (speed matters more than exact hydraulics)
* Rapid hyperparameter sweeps
* RL training loops where the policy changes faster than the hydrogeology

When NOT to use it
------------------

* Validation against analytical solutions
* Publishing quantitative results (use full MODFLOW)
* Non-standard boundary conditions not covered by the precomputed tables
