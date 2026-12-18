Tutorial: Training with Ray / RLlib
==================================

This tutorial trains a PPO agent on the ``1s-d`` environment using
Ray RLlib.

Prerequisites
-------------

.. code-block:: bash

    pip install flopyarcade[ray]
    python -m flopyarcade.fetch --simulators

Training script
---------------

.. code-block:: python

    import ray
    from ray import tune
    from ray.tune.registry import register_env
    import flopyarcade

    def make_env(config):
        return flopyarcade.FloPyEnv(envType='1s-d', verbose=0)

    register_env('flopyarcade_1s_d', make_env)

    ray.init(num_cpus=2)

    results = tune.run(
        'PPO',
        env='flopyarcade_1s_d',
        config={
            'rollout_fragment_length': 'auto',
            'train_batch_size': 2048,
            'framework': 'tf',
        },
        stop={'training_iteration': 10},
        verbose=2,
    )

    print(results.best_config)

Checkpoints
-----------

RLlib saves checkpoints under ``~/ray_results/flopyarcade_1s_d/``.
Load one for inference:

.. code-block:: python

    import ray
    from ray.rllib.agents.ppo import PPOAgent

    ray.init()
    agent = PPOAgent(env='flopyarcade_1s_d')
    agent.restore('~/ray_results/flopyarcade_1s_d/PPO_flopyarcade_1s_d_0_0_000010_0/checkpoint-000010')
    obs, _ = env.reset()
    action = agent.compute_single_action(obs)

