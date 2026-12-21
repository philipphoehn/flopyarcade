Tutorial: Your First Environment
================================

This tutorial takes five steps: install the package, create a ``FloPyEnv``,
run a short episode, produce a picture of the simulation state, and repeat the
loop on a different environment type.

Every keyword name, default and printed shape below was checked against the
source on ``main``. The first parameter of ``FloPyEnv`` is ``ENVTYPE`` (upper
case) - there is no ``envType``, ``verbose`` or ``surrogateMode`` parameter.

Step 1: Install and verify
--------------------------

.. code-block:: bash

    pip install flopyarcade

Optional extras declared in ``pyproject.toml``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Extra
     - What it adds
   * - ``solvers``
     - ``tensorflow``, ``ipython``
   * - ``surrogates``
     - ``scipy`` (needed for Green's-function interpolation)
   * - ``ray``
     - ``ray[all]``, ``ray[tune]``, ``ray[rllib]``, ``dm-tree``
   * - ``all``
     - ``solvers`` plus ``ray``

Verify the import before going further:

.. code-block:: bash

    python -c "import flopyarcade; print(flopyarcade.FloPyEnv)"
    python -m flopyarcade.fetch --verify --simulators

``flopyarcade/__init__.py`` imports ``FloPyEnv`` inside a ``try`` block and
sets ``FloPyEnv = None`` when the import fails, printing
``flopyarcade WARNING: FloPyEnv unavailable: <reason>``. If you see that line,
read the reason before debugging your own code - the usual cause is a dependency
version mismatch rather than a broken install.

``python -m flopyarcade.fetch --verify --simulators`` reports ``OK`` or
``MISSING`` for the MODFLOW executables used by the default
``solver_backend='mf2005'``. Fetch them with
``python -m flopyarcade.fetch --simulators`` if they are missing.

Step 2: Create the environment
------------------------------

.. code-block:: python

    import flopyarcade

    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d', _seed=42)
    print(env.observation_space)
    print(env.action_space)

With the default grid (``nLay=1``, ``nRow=100``, ``nCol=100``) this prints:

.. code-block:: text

    Box(-25.0, 25.0, (1165,), float64)
    Discrete(3)

The keyword arguments you are most likely to change:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Keyword
     - Effect
   * - ``ENVTYPE``
     - Environment name; see :doc:`/configuration` for the full list
   * - ``_seed``
     - Random seed for the environment (note the leading underscore)
   * - ``NAGENTSTEPS``
     - Steps per episode (default ``200``)
   * - ``nLay`` / ``nRow`` / ``nCol``
     - Grid dimensions (default ``1`` / ``100`` / ``100``)
   * - ``solver_backend``
     - ``'mf2005'`` (default), ``'mf6_prt'``, ``'numba'`` or ``'direct'``
   * - ``OBSPREP``
     - ``'perceptron'`` or ``'convolution'``
   * - ``initWithSolution``
     - Solve the model on reset (default ``True``)
   * - ``surrogate``
     - ``'none'`` (default) or ``'greens'``; see :doc:`/tutorials/surrogate_mode`
   * - ``flagRender`` / ``flagSavePlot`` / ``flagManualControl``
     - Drawing switches; see Step 4

Anything you pass in ``env_config`` is merged over these defaults in
``env_base.py`` (``self.env_config = {**defaults, **env_config}``), so the
flat keyword form and ``env_config={'ENVTYPE': '1s-d'}`` are equivalent.

Step 3: Run an episode
----------------------

``reset()`` returns the Gymnasium two-tuple ``(observation, info)`` and
``step()`` returns the five-tuple ``(observation, reward, done, truncated,
info)``.

.. code-block:: python

    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d', _seed=42)

    obs, info = env.reset(seed=42)
    print('observation shape:', obs.shape)      # (1165,)
    print('info:', info)                        # {}

    total_reward = 0.0
    for step in range(env.env_config['NAGENTSTEPS']):
        action = int(env.action_space.sample())   # 0, 1 or 2 for 1s-d
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        if done or truncated:
            break

    print('steps taken:', step + 1)
    print('episode reward:', total_reward)

The reward value depends on the environment objective and on the sequence of
actions, so only the shapes above are stable; the printed reward is not a
golden value to compare against.

Discrete actions are indices into a named action list. For ``1s-d`` the names
are ``['down', 'up', 'keep']`` (0, 1, 2), so ``0`` moves the head boundary and
``2`` leaves it unchanged.

.. note::

   Pass discrete actions as a Python ``int``. ``env_base.step()`` converts an
   ``int`` into the matching name via ``self.actionSpace[action]``. Gymnasium's
   ``action_space.sample()`` can return a ``numpy.int64``, which is not a Python
   ``int``; with gymnasium 1.2.2 this raises
   ``AttributeError: 'numpy.int64' object has no attribute 'startswith'`` for the
   helper-well environments (``4*``/``5*``). Wrapping the sample in ``int()``
   avoids it everywhere.

Step 4: Visualise
------------------

``render()`` has the signature ``render(mode='human', dpi=120)``. It returns an
RGB array only when ``mode='rgb_array'`` or when ``flagSavePlot=True``; with the
defaults it returns ``None`` and draws instead.

.. code-block:: python

    import numpy as np

    env = flopyarcade.FloPyEnv(ENVTYPE='1s-d', _seed=42, flagSavePlot=True)
    frame = env.render(mode='rgb_array')   # (H, W, 3) uint8 array
    print(None if frame is None else frame.shape)

Two drawing paths are available:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - What happens
   * - ``flagSavePlot=True``
     - Every step is written as a PNG under ``runs/<ANIMATIONFOLDER>/`` and a GIF is assembled for the episode
   * - ``flagRender=True``
     - ``step()`` calls ``render()`` itself once per step
   * - ``flagManualControl=True``
     - The drawing waits for keyboard input between steps

``flopyarcade/_core.py`` and ``render.py`` force the Matplotlib ``Agg``
backend, so no interactive window appears in a headless container; use
``flagSavePlot`` or ``mode='rgb_array'`` to get pixels out.

.. note::

   The environment changes the working directory to its own package directory
   (``env_base.py``: ``self.wrkspc = dirname(abspath(__file__))`` followed by
   ``chdir(self.wrkspc)``). Relative output paths such as ``runs/`` therefore
   land inside the installed package, not in your current directory. Pass
   ``MODELNAME`` / ``ANIMATIONFOLDER`` or an absolute ``--output`` path when you
   need the files somewhere specific.

Step 5: Try another environment type
------------------------------------

Environment names encode their structure: the leading digit is the number of
pumping wells, ``s`` means a fixed well layout, ``r`` a random layout, and the
suffix ``-d``/``-c`` selects discrete or continuous actions. ``flopyarcade/env_config.py``
holds the authoritative table (26 entries); ``3s-d-cost`` does not exist.

Values below were measured in this container with the default 100x100 grid:

.. list-table::
   :header-rows: 1
   :widths: 16 22 40 22

   * - ENVTYPE
     - action_space
     - First action names
     - observation shape
   * - ``1s-d``
     - ``Discrete(3)``
     - ``down, up, keep``
     - ``(1165,)``
   * - ``3s-d``
     - ``Discrete(5)``
     - ``right, up, keep, down, left``
     - ``(1165,)``
   * - ``4s-d``
     - ``Discrete(25)``
     - ``upup, upkeep, updown, upleft, upright, ...``
     - ``(1241,)``
   * - ``5s-d``
     - ``Discrete(9)``
     - ``moreQmoreQ, moreQkeepQ, moreQlessQ, ...``
     - ``(1241,)``
   * - ``6s-d``
     - ``Discrete(64)``
     - ``upup, upkeep, updown, upleft, upright, ...``
     - ``(1241,)``

Moving from ``1s-d`` to ``3s-d`` changes the action space and nothing else in
your loop: the same ``reset()`` / ``step()`` code works, and the observation
vector keeps its 1165 entries at the default grid size.

.. code-block:: python

    env3 = flopyarcade.FloPyEnv(ENVTYPE='3s-d', _seed=42)
    print(env3.action_space)          # Discrete(5)
    print(env3.env_config['action_discrete'])
    obs, info = env3.reset(seed=42)
    print(obs.shape)                  # (1165,)

The ``4*``/``5*``/``6*`` families add helper wells (``nHelperWells=20`` at the
default grid) and therefore larger action spaces, because one discrete action
encodes the moves of several wells at once.

See also
--------

- :doc:`/concepts` - environments, actions, observations and rewards
- :doc:`/configuration` - all ``ENVTYPE`` entries and their settings
- :doc:`/tutorials/surrogate_mode` - trading MODFLOW solves for lookup tables
- :doc:`/tutorials/training_ray` - training an agent on these environments
