Installation
============

FloPyArcade is published on PyPI as ``flopyarcade`` and requires Python 3.10 or
newer (``requires-python = ">=3.10"`` in ``pyproject.toml``, confirmed in the
metadata of the published wheel). The core dependency set pulls in ``flopy``,
``gymnasium``, ``numpy``, ``pandas``, ``xmipy``, ``numba``, ``matplotlib``,
``pygame`` and ``scikit-image``; no GPU is required.

Install from PyPI
-----------------

.. code-block:: bash

    python -m pip install flopyarcade

Optional extras
---------------

.. list-table::
   :header-rows: 1

   * - Extra
     - Pulls in
     - Enables
   * - ``solvers``
     - ``tensorflow>=2.16``, ``ipython>=7.34``
     - TensorFlow/Keras agents, e.g. ``examples/train_dqn.py`` and the
       neuroevolution trainers
   * - ``surrogates``
     - ``scipy>=1.11``
     - Green's-function surrogate prediction (``scipy.interpolate`` in
       ``flopyarcade/surrogates/greens_predict.py``)
   * - ``ray``
     - ``ray[all]``, ``ray[tune]``, ``ray[rllib]>=2.43``, ``dm-tree>=0.1.8``
     - RLlib trainers: PPO, APPO, IMPALA, Ape-X DQN and ES
   * - ``all``
     - ``solvers`` and ``ray``
     - Everything above except the ``surrogates`` extra; install that one
       separately if you need surrogate lookup tables
   * - ``dev``
     - ``pytest``, ``pytest-cov``, ``coverage``
     - Running the test suite in ``flopyarcade/tests``

.. code-block:: bash

    # environments plus TensorFlow solvers and Ray/RLlib
    python -m pip install "flopyarcade[all]"

    # add surrogate support (not included in [all])
    python -m pip install "flopyarcade[surrogates]"

Install from source
-------------------

.. code-block:: bash

    git clone https://github.com/philipphoehn/FloPyArcade.git
    cd FloPyArcade
    python -m pip install -e ".[all]"

The package is pure Python (``py3-none-any`` wheel), so the editable install is
the usual way to run from a checkout.

Fetching large artifacts
------------------------

MODFLOW standalone binaries, Green's-function lookup tables and pre-trained Ray
policy checkpoints are distributed as GitHub Release assets, not in the
installation. The published wheel ships no binaries, tables or checkpoints, so
fetch what you need before running an environment:

.. code-block:: bash

    python -m flopyarcade.fetch --simulators    # MODFLOW standalone binaries (~130 MB)
    python -m flopyarcade.fetch --surrogates    # Green's-function tables (~275 MB)
    python -m flopyarcade.fetch --policymodels  # pre-trained Ray checkpoints (~35 MB)
    python -m flopyarcade.fetch --all           # all three

Files are written into subfolders of the installed package directory
(``flopyarcade/simulators``, ``flopyarcade/surrogates/data`` and
``flopyarcade/examples/policymodels``). Use ``--tag <tag>`` to download a
specific release instead of ``latest``.

Check presence without downloading - ``--verify`` still needs a category flag or
``--all``:

.. code-block:: bash

    python -m flopyarcade.fetch --verify --all
    python -m flopyarcade.fetch --verify --simulators

Verify the installation
-----------------------

.. code-block:: python

    from flopyarcade import FloPyEnv

    env = FloPyEnv(ENVTYPE='1s-d')            # keyword is ENVTYPE, not envType
    obs, info = env.reset()                    # obs: ndarray, shape (1165,)
    print(env.action_space)                     # Discrete(3)

    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    env.close()

The default ``solver_backend='mf2005'`` runs MODFLOW-2005 as a subprocess and
takes the executable from the package's ``simulators`` subfolder; point
``PATHMF2005=``/``PATHMP6=`` at your own executables if you do not want the
downloaded ones. ``solver_backend='numba'`` or ``'direct'`` avoid the subprocess
altogether.

Common install problems
-----------------------

- **``TypeError: __init__() got an unexpected keyword argument 'envType'``.**
  The environment name is passed as ``ENVTYPE`` (uppercase); ``envType`` is not a
  parameter of ``FloPyEnv``.
- **NumPy resolution conflicts.** The package pins ``numpy>=2.1.3,<2.2``. The
  repository documents no reason for the upper bound - the installed ``numba``
  (``numpy<2.6``) and ``flopy`` (``numpy<3``) both accept NumPy 2.2 and later -
  so treat the cap as a project constraint and check ``pip show numpy`` when a
  resolver error appears.
- **TensorFlow/CUDA log lines on import.** FloPyArcade sets
  ``TF_CPP_MIN_LOG_LEVEL=3`` internally when importing TensorFlow. In a CPU
  container this still leaves the TensorFlow C++ ``absl::InitializeLog`` and
  ``cudart_stub`` messages, which are emitted before that setting takes effect;
  they are informational, not errors. Exporting ``TF_CPP_MIN_LOG_LEVEL=3``
  yourself does not remove them either.
- **``ResourceWarning`` noise when environments are closed.** The project README
  recommends ``PYTHONWARNINGS=ignore::ResourceWarning`` for MODFLOW subprocess
  cleanup.
- **``flopyarcade-view3d`` fails.** The console script is declared as
  ``flopyarcade.webgl_viewer:main``, but ``flopyarcade/webgl_viewer.py`` does not
  exist on ``main``, so the command raises ``ModuleNotFoundError``. Use
  ``flopyarcade-benchmark`` and ``python -m flopyarcade.play`` instead.
- **``flopyarcade.__version__`` shows an older number.** It reports the
  *installed distribution* version via ``importlib.metadata``, so it lags
  ``pyproject.toml`` whenever the interpreter imports a previously installed
  wheel. Reinstall with ``pip install -e .`` to synchronise the two.

See also
--------

- :doc:`/quickstart` - first environment and first training run
- :doc:`/concepts` - environment naming, action and observation spaces
- :doc:`/cli` - ``flopyarcade-benchmark``, ``flopyarcade.play`` and trainers
- :doc:`/troubleshooting` - solver and simulator problems
- :doc:`/tutorials/first_env` - guided walkthrough of a single environment
