===============
Troubleshooting
===============

Common problems with fixes grounded in the ``main`` branch source. Each
entry names the module or message it is based on.

Simulator binaries missing
--------------------------

**Symptom.** MODFLOW-2005 / MODPATH runs fail because the executables are not
on disk.

With the default ``solver_backend='mf2005'``, FloPyArcade resolves ``mf2005``
and ``mp6`` under ``flopyarcade/simulators/<platform>/``
(``modflow_runner.py``: ``_get_executable_path`` joins
``simulators/<subfolder>/<base_name>`` onto the package directory). The path
is built even when the file is absent, so the failure surfaces when the
subprocess starts.

**Fix.**

.. code-block:: bash

   python -m flopyarcade.fetch --simulators

``flopyarcade/fetch.py`` downloads these artifacts into the package directory:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Artifact
     - Target directory and description
   * - ``simulators``
     - ``flopyarcade/simulators/`` - MODFLOW standalone binaries (~130 MB)
   * - ``surrogates``
     - ``flopyarcade/surrogates/data/`` - Green's-function lookup tables (~275 MB)
   * - ``policymodels``
     - ``flopyarcade/examples/policymodels/`` - pre-trained Ray policy checkpoints (~35 MB)

Check presence without downloading:

.. code-block:: bash

   python -m flopyarcade.fetch --verify --simulators

``--verify`` prints ``✓ OK`` or ``✗ MISSING`` per artifact. You can also point
``PATHMF2005`` / ``PATHMP6`` at your own executables instead of fetching.

Green's-function tables missing
-------------------------------

**Symptom.** ``FloPyEnv(surrogate='greens')`` raises ``ImportError`` when the
``flopyarcade[surrogates]`` extra is missing, or ``FileNotFoundError`` when no
table exists for the environment:

.. code-block:: text

   No lookup table for envtype='...'. Run
   `python -m flopyarcade.surrogates.greens_build --envtype ...` to build it.

(The message text is produced by ``flopyarcade/surrogates/greens_lookup.py``.)

**Fix - pick one.**

.. code-block:: bash

   # download the pre-built tables
   python -m flopyarcade.fetch --surrogates

   # or build a single table
   python -m flopyarcade.surrogates.greens_build --envtype 6r-c --ngrid 50

``greens_build`` flags (verified from ``flopyarcade/surrogates/greens_build.py``):

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Flag
     - Meaning
   * - ``--envtype``
     - single environment type to build
   * - ``--all``
     - build tables for all env types (except ``0s-c``)
   * - ``--envtypes``
     - specific env types, e.g. ``4s-c 6r-c``
   * - ``--nrow`` / ``--ncol``
     - grid dimensions (default: 100 each)
   * - ``--ngrid``
     - well-position grid points per axis (default: 50)
   * - ``--output``
     - output directory (default: package ``data/``)
   * - ``--seed``
     - random seed (default: 42)

Tables are written as ``greens_<envtype>_<nrow>x<ncol>.npz`` with dashes in
the envtype replaced by underscores. Lookup tries the size-specific name first,
then ``greens_<envtype>.npz``; grid sizes must match what was built, or pass
``data_dir`` to ``GreensLookupTable.from_env``.

TensorFlow / absl log noise
---------------------------

The package sets ``TF_CPP_MIN_LOG_LEVEL='3'`` internally on import
(``actions.py``, ``agent.py``, ``arcade.py``, ``_core.py``,
``modflow_runner.py``, ``modpath_runner.py``, ``observations.py``). That knob is
read by TensorFlow's *absl logger*, which does not exist yet while the native
libraries load. The following lines are written before any environment variable
can apply:

.. code-block:: text

   WARNING: All log messages before absl::InitializeLog() is called ...
   E0000 ... cuda_dnn.cc:... Unable to register cuDNN factory ...
   E0000 ... cuda_blas.cc:... Unable to register cuBLAS factory ...
   W0000 ... computation_placer.cc:... computation placer already registered.

They are cosmetic: the game starts and runs normally. Measured against
TensorFlow 2.21, none of ``TF_CPP_MIN_LOG_LEVEL``, ``ABSL_MIN_LOG_LEVEL``,
``TF_ENABLE_ONEDNN_OPTS`` or ``CUDA_VISIBLE_DEVICES`` removes them, and a bare
``import tensorflow`` reproduces the duplicated registration on its own.

**Fix.** ``flopyarcade/__init__.py`` wraps its first TensorFlow import in a
file-descriptor level guard (``_silenceNativeStderr``) - the only level that
reaches this output. Captured text is replayed when the import fails, so genuine
errors are never hidden.

**Opt out.** To see the raw native output again:

.. code-block:: bash

   export FLOPYARCADE_VERBOSE_IMPORT=1

Exporting ``TF_CPP_MIN_LOG_LEVEL=3`` yourself before starting Python still helps
with the later ``cpu_feature_guard`` family, but it does not silence the lines
listed above.

ResourceWarning noise
---------------------

MODFLOW subprocess cleanup can emit ``ResourceWarning`` messages. The README
recommends suppressing them:

.. code-block:: bash

   export PYTHONWARNINGS=ignore::ResourceWarning

``flopyarcade-view3d`` does not work
------------------------------------

``pyproject.toml`` maps the console script ``flopyarcade-view3d`` to
``flopyarcade.webgl_viewer:main``, but ``flopyarcade/webgl_viewer.py`` does
not exist on ``main``; importing the module raises ``ModuleNotFoundError``.
This is a known broken entry point on ``main``; it is documented here rather
than fixed.

The 3D play module does exist and is documented in the README:

.. code-block:: bash

   python -m flopyarcade.play3d --envtype 3s-d

Version string mismatch
-----------------------

``flopyarcade.__version__`` resolves to the *installed distribution* version
via ``importlib.metadata`` and falls back to a literal only for uninstalled
source checkouts. If it prints an older number than ``pyproject.toml``, the
interpreter is importing a previously installed wheel; reinstall with
``pip install -e .`` (editable) or ``pip install -U flopyarcade``. Compare with:

.. code-block:: bash

   python -c "import flopyarcade; print(flopyarcade.__version__)"

FAQ
---

How do I pick an ``ENVTYPE``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the naming convention (:doc:`/concepts`): the leading digit is the number
of pumping wells, ``s``/``r`` select a fixed or random layout, and ``-d``/``-c``
select discrete or continuous actions. The README benchmark table marks ``1s-d``,
``2s-d`` and ``3s-d`` as both human-playable and benchmarked; ``1s-d`` is also
the ``FloPyEnv`` default.

How do I reproduce results with seeds?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``_seed`` to ``FloPyEnv`` or ``seed`` to ``reset()``; the benchmark CLI
defaults to ``--seed 42``. Seeding covers ``numpy.random``, the Python
``random`` module and TensorFlow when installed. Identical scores across
different solver backends are not guaranteed; see :doc:`/configuration`.

How fast is simulation compared to the surrogate?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per the README's surrogate accuracy table: for ``1s-d``-``3r-c`` the Green's
surrogate is exact (0.0 m head RMSE) and about 127x faster; for the
helper-well families (``4*``-``6*``) the head RMSE is 0.01-0.12 m with an
11-15x speedup. The surrogate requires pre-built ``.npz`` tables (see above)
and the ``flopyarcade[surrogates]`` extra.

Why is ``flopyarcade.play_againstai`` absent from the API reference?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``flopyarcade/play_againstai.py`` imports ``ray.rllib.agents.dqn.ApexTrainer``
at module import time. Ray 2.x no longer publishes ``ray.rllib.agents``, so the
module cannot be imported (``ModuleNotFoundError: No module named
'ray.rllib.agents'``) and Sphinx autodoc silently skips it, leaving that one
module out of :doc:`/api`. The test suite installs a shim for the removed API
in ``flopyarcade/tests/conftest.py``; documentation builds do not. Every other
module listed in :doc:`/api` renders normally.

See also
--------

- :doc:`/concepts` - environment types, spaces, solvers, surrogates
- :doc:`/configuration` - every ``FloPyEnv`` keyword argument
- :doc:`/cli` - command line tools
