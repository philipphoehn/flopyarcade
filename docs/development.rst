Development Guide
===================

This page covers the contributor workflow: setting up a development environment,
running tests, linting, and building the documentation.

Development install
-------------------

Install the package in editable mode with the ``dev`` extra, which pulls in
test and coverage tools:

.. code-block:: bash

    git clone https://github.com/philipphoehn/flopyarcade.git
    cd flopyarcade
    pip install -e ".[dev]"

The ``dev`` extra installs:

.. list-table:: dev extra dependencies
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Purpose
   * - ``pytest``
     - Test runner
   * - ``pytest-cov``
     - Coverage reporting for pytest
   * - ``coverage``
     - Coverage measurement backend

If you plan to run benchmarks or load Keras/TensorFlow models, also install the
``solvers`` extra:

.. code-block:: bash

    pip install -e ".[solvers,dev]"

Fetch the binary artifacts needed for testing (MODFLOW solvers, surrogate
tables, pre-trained policy models):

.. code-block:: bash

    python -m flopyarcade.fetch --all

Running the test suite
----------------------

The project defines one custom pytest marker:

.. list-table:: pytest markers
   :header-rows: 1
   :widths: 20 80

   * - Marker
     - Description
   * - ``slow``
     - Tests marked as slow; deselect with ``-m "not slow"``

The CI workflow (``.github/workflows/test.yml``) splits the test run into
three phases to isolate failures and manage timeouts:

1. **Fast tests** — deselect slow tests, ignore two heavy test files:

   .. code-block:: bash

       pytest flopyarcade/tests/ -v --timeout=1800 \
           -m "not slow" \
           --ignore=flopyarcade/tests/test_cov_render.py \
           --ignore=flopyarcade/tests/test_cov_envbase.py \
           --cov=flopyarcade --cov-append

2. **Isolated mock tests** — run the two ignored files separately with a
   shorter timeout:

   .. code-block:: bash

       pytest flopyarcade/tests/test_cov_render.py \
              flopyarcade/tests/test_cov_envbase.py \
              -v --timeout=600 \
              --cov=flopyarcade --cov-append

3. **Slow tests** — run only the slow-marked tests with coverage XML output:

   .. code-block:: bash

       pytest flopyarcade/tests/ -v --timeout=3600 \
           -m "slow" \
           --cov=flopyarcade --cov-append \
           --cov-report=xml:coverage.xml \
           --cov-report=term-missing

All three phases set ``PYTHONWARNINGS=ignore::ResourceWarning`` to suppress
MODFLOW subprocess cleanup warnings.

For local development, run fast tests first:

.. code-block:: bash

    PYTHONWARNINGS=ignore::ResourceWarning pytest flopyarcade/tests/ -v -m "not slow"

Linting with Ruff
-----------------

The project uses `Ruff <https://docs.astral.sh/ruff/>`_ for linting. The
configuration lives in ``pyproject.toml``:

.. list-table:: Ruff configuration
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Value
   * - ``line-length``
     - ``120``
   * - ``target-version``
     - ``py310``
   * - ``select``
     - ``E``, ``F``, ``W``

The ``select`` rules enable pycodestyle (``E``), Pyflakes (``F``), and pycodestyle whitespace rules (``W``).
Several rules are ignored to accommodate legacy patterns:

.. list-table:: Ignored Ruff rules
   :header-rows: 1
   :widths: 15 85

   * - Rule
     - Reason
   * - ``E501``
     - Line length (handled separately)
   * - ``E402``
     - Module level import not at top (matplotlib Agg)
   * - ``F401``
     - Star-import re-exports
   * - ``F405``
     - May be undefined (star imports)
   * - ``F811``
     - Redefinition (legacy patterns)
   * - ``F821``
     - Undefined name (legacy)
   * - ``F841``
     - Unused local variables
   * - ``W293``
     - Blank line whitespace
   * - ``E702``
     - Multiple statements (semicolon)
   * - ``E711``
     - Comparison to None
   * - ``E712``
     - Comparison to True/False
   * - ``E722``
     - Bare except
   * - ``E741``
     - Ambiguous variable name
   * - ``W292``
     - No newline at EOF
   * - ``W291``
     - Trailing whitespace
   * - ``E401``
     - Multiple imports on one line
   * - ``I001``
     - Import sorting

Run Ruff from the repository root:

.. code-block:: bash

    pip install ruff
    ruff check flopyarcade/ tools/ --output-format=concise

CI in this workflow runs Ruff on ``flopyarcade/`` and ``tools/`` only.

Building the documentation locally
----------------------------------

The documentation uses Sphinx with the Alabaster theme and MyST parser.

.. code-block:: bash

    pip install sphinx myst-parser numpy scipy gymnasium matplotlib Pillow numba imageio joblib
    python3 -m sphinx -b html docs docs/_build/html

Open the result:

.. code-block:: bash

    xdg-open docs/_build/html/index.html   # Linux
    open docs/_build/html/index.html         # macOS

The ``docs/conf.py`` configuration enables these Sphinx extensions:

.. list-table:: Sphinx extensions
   :header-rows: 1
   :widths: 35 65

   * - Extension
     - Purpose
   * - ``sphinx.ext.autodoc``
     - Auto-generate API docs from docstrings
   * - ``sphinx.ext.napoleon``
     - Parse Google-style and NumPy-style docstrings
   * - ``sphinx.ext.viewcode``
     - Link to source code in HTML output
   * - ``sphinx.ext.intersphinx``
     - Cross-reference Python, NumPy, SciPy, Gymnasium docs
   * - ``myst_parser``
     - Render Markdown files (e.g. ``CHANGELOG.md``, ``ROADMAP.md``)

CI workflow overview
--------------------

The project maintains five GitHub Actions workflows:

.. list-table:: Workflow files
   :header-rows: 1
   :widths: 28 72

   * - File
     - Purpose
   * - ``test.yml``
     - Run the test suite (fast, isolated, and slow phases) on push/PR to ``main``; lint with Ruff; upload coverage to CodeCov
   * - ``benchmark.yml``
     - Run ``flopyarcade-benchmark`` on workflow_dispatch or when benchmark-related source changes; upload results; auto-update ``LEADERBOARD.md`` on manual dispatch
   * - ``publish.yml``
     - Build sdist/wheel and publish to TestPyPI or PyPI on tag push or manual dispatch
   * - ``build-standalone.yml``
     - Build standalone executables for macOS (ARM64), Windows, and Linux on release or manual dispatch
   * - ``build-mac-prototype.yml``
     - Build a macOS prototype application on manual dispatch

Contributing
------------

See ``CONTRIBUTING.md`` in the repository root for the full contribution guide,
including code style, branch naming, pull request expectations, and the review
process.
See also
--------

* :doc:`cli` for command-line tool reference
* :doc:`tutorials/benchmark_model` for benchmark walkthrough
* ``ROADMAP.md`` in the repository root for planned features
