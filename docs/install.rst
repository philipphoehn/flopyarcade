Installation
============

Requirements
------------

* Python 3.10+
* ~200 MB for the core package (no GPU required)
* Optional: TensorFlow / Ray for solvers and parallel training

Quick install
-------------

.. code-block:: bash

    pip install flopyarcade

With solvers (TensorFlow, Keras, neuroevolution):

.. code-block:: bash

    pip install flopyarcade[solvers]

With Ray / RLlib for distributed training:

.. code-block:: bash

    pip install flopyarcade[ray]

With surrogate Green's-function acceleration:

.. code-block:: bash

    pip install flopyarcade[surrogates]

All extras:

.. code-block:: bash

    pip install flopyarcade[all]

Fetching large artifacts
------------------------

MODFLOW standalone binaries, surrogate lookup tables, and pre-trained policy
models are distributed as release artifacts (not in the source tarball).

.. code-block:: bash

    # Fetch everything
    flopyarcade-fetch --all

    # Or individually
    flopyarcade-fetch --simulators
    flopyarcade-fetch --surrogates
    flopyarcade-fetch --policymodels

    # Verify presence without downloading
    flopyarcade-fetch --verify --all

From source
-----------

.. code-block:: bash

    git clone https://github.com/philipphoehn/FloPyArcade.git
    cd FloPyArcade
    pip install -e ".[all]"
    python -m flopyarcade.fetch --all

Docker
------

.. code-block:: bash

    docker build -t flopyarcade .
    docker run --rm -it flopyarcade python -c "import flopyarcade; print(flopyarcade.__version__)"

Verify installation
-------------------

.. code-block:: python

    >>> import flopyarcade
    >>> print(flopyarcade.__version__)
    0.7.36
    >>> env = flopyarcade.FloPyEnv(envType='1s-d')
    >>> obs, _ = env.reset()
    >>> print(obs.shape)
    (137,)
