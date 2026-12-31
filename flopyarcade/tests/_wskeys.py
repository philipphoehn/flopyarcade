"""xdist-safe MODFLOW workspace naming for the test suite.

``EnvBaseMixin._init0s-c`` derives the model workspace from
``self.MODELNAME[:15]`` (``env_base.py``), so two tests passing the same
``MODELNAME`` share one MODFLOW input/output directory. That is harmless in a
serial run, but under pytest-xdist several worker processes rewrite the same
files at once and the suite fails in an order-dependent way that looks like a
product regression.

``FloPyEnv.__init__`` accepts no workspace override, so ``MODELNAME`` is the
only lever available to tests. A per-worker prefix cannot simply be prepended:
the longest envtype (``5s-c-cost``, 9 chars) already puts ``reg_5s-c-cost_5`` at
exactly the 15-character limit, so a prepended worker tag would be truncated
away and collapse distinct paths back together.

Instead each name is rewritten inside the budget as ``<head>_<digest>``:

* ``head`` keeps up to 8 alphanumeric characters of the requested name so the
  suite's ``models/unittest*`` / ``temp/unittest*`` cleanup globs still match.
* ``digest`` is 6 hex characters of ``sha256(worker_id | full_name)``, so the
  result differs per xdist worker and per requested name.

The result is at most 15 characters, which makes the production slice the
identity on it -- the truncation cannot collapse two distinct keys.
"""
import hashlib
import os
import re

# Budget is fixed by ``self.exdir = self.MODELNAME[:15]`` in env_base.py.
NAME_BUDGET = 15
_HEAD_CHARS = 8
_DIGEST_CHARS = 6


def unique_modelname(base: str) -> str:
    """Return a collision-free, truncation-safe ``MODELNAME`` for ``base``.

    Args:
        base (str): Requested model name, for example ``reg_1s-d_5``.

    Returns:
        str: At most 15 characters, unique per (xdist worker, base) pair, still
        matched by the suite's ``unittest*`` artifact globs, and unchanged by
        the ``MODELNAME[:15]`` slice applied in ``env_base``.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER", "solo")
    head = re.sub(r"[^0-9a-zA-Z]", "", base)[:_HEAD_CHARS]
    digest = hashlib.sha256(f"{worker}|{base}".encode()).hexdigest()[:_DIGEST_CHARS]
    return f"{head}_{digest}"[:NAME_BUDGET]
