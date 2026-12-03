#!/usr/bin/env python3
"""Exact head-field lookup table for discrete-action environments (1s-d, 2s-d, 3s-d, etc).

For environments where the state is a small set of discrete boundary-head
combinations, the head field is a deterministic function of that state.
A lookup table stores the exact MODFLOW output for each reachable state,
giving zero-error prediction at O(1) lookup time.

Usage
-----
    from flopyarcade.surrogates import GreensLookupTable

    lut = GreensLookupTable.from_env('1s-d', nrow=100, ncol=100)
    head = lut.predict(env)  # exact, < 0.01 ms
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

_DATA_DIR = Path(__file__).parent / "data"


class GreensLookupTable:
    """Exact head-field lookup for discrete-state environments.

    Parameters
    ----------
    table_path : str or Path
        Path to a .npz file with keys: keys, heads, nrow, ncol, K, envtype.
    """

    def __init__(self, table_path: str | Path):
        self.table_path = Path(table_path)
        data = np.load(self.table_path, allow_pickle=True)
<<<<<<< HEAD
        self.keys = data["keys"]
        self.heads = data["heads"].astype(np.float32)
        self.nrow = int(data.get("nrow", self.heads.shape[1]))
        self.ncol = int(data.get("ncol", self.heads.shape[2]))
        self.K = float(data.get("K", 10.0))
        self.envtype = str(data.get("envtype", ""))
        self._dict = {tuple(k): i for i, k in enumerate(self.keys)}
=======
        self.nrow = int(data.get("nrow", 100))
        self.ncol = int(data.get("ncol", 100))
        self.K = float(data.get("K", 10.0))
        self.envtype = str(data.get("envtype", ""))

        if "keys" in data and "heads" in data:
            # Lookup-table format: enumerate states -> head fields
            self.keys = data["keys"]
            self.heads = data["heads"].astype(np.float32)
            self._dict = {tuple(k): i for i, k in enumerate(self.keys)}
            self._mode = "lookup"
        elif "G" in data and "h_base" in data:
            # Green's format with n_wells=0: just return h_base
            self._dict = {}
            self._h_base = data["h_base"].astype(np.float32)
            self._mode = "base_only"
        else:
            raise ValueError(
                f"Unrecognized .npz format in {table_path}. "
                f"Expected keys+heads or G+h_base."
            )
>>>>>>> feat/surrogates

    @classmethod
    def from_env(
        cls,
        envtype: str,
        nrow: int = 100,
        ncol: int = 100,
        data_dir: Optional[str | Path] = None,
    ) -> "GreensLookupTable":
        """Auto-discover the .npz lookup table for a given env type."""
        if data_dir is not None:
            candidate = Path(data_dir) / f"greens_{envtype.replace('-', '_')}_{nrow}x{ncol}.npz"
        else:
            candidate = _DATA_DIR / f"greens_{envtype.replace('-', '_')}_{nrow}x{ncol}.npz"
        if not candidate.exists():
            candidate = _DATA_DIR / f"greens_{envtype.replace('-', '_')}.npz"
        if not candidate.exists():
            raise FileNotFoundError(
                f"No lookup table for envtype='{envtype}'. "
                f"Run `python -m flopyarcade.surrogates.greens_build --envtype {envtype}` "
                f"to build it."
            )
        return cls(candidate)

    def _state_key(self, env) -> tuple:
        """Extract the state key from env."""
        parts = []
        for attr in ('actionValueNorth', 'actionValueSouth', 'actionValueEast', 'actionValueWest'):
            if hasattr(env, attr):
                parts.append(round(float(getattr(env, attr)), 4))
        if not parts:
            n_wells = getattr(env, 'nHelperWells', 0)
            hw = getattr(env, 'helperWells', {})
            for i in range(1, n_wells + 1):
                x = float(hw.get(f'wellX{i}', 0))
                y = float(hw.get(f'wellY{i}', 0))
                q = float(hw.get(f'wellQ{i}', 0))
                parts.extend([round(x, 4), round(y, 4), round(q, 4)])
        return tuple(parts)

    def predict(self, env) -> np.ndarray:
        """Look up the exact head field for the current env state."""
<<<<<<< HEAD
=======
        if self._mode == "base_only":
            return self._h_base.astype(np.float64)
>>>>>>> feat/surrogates
        key = self._state_key(env)
        if key not in self._dict:
            key2 = key[:2] if len(key) >= 2 else key
            if key2 in self._dict:
                idx = self._dict[key2]
            else:
                raise KeyError(
                    f"State {key} not found in lookup table. "
                    f"Table has {len(self._dict)} entries."
                )
        else:
            idx = self._dict[key]
        return self.heads[idx].astype(np.float64)

    @property
    def n_states(self) -> int:
        return len(self._dict)

    def __repr__(self) -> str:
        return (
            f"GreensLookupTable(envtype='{self.envtype}', "
            f"n_states={self.n_states}, "
            f"domain={self.nrow}x{self.ncol}, "
            f"K={self.K})"
        )
