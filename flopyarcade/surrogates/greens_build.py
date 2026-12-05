#!/usr/bin/env python3
"""Offline build script for Green's-function surrogate tables.

Builds pre-computed .npz tables by running MODFLOW for each well position
on a grid. The resulting table enables O(1) or O(n_wells) head prediction
at runtime without any solver call.

Usage (CLI)
-----------
    python -m flopyarcade.surrogates.greens_build --envtype 4s-c --ngrid 50
    python -m flopyarcade.surrogates.greens_build --envtype 1s-d
    python -m flopyarcade.surrogates.greens_build --envtype 6r-c --ngrid 50 --output ./my_tables/
    python -m flopyarcade.surrogates.greens_build --all  # build all envs except 0s-c

The output .npz files are placed in the package data directory by default:
    flopyarcade/surrogates/data/greens_{envtype}_{nrow}x{ncol}.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_DATA_DIR = Path(__file__).parent / "data"

# All valid env types (from env_config.py), excluding 0s-c
ALL_ENVTYPES = [
    '1s-d', '1s-c', '1r-d', '1r-c',
    '2s-d', '2s-c', '2r-d', '2r-c',
    '3s-d', '3s-c', '3r-d', '3r-c',
    '4s-d', '4s-c', '4r-d', '4r-c',
    '5s-c', '5r-c',
    '6s-c', '6r-c',
]


def _zero_all_wells(env, n_wells: int) -> None:
    """Set all helper wells to zero rate at a neutral position."""
    if not hasattr(env, 'helperWells') or env.helperWells is None:
        return
    for i in range(1, n_wells + 1):
        env.helperWells[f'wellX{i}'] = 50.0
        env.helperWells[f'wellY{i}'] = 50.0
        env.helperWells[f'wellQ{i}'] = 0.0
        if f'actionValueX{i}' in env.helperWells:
            env.helperWells[f'actionValueX{i}'] = 50.0
        if f'actionValueY{i}' in env.helperWells:
            env.helperWells[f'actionValueY{i}'] = 50.0
        if f'actionValueQ{i}' in env.helperWells:
            env.helperWells[f'actionValueQ{i}'] = 0.0
    if hasattr(env, '_update_cell_info'):
        env._update_cell_info()
    if hasattr(env, '_update_modflow_wel'):
        env._update_modflow_wel()


def _set_single_well(env, w: int, gx: float, gy: float, qq: float) -> None:
    """Set well w to position (gx, gy) with rate qq."""
    if not hasattr(env, 'helperWells') or env.helperWells is None:
        return
    env.helperWells[f'wellX{w}'] = float(gx)
    env.helperWells[f'wellY{w}'] = float(gy)
    env.helperWells[f'wellQ{w}'] = float(qq)
    if f'actionValueX{w}' in env.helperWells:
        env.helperWells[f'actionValueX{w}'] = float(gx)
    if f'actionValueY{w}' in env.helperWells:
        env.helperWells[f'actionValueY{w}'] = float(gy)
    if f'actionValueQ{w}' in env.helperWells:
        env.helperWells[f'actionValueQ{w}'] = float(qq)
    if hasattr(env, '_update_cell_info'):
        env._update_cell_info()
    if hasattr(env, '_update_modflow_wel'):
        env._update_modflow_wel()


def build_greens_table(
    envtype: str = "4s-c",
    nrow: int = 100,
    ncol: int = 100,
    n_grid: int = 50,
    output_dir: str | Path | None = None,
    seed: int = 42,
) -> Path:
    """Build a Green's-function table for a given environment type.

    Parameters
    ----------
    envtype : str
        FloPyArcade environment type (e.g. '4s-c', '6r-c', '1s-d').
    nrow, ncol : int
        Grid dimensions.
    n_grid : int
        Number of grid points per axis for well-position interpolation.
        For envs with 0 helper wells, this is ignored (table is just h_base).
    output_dir : str or Path, optional
        Where to save the .npz (default: package data/).
    seed : int
        Random seed for env initialization.

    Returns
    -------
    Path
        Path to the saved .npz file.
    """
    from flopyarcade import FloPyEnv

    out_dir = Path(output_dir) if output_dir else _DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"greens_{envtype.replace('-', '_')}_{nrow}x{ncol}.npz"

    print(f"\n{'='*60}")
    print(f"Building Green's table: envtype={envtype}, grid={nrow}x{ncol}, n_grid={n_grid}")
    print(f"Output: {out_path}")
    print(f"{'='*60}")

    # Initialize env
    env = FloPyEnv(
        ENVTYPE=envtype, nRow=nrow, nCol=ncol,
        flagRender=False, flagSavePlot=False,
        initWithSolution=True, _seed=seed,
    )

    n_wells = getattr(env, 'nHelperWells', 0)
    if n_wells is None:
        n_wells = 0

    K = 10.0
    try:
        if hasattr(env, 'mf') and env.mf is not None:
            mf = env.mf
            if hasattr(mf, 'lpf') and mf.lpf is not None:
                lpf = mf.lpf
                for attr in ('hk', 'hc', 'K'):
                    if hasattr(lpf, attr):
                        val = getattr(lpf, attr)
                        if type(val).__name__ not in ('Mock', 'MagicMock'):
                            try:
                                arr = np.asarray(val.array if hasattr(val, 'array') else val, dtype=np.float64)
                                if arr.size > 0 and np.isfinite(arr).any():
                                    K = float(np.mean(arr))
                                    break
                            except (AttributeError, TypeError, ValueError):
                                pass
    except Exception:
        pass

    print(f"  K={K:.2f}, nHelperWells={n_wells}")

    if n_wells == 0:
        # Check if this is a main-well env (wellX/wellY/wellQ exist)
        has_main_well = hasattr(env, 'wellX') and hasattr(env, 'wellY') and hasattr(env, 'wellQ')
        if not has_main_well or env.wellQ == 0:
            # Truly no wells: just store h_base
            env.runMODFLOW(check=False)
            h_base = np.asarray(env.heads, dtype=np.float64)
            if h_base.ndim == 3:
                h_base = h_base[0]
            print(f"  h_base: range [{h_base.min():.3f}, {h_base.max():.3f}] (no wells)")
            np.savez_compressed(
                out_path,
                G=np.zeros((1, 1, nrow, ncol), dtype=np.float32),
                h_base=h_base.astype(np.float32),
                x_grid=np.array([50.0], dtype=np.float32),
                y_grid=np.array([50.0], dtype=np.float32),
                K=np.float32(K),
                nrow=np.int32(nrow),
                ncol=np.int32(ncol),
                n_wells=np.int32(0),
                envtype=np.array(envtype),
                n_grid=np.int32(1),
            )
            final_mb = out_path.stat().st_size / 1e6
            print(f"  Saved: {out_path} ({final_mb:.2f} MB)")
            return out_path

        # Main-well env: build G for the main well position range
        print(f"  Main well detected: X={env.wellX:.2f}, Y={env.wellY:.2f}, Q={env.wellQ:.2f}")
        margin = max(20, ncol // 10)
        x_min = max(3, float(env.wellX) - margin)
        x_max = min(ncol - 3, float(env.wellX) + margin)
        y_min = max(3, float(env.wellY) - margin)
        y_max = min(nrow - 3, float(env.wellY) + margin)
        x_grid = np.linspace(x_min, x_max, n_grid)
        y_grid = np.linspace(y_min, y_max, n_grid)
        print(f"  Main-well grid: X=[{x_min:.1f}, {x_max:.1f}], Y=[{y_min:.1f}, {y_max:.1f}], {n_grid}x{n_grid}")

        # h_base: run with well at zero rate
        original_q = env.wellQ
        env.wellQ = 0.0
        env._update_cell_info()
        env._update_modflow_wel()
        env.runMODFLOW(check=False)
        h_base = np.asarray(env.heads, dtype=np.float64)
        if h_base.ndim == 3:
            h_base = h_base[0]
        env.wellQ = original_q
        env._update_cell_info()
        env._update_modflow_wel()
        print(f"  h_base: range [{h_base.min():.3f}, {h_base.max():.3f}]")

        # Build G table: G(gi,gj) = head with unit well at (x_grid[gi], y_grid[gj]) - h_base
        G_store = np.zeros((n_grid, n_grid, nrow, ncol), dtype=np.float32)
        t0 = time.perf_counter()
        total = n_grid * n_grid
        for gi, gx in enumerate(x_grid):
            for gj, gy in enumerate(y_grid):
                env.wellX = float(gx)
                env.wellY = float(gy)
                env.wellQ = 1.0  # unit rate for Green's function
                env._update_cell_info()
                env._update_modflow_wel()
                env.runMODFLOW(check=False)
                h = np.asarray(env.heads, dtype=np.float64)
                if h.ndim == 3:
                    h = h[0]
                G_store[gi, gj] = (h - h_base).astype(np.float32)

            # Restore well Q
            env.wellQ = original_q
            if (gi + 1) % 10 == 0 or gi == n_grid - 1:
                elapsed = time.perf_counter() - t0
                rate = (gi + 1) * n_grid / elapsed if elapsed > 0 else 1
                eta = (total - (gi + 1) * n_grid) / rate if rate > 0 else 0
                print(f"  Progress: {gi+1}/{n_grid} ({(gi+1)*n_grid}/{total} solves) "
                      f"[{elapsed:.0f}s, ETA {eta:.0f}s]")

        build_time = time.perf_counter() - t0
        raw_mb = G_store.nbytes / 1e6
        print(f"  Build complete: {total} solves, {build_time:.1f}s, {raw_mb:.0f} MB (float32)")

        np.savez_compressed(
            out_path,
            G=G_store,
            h_base=h_base.astype(np.float32),
            x_grid=x_grid.astype(np.float32),
            y_grid=y_grid.astype(np.float32),
            K=np.float32(K),
            nrow=np.int32(nrow),
            ncol=np.int32(ncol),
            n_wells=np.int32(1),
            envtype=np.array(envtype),
            n_grid=np.int32(n_grid),
        )
        final_mb = out_path.stat().st_size / 1e6
        print(f"  Saved: {out_path} ({final_mb:.1f} MB compressed)")
        return out_path

    # Determine grid bounds from well positions
    xs = [float(env.helperWells.get(f'wellX{i}', 50)) for i in range(1, n_wells + 1)]
    ys = [float(env.helperWells.get(f'wellY{i}', 50)) for i in range(1, n_wells + 1)]
    margin = max(10, ncol // 10)
    x_min = max(3, min(xs) - margin)
    x_max = min(ncol - 3, max(xs) + margin)
    y_min = max(3, min(ys) - margin)
    y_max = min(nrow - 3, max(ys) + margin)
    x_grid = np.linspace(x_min, x_max, n_grid)
    y_grid = np.linspace(y_min, y_max, n_grid)
    spacing = (x_max - x_min) / (n_grid - 1)
    print(f"  Grid bounds: X=[{x_min:.1f}, {x_max:.1f}], Y=[{y_min:.1f}, {y_max:.1f}]")
    print(f"  Grid spacing: {spacing:.2f} m, {n_grid}x{n_grid} = {n_grid*n_grid} solves")

    # h_base (all wells zero)
    _zero_all_wells(env, n_wells)
    env.runMODFLOW(check=False)
    h_base = np.asarray(env.heads, dtype=np.float64)
    if h_base.ndim == 3:
        h_base = h_base[0]
    print(f"  h_base: range [{h_base.min():.3f}, {h_base.max():.3f}]")

    # Build G table
    G_store = np.zeros((n_grid, n_grid, nrow, ncol), dtype=np.float32)
    t0 = time.perf_counter()
    total = n_grid * n_grid
    for gi, gx in enumerate(x_grid):
        for gj, gy in enumerate(y_grid):
            _zero_all_wells(env, n_wells)
            _set_single_well(env, 1, float(gx), float(gy), 1.0)
            env.runMODFLOW(check=False)
            h = np.asarray(env.heads, dtype=np.float64)
            if h.ndim == 3:
                h = h[0]
            G_store[gi, gj] = (h - h_base).astype(np.float32)

        if (gi + 1) % 10 == 0 or gi == n_grid - 1:
            elapsed = time.perf_counter() - t0
            rate = (gi + 1) * n_grid / elapsed if elapsed > 0 else 1
            eta = (total - (gi + 1) * n_grid) / rate if rate > 0 else 0
            print(f"  Progress: {gi+1}/{n_grid} ({(gi+1)*n_grid}/{total} solves) "
                  f"[{elapsed:.0f}s, ETA {eta:.0f}s]")

    build_time = time.perf_counter() - t0
    raw_mb = G_store.nbytes / 1e6
    print(f"  Build complete: {total} solves, {build_time:.1f}s, {raw_mb:.0f} MB (float32)")

    # Save
    np.savez_compressed(
        out_path,
        G=G_store,
        h_base=h_base.astype(np.float32),
        x_grid=x_grid.astype(np.float32),
        y_grid=y_grid.astype(np.float32),
        K=np.float32(K),
        nrow=np.int32(nrow),
        ncol=np.int32(ncol),
        n_wells=np.int32(n_wells),
        envtype=np.array(envtype),
        n_grid=np.int32(n_grid),
    )
    final_mb = out_path.stat().st_size / 1e6
    print(f"  Saved: {out_path} ({final_mb:.1f} MB compressed)")

    return out_path


def build_all(
    nrow: int = 100,
    ncol: int = 100,
    n_grid: int = 50,
    output_dir: str | Path | None = None,
    seed: int = 42,
    envtypes: list[str] | None = None,
) -> dict[str, Path]:
    """Build Green's tables for all (or specified) environment types.

    Returns a dict mapping envtype -> output path.
    """
    envs = envtypes or ALL_ENVTYPES
    results = {}
    t_start = time.perf_counter()
    for i, et in enumerate(envs):
        print(f"\n[{i+1}/{len(envs)}] Building {et}...")
        try:
            path = build_greens_table(
                envtype=et, nrow=nrow, ncol=ncol,
                n_grid=n_grid, output_dir=output_dir, seed=seed,
            )
            results[et] = path
        except Exception as e:
            print(f"  ERROR: {et}: {e}")
            results[et] = None

    total_time = time.perf_counter() - t_start
    n_ok = sum(1 for v in results.values() if v is not None)
    total_size = sum(
        results[et].stat().st_size for et in results if results[et] is not None
    )
    print(f"\n{'='*60}")
    print(f"BUILD COMPLETE: {n_ok}/{len(envs)} tables, {total_time:.0f}s, "
          f"{total_size/1e6:.1f} MB total")
    print(f"{'='*60}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Green's-function surrogate tables for FloPyArcade."
    )
    parser.add_argument("--envtype", default=None,
                        help="Single environment type to build")
    parser.add_argument("--all", action="store_true",
                        help="Build tables for ALL env types (except 0s-c)")
    parser.add_argument("--envtypes", nargs="+", default=None,
                        help="Specific env types to build (e.g. 4s-c 6r-c)")
    parser.add_argument("--nrow", type=int, default=100,
                        help="Grid rows (default: 100)")
    parser.add_argument("--ncol", type=int, default=100,
                        help="Grid columns (default: 100)")
    parser.add_argument("--ngrid", type=int, default=50,
                        help="Well-position grid points per axis (default: 50)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: package data/)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    if args.all:
        build_all(
            nrow=args.nrow, ncol=args.ncol, n_grid=args.ngrid,
            output_dir=args.output, seed=args.seed,
        )
    elif args.envtypes:
        build_all(
            nrow=args.nrow, ncol=args.ncol, n_grid=args.ngrid,
            output_dir=args.output, seed=args.seed, envtypes=args.envtypes,
        )
    elif args.envtype:
        build_greens_table(
            envtype=args.envtype, nrow=args.nrow, ncol=args.ncol,
            n_grid=args.ngrid, output_dir=args.output, seed=args.seed,
        )
    else:
        parser.print_help()
        print("\nError: specify --envtype, --envtypes, or --all")
        sys.exit(1)


if __name__ == "__main__":
    main()
