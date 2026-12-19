#!/usr/bin/env python3
"""Standalone cProfile wrapper for FloPyArcade game loop.

Profiles a single environment type and publishes a structured JSON artifact.

Usage:
    python tools/profile.py --envtype 1s-d --episodes 10 --steps 200

Output:
    tools/profile_results/<envtype>.json   (structured profile data)

This does NOT modify the game code. It wraps the play loop externally
and reports the top-N hotspots as JSON for versioning and comparison.
"""

import argparse
import cProfile
import json
import pstats
import sys
import io
import time
import platform
from pathlib import Path
from datetime import datetime, timezone


def parse_args():
    p = argparse.ArgumentParser(description="Profile FloPyArcade game loop")
    p.add_argument("--envtype", default="1s-d", help="Environment type (default: 1s-d)")
    p.add_argument("--episodes", type=int, default=10, help="Number of episodes (default: 10)")
    p.add_argument("--steps", type=int, default=200, help="Max steps per episode (default: 200)")
    p.add_argument("--top", type=int, default=30, help="Top N functions (default: 30)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--output-dir", default=None,
                   help="Output directory (default: tools/profile_results/)")
    p.add_argument("--solver-backend", default=None, choices=[None, "numba", "direct"],
                   help="Alternative solver: numba (PCG) or direct (SuperLU). Default: MODFLOW subprocess.")
    return p.parse_args()


def run_game_loop(envtype, n_episodes, max_steps, seed, solver_backend=None):
    """Run the actual game loop to profile."""
    from flopyarcade import FloPyArcade

    total_reward = 0.0
    for ep in range(n_episodes):
        game = FloPyArcade(ENVTYPE=envtype, flagRender=False, NAGENTSTEPS=max_steps,
                          solverBackend=solver_backend)
        obs = game.reset(seed=seed + ep)
        for step in range(max_steps):
            action = game.action_space.sample()
            obs, reward, done, truncated, info = game.step(action)
            total_reward += reward
            if done or truncated:
                break
        game.close()
    return total_reward


def extract_top_functions(stats, top_n):
    """Extract top-N function stats as a list of dicts."""
    stream = io.StringIO()
    stats.stream = stream
    stats.sort_stats("cumulative")
    stats.print_stats(top_n)
    stream.seek(0)
    lines = stream.read().split("\n")

    # Parse the pstats table
    functions = []
    in_data = False
    for line in lines:
        if "ncalls" in line and "tottime" in line:
            in_data = True
            continue
        if in_data and line.strip() and "\t" not in line:
            parts = line.split()
            if len(parts) >= 6 and parts[0].replace(".", "", 1).isdigit() == False:
                continue
        if in_data:
            parts = line.split()
            if len(parts) >= 6:
                try:
                    ncalls = int(parts[0].replace(",", ""))
                    tottime = float(parts[2])
                    percall = float(parts[4])
                    name = " ".join(parts[5:])
                    functions.append({
                        "ncalls": ncalls,
                        "tottime": tottime,
                        "percall": percall,
                        "name": name,
                    })
                except (ValueError, IndexError):
                    pass
    return functions[:top_n]


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else Path("tools/profile_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.envtype}.json"

    print(f"Profiling: {args.envtype}, {args.episodes} episodes, {args.steps} steps max")
    print(f"Output: {out_file}")

    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    total_reward = run_game_loop(args.envtype, args.episodes, args.steps, args.seed,
                                solver_backend=args.solver_backend)
    profiler.disable()
    wall_time = time.perf_counter() - t0

    # Extract function-level stats
    stats = pstats.Stats(profiler)
    top_functions = extract_top_functions(stats, args.top)

    # Build structured JSON
    result = {
        "envtype": args.envtype,
        "solver": args.solver_backend or "modflow",
        "episodes": args.episodes,
        "max_steps": args.steps,
        "seed": args.seed,
        "wall_time_s": round(wall_time, 4),
        "ms_per_episode": round(wall_time / args.episodes * 1000, 2),
        "total_reward": round(total_reward, 4),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_functions": top_functions,
    }

    out_file.write_text(json.dumps(result, indent=2))
    print(f"\nJSON profile: {out_file}")
    print(f"  Wall time: {wall_time:.2f}s ({wall_time/args.episodes*1000:.1f} ms/ep)")
    print("  Top 5 functions:")
    for f in top_functions[:5]:
        print(f"    {f['tottime']:.4f}s  {f['ncalls']:<8} {f['name'][:60]}")


if __name__ == "__main__":
    main()
