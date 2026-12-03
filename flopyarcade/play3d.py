#!/usr/bin/env python3
"""
FloPyArcade 3D Play & Animation — Cyberpunk Edition.

Renders the groundwater environment in 3D using matplotlib 3D:
- Terrain colormap (original FloPyArcade colours)
- Cyberpunk neon accents (magenta particle, cyan well, black bg)
- Trajectory locked to surface
- Optimized: grid cached, batched draws

Default: live onscreen rendering in a single window (like 2D play.py)
Optional: save animation as MP4 or GIF

Usage:
    python -m flopyarcade.play3d                          # live onscreen (demo)
    python -m flopyarcade.play3d --mode live --envtype 3s-d  # live MODFLOW
    python -m flopyarcade.play3d --save --format mp4 --output anim.mp4
"""

import argparse
import os
import sys
import io
import time
import numpy as np
from typing import Optional


class MockEnv:
    """Synthetic environment for 3D demo without MODFLOW."""

    def __init__(self, nrow=40, ncol=40, delr=100.0, delc=100.0,
                 headWest=60.0, headEast=56.0, wellRadius=800.0,
                 ENVTYPE='6r-c'):
        self.nrow = nrow
        self.ncol = ncol
        self.nlay = 1
        self.delr = delr
        self.delc = delc
        self.extentX = ncol * delc
        self.extentY = nrow * delc
        self.zBot = 0.0
        self.zTop = 50.0
        self.ENVTYPE = ENVTYPE
        self.wellRadius = wellRadius
        self.headSpecWest = headWest
        self.headSpecEast = headEast
        self.headSpecNorth = 58.0
        self.headSpecSouth = 57.0
        self.done = False
        self.success = True
        self.rewardCurrent = 142
        self.timeStep = 0
        self.periodLength = 50

        self.wellX = self.extentX * 0.7
        self.wellY = self.extentY * 0.45
        self.wellCoords = [self.wellX, self.wellY]
        self.wellQ = -0.005
        self.minQ = -0.01

        self.particleX = self.extentX * 0.05
        self.particleY = self.extentY * 0.5
        self.particleCoords = [self.particleX, self.particleY]

        self.heads = self._generate_heads()

    def _generate_heads(self):
        x = np.linspace(0, 1, self.ncol)
        y = np.linspace(0, 1, self.nrow)
        X, Y = np.meshgrid(x, y)
        h = (55.0 + 3.0 * (1 - X) + 2.0 * np.sin(X * 4) + 1.5 * np.cos(Y * 3)
             + 0.8 * np.sin(X * 7 + Y * 5)
             - 3.5 * np.exp(-((X - 0.7) ** 2 + (Y - 0.45) ** 2) / 0.01))
        return h

    def reset(self):
        self.particleX = self.extentX * 0.05
        self.particleY = self.extentY * 0.5
        self.particleCoords = [self.particleX, self.particleY]
        self.done = False
        self.rewardCurrent = 142
        self.timeStep = 0
        return {'heads': self.heads}

    def step(self, action=None, teardownOnFinish=True):
        dx = self.extentX * 0.03
        self.particleX += dx
        self.timeStep += 1
        if self.particleX >= self.extentX * 0.95:
            self.particleX = self.extentX * 0.95
            self.done = True
        self.particleCoords = [self.particleX, self.particleY]
        return self.particleCoords, 0.0, self.done, False, {}

    def distance_to_well(self, p1, p2):
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _setup_backend(live: bool):
    """Choose matplotlib backend based on mode."""
    import matplotlib
    if live:
        try:
            matplotlib.use('TkAgg')
        except Exception:
            try:
                matplotlib.use('Qt5Agg')
            except Exception:
                print('Warning: No GUI backend available, falling back to Agg')
                matplotlib.use('Agg')
    else:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _render_frame(env, renderer, step_num, total_steps, plt):
    """Render one frame using the shared renderer (grid cached)."""
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor('#000000')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#000000')
    renderer._draw_frame(ax, step_num, total_steps)
    return fig


def run_demo(nsteps=30, nrow=40, ncol=40,
             save=False, output_path='animation_3d.mp4', fmt='mp4', fps=10):
    """Run 3D demo. Live onscreen by default; optional file export."""
    try:
        from flopyarcade.render3d import Render3D
    except (ImportError, ModuleNotFoundError):
        try:
            from .render3d import Render3D
        except ImportError:
            from render3d import Render3D

    live = not save
    plt = _setup_backend(live)

    print(f"Creating MockEnv ({nrow}x{ncol})...")
    env = MockEnv(nrow=nrow, ncol=ncol)
    renderer = Render3D(env, headless=not live)

    mode_str = 'live onscreen' if live else f'saving to {output_path}'
    print(f"Rendering {nsteps} frames ({mode_str})...")
    t0 = time.time()
    frames = []

    for step in range(nsteps):
        env.step()
        renderer.record_trajectory()

        if live:
            # Single-window live rendering
            renderer.render_live(step + 1, nsteps)
            plt.pause(1.0 / fps)
        else:
            # Headless: render to buffer for video encoding
            fig = _render_frame(env, renderer, step + 1, nsteps, plt)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                        facecolor='#000000')
            buf.seek(0)
            from PIL import Image
            img = np.array(Image.open(buf).convert('RGB'))
            # Ensure even dimensions for libx264
            if img.shape[0] % 2 != 0:
                img = img[:img.shape[0] - 1]
            if img.shape[1] % 2 != 0:
                img = img[:, :img.shape[1] - 1]
            frames.append(img)
            buf.close()
            plt.close(fig)

        if step % 10 == 0:
            print(f"  Frame {step + 1}/{nsteps}")

        if env.done:
            print("  Particle reached destination!")
            break

    if live:
        # Keep window open until user closes it or Ctrl+C
        try:
            plt.show()
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()
    else:
        plt.close('all')

    elapsed = time.time() - t0
    print(f"  {step + 1} frames in {elapsed:.2f}s")

    if save and frames:
        import imageio
        ext = output_path.rsplit('.', 1)[-1].lower()
        if ext == 'gif':
            imageio.mimsave(output_path, frames, duration=int(1000 / fps))
        else:
            imageio.mimsave(output_path, frames, fps=fps,
                            codec='libx264', macro_block_size=1)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Animation saved: {output_path} ({size_mb:.1f} MB, {len(frames)} frames)")

    return output_path if save else None


def run_live(envtype='1s-d', save=False, output_path='frame3d.png',
             nsteps=50, fps=5):
    """Render a live MODFLOW environment in a single window (or save video)."""
    try:
        from flopyarcade.render3d import Render3D
    except (ImportError, ModuleNotFoundError):
        try:
            from .render3d import Render3D
        except ImportError:
            from render3d import Render3D
    from flopyarcade import FloPyEnv

    live = not save
    plt = _setup_backend(live)

    print(f"Creating live environment (ENVTYPE={envtype})...")
    env = FloPyEnv(ENVTYPE=envtype, nRow=25, nCol=25, flagRender=False)
    env.reset()

    renderer = Render3D(env, headless=not live)
    mode_str = 'live onscreen' if live else f'saving to {output_path}'
    print(f"Rendering {nsteps} steps ({mode_str})...")

    frames = []
    for step in range(nsteps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        renderer.record_trajectory()

        if live:
            renderer.render_live(step + 1, nsteps)
            plt.pause(1.0 / fps)
        else:
            fig = _render_frame(env, renderer, step + 1, nsteps, plt)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                        facecolor='#000000')
            buf.seek(0)
            from PIL import Image
            img = np.array(Image.open(buf).convert('RGB'))
            if img.shape[0] % 2 != 0:
                img = img[:img.shape[0] - 1]
            if img.shape[1] % 2 != 0:
                img = img[:, :img.shape[1] - 1]
            frames.append(img)
            buf.close()
            plt.close(fig)

        if step % 10 == 0:
            print(f"  Step {step + 1}/{nsteps} | score={env.rewardCurrent:.1f}")

        if terminated or truncated:
            print("  Episode ended!")
            break

    if live:
        try:
            plt.show()
        except KeyboardInterrupt:
            pass
        finally:
            renderer.close()
    else:
        plt.close('all')

    if save and frames:
        import imageio
        ext = output_path.rsplit('.', 1)[-1].lower()
        if ext == 'gif':
            imageio.mimsave(output_path, frames, duration=int(1000 / fps))
        else:
            imageio.mimsave(output_path, frames, fps=fps,
                            codec='libx264', macro_block_size=1)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Animation saved: {output_path} ({size_mb:.1f} MB, {len(frames)} frames)")

    return output_path if save else None


def main():
    parser = argparse.ArgumentParser(description='FloPyArcade 3D Visualization')
    parser.add_argument('--mode', choices=['demo', 'live'], default='demo',
                        help='demo=synthetic, live=MODFLOW (default: demo)')
    parser.add_argument('--save', action='store_true',
                        help='save animation to file (default: live onscreen)')
    parser.add_argument('--format', choices=['mp4', 'gif'], default='mp4',
                        help='export format when --save is set (default: mp4)')
    parser.add_argument('--output', default=None,
                        help='output file path (default: animation_3d.mp4 or .gif)')
    parser.add_argument('--nsteps', type=int, default=30,
                        help='number of steps (default: 30)')
    parser.add_argument('--nrow', type=int, default=40,
                        help='grid rows (default: 40, demo mode)')
    parser.add_argument('--ncol', type=int, default=40,
                        help='grid columns (default: 40, demo mode)')
    parser.add_argument('--fps', type=int, default=10,
                        help='frame rate (default: 10)')
    parser.add_argument('--envtype', default='1s-d',
                        help='environment type for live mode (default: 1s-d)')
    args = parser.parse_args()

    # Determine output path
    if args.save:
        if args.output:
            output_path = args.output
        else:
            output_path = f'animation_3d.{args.format}'
    else:
        output_path = None

    if args.mode == 'demo':
        run_demo(nsteps=args.nsteps, nrow=args.nrow, ncol=args.ncol,
                 save=args.save, output_path=output_path,
                 fmt=args.format, fps=args.fps)
    elif args.mode == 'live':
        run_live(envtype=args.envtype, save=args.save,
                 output_path=output_path or f'flopyarcade_3d.{args.format}',
                 nsteps=args.nsteps, fps=args.fps)


if __name__ == '__main__':
    main()
