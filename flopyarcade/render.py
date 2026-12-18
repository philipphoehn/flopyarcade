#!/usr/bin/python3
# -*- coding: utf-8 -*-

# FloPyArcade - render
# author: Philipp Hoehn

#!/usr/bin/python3
# -*- coding: utf-8 -*-

# FloPy Arcade
# provides: simulated groundwater flow environments to test reinforcement learning algorithms
# author: Philipp Hoehn
# philipp.hoehn@yahoo.com


# imports for environments
from builtins import min as py_min, max as py_max
from copy import copy, deepcopy
from ctypes import sizeof, c_voidp
import gc
import hashlib
from matplotlib import use as matplotlibBackend
from matplotlib.ticker import NullLocator
matplotlibBackend('Agg')
from flopy.modflow import Modflow, ModflowBas, ModflowDis, ModflowLpf
from flopy.modflow import ModflowOc, ModflowPcg, ModflowWel
from flopy.mf6 import MFSimulation, ModflowTdis, ModflowIms, ModflowGwf
from flopy.mf6 import ModflowGwfdis, ModflowGwfic, ModflowGwfchd, ModflowGwfnpf
from flopy.mf6 import ModflowGwfoc, ModflowGwfsto, ModflowGwfrcha
from flopy.mf6.modflow.mfgwfwel import ModflowGwfwel
from flopy.modpath import Modpath6 as Modpath
from flopy.modpath import Modpath6Bas as ModpathBas
from flopy.plot import PlotMapView
from flopy.utils import HeadFile, PathlineFile
from flopy.mf6.utils.binarygrid_util import MfGrdFile
from glob import glob
import warnings
warnings.filterwarnings('ignore', 'SelectableGroups dict interface')
warnings.filterwarnings("ignore", category=ResourceWarning)
# warnings.filterwarnings("ignore", category=ResourceWarning, message="Implicitly cleaning up TemporaryDirectory")

import gymnasium as gym
from gymnasium import Env as gymEnv
from gymnasium import spaces
# from gymnasium.wrappers import EnvCompatibility
from imageio import get_writer, imread
from itertools import chain, product
from joblib import dump as joblibDump
from joblib import load as joblibLoad
from math import ceil, floor
from math import cos as mathCos
from math import sin as mathSin
from matplotlib import colormaps
# from matplotlib.colormaps import get_cmap
# from matplotlib.cm import get_cmap
from matplotlib.colors import ListedColormap
import logging as _logging
_logger = _logging.getLogger('matplotlib.axes._axes')
_logger.setLevel(_logging.CRITICAL)  # suppress 'Ignoring fixed y limits' spam
_logger2 = _logging.getLogger('matplotlib.axes._base')
_logger2.setLevel(_logging.CRITICAL)  # matplotlib >=3.11 emits from _base
from matplotlib.pyplot import Circle, close, figure, pause, show
from matplotlib.pyplot import imsave
from matplotlib.pyplot import get_current_fig_manager
from matplotlib.pyplot import margins, NullLocator
from matplotlib.pyplot import waitforbuttonpress
from matplotlib import text as mtext
from matplotlib.transforms import Bbox
from matplotlib import patches as _mpatches
import numpy as np
from numpy import cos as numpyCos
from numpy import sin as numpySin
from numpy import pi as numpyPi
# from numpy import chararray
from numpy import add, arange, argmax, argsort, array, ceil, copy, concatenate, divide, empty
from numpy import expand_dims, extract, float32, frombuffer, int32, linspace, max, maximum, min, minimum
from numpy import mean, multiply, ones, prod, reshape, shape, sqrt, subtract, uint8, unique, zeros
from numpy import sum as numpySum
from numpy import abs as numpyAbs
from numpy.random import randint, random, randn, uniform
from numpy.random import seed as numpySeed
from os import chdir, chmod, environ, listdir, makedirs, pathsep, remove, rmdir, unlink
from os.path import abspath, dirname, exists, join, sep
from platform import system as platformSystem
from shutil import rmtree
from shutil import copy2
from sys import modules
if 'ipykernel' in modules:
    from IPython import display
from time import sleep, time
from xmipy import XmiWrapper
try:
    from scipy.interpolate import PchipInterpolator as _Pchip
except ImportError:
    _Pchip = None

import flopy.utils.binaryfile as bf


# suppressing TensorFlow output on import, except fatal errors
# https://stackoverflow.com/questions/40426502/is-there-a-way-to-suppress-the-messages-tensorflow-prints
from logging import getLogger, FATAL
environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
getLogger('tensorflow').setLevel(FATAL)

# currently ignoring nested array error
# from numpy import VisibleDeprecationWarning
# warnings.filterwarnings("ignore", category=VisibleDeprecationWarning)
warnings.filterwarnings("ignore")

# additional imports for agents
from collections import deque, defaultdict
from datetime import datetime
from gc import collect as garbageCollect
from itertools import count, repeat
from pickle import dump, load
from tensorflow.keras.initializers import glorot_uniform, glorot_normal, random_uniform, random_normal
from tensorflow.keras.layers import Activation, BatchNormalization, Conv2D, Dense
from tensorflow.keras.layers import Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import clone_model, load_model, model_from_json
from tensorflow.keras.models import save_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.random import SeedGenerator
from random import sample as randomSample, seed as randomSeed
from random import shuffle
from tensorflow.compat.v1 import ConfigProto, set_random_seed
from tensorflow.compat.v1 import Session as TFSession
from tensorflow.keras import backend as K
# from tensorflow.compat.v1.keras import backend as K
from tensorflow.keras.models import load_model as TFload_model
from tqdm import tqdm
from uuid import uuid4

from tempfile import TemporaryDirectory
from tempfile import NamedTemporaryFile


# to avoid thread erros
# https://stackoverflow.com/questions/52839758/matplotlib-and-runtimeerror-main-thread-is-not-in-main-loop
# matplotlibBackend('Agg')




class RenderMixin:

    def render(self, mode='human', dpi=120):
        """Plot the simulation state at the current timestep.

        Displays and/or saves the visualization. The active display can take
        user input from the keyboard to control the environment.

        Args:
            mode (str): Render mode, 'human' or 'rgb_array'.
            dpi (int): Resolution of the plot.

        Returns:
            Optional: RGB array of the figure if mode is 'rgb_array'.
        
        """
        return_figure = (mode == 'rgb_array') or self.SAVEPLOT

        if self.ENVTYPE == '0s-c':
            return self.render_envtype_0s_c(return_figure, mode, dpi)
        else:
            return self.render_envtype_other(return_figure, dpi)

    def fig_to_rgb_array(self, fig):
        """Convert a Matplotlib figure canvas to an RGB numpy array.

        Args:
            fig (matplotlib.figure.Figure): Figure to convert.

        Returns:
            numpy.ndarray: RGB array of the figure image.

        """
        # Ensure we have an Agg canvas for pixel export (works in headless mode)
        if not hasattr(fig.canvas, 'tostring_argb'):
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            fig.canvas = FigureCanvasAgg(fig)
        fig.canvas.draw()
        if hasattr(fig.canvas, 'tostring_argb'):
            data = fig.canvas.tostring_argb()
        else:
            buf = fig.canvas.buffer_rgba()
            data = buf.tostring()
        width, height = fig.canvas.get_width_height()
        return copy(frombuffer(data, dtype=uint8).reshape(height, width, 4))

    def _init_figure(self):
        """Initialize the figure and axis for plotting.

        Args:
            self (object): The instance to initialize figure and axis attributes.

        """
        self.fig = figure(figsize=(8, 8))
        self.ax = self.fig.add_subplot(1, 1, 1, aspect='equal', adjustable='datalim')
        self.plotArrays = []

    def _plot_base_map(self):
        """Plot the base grid map with light transparency.

        Args:
            self (object): The instance containing the model map to plot.

        """
        self.modelmap.plot_grid(alpha=0.1)

    def _plot_storm_centers(self):
        """Plot storm centers if current timestep matches a storm start.

        Args:
            self (object): The instance containing storm data and plot axes.
        
        """
        if self.timeStep in self.stormStarts:
            i = self.stormStarts.index(self.timeStep)
            self.ax.scatter(
                self.stormCentersX[i],
                self.stormCentersY[i],
                color='red',
                s=10,
                zorder=10
            )

    def _plot_head_array(self):
        """Plot the head array on the map with colorbar.

        Args:
            self (object): The instance containing head data and plot attributes.

        Returns:
            matplotlib.colorbar.Colorbar: The colorbar instance for the plot.
        
        """
        head = self.head.reshape((self.nlay, self.nrow, self.ncol))
        pa = self.modelmap.plot_array(
            head, vmax=self.chd_west, vmin=self.chd_east
        )
        cb = self.fig.colorbar(pa, ax=self.ax)
        return cb

    def _plot_helper_wells(self):
        """Plot helper wells with color coding and labels.

        Args:
            self (object): The instance containing helper well data and plot axes.
        
        """
        for i in range(self.nHelperWells):
            x = self.actionsDict[f'well{i}x']
            y = self.actionsDict[f'well{i}y']
            Q = self.actionsDict[f'well{i}Q']
            color = 'blue' if Q > 0 else 'red'
            self.ax.scatter(x, y, color=color, s=5, zorder=10)
            self.ax.text(
                x + 3, y, f'{Q:.2f}', fontsize=12, color=color,
                zorder=12, alpha=0.5
            )

    def _display_plot(self, cb):
        """Display the plot for human viewing and remove the colorbar.

        Args:
            self (object): The instance controlling the plot display.
            cb: The colorbar instance to remove after display.
        
        """
        show(block=False)
        timeout = 2.5 if self.timeStep in self.stormStarts else 0.5
        waitforbuttonpress(timeout=timeout)
        cb.remove()

    def _save_gif_if_needed(self):
        """Append image to plotArrays and save GIF if done or at last step.

        Args:
            self (object): The instance containing plot data and configuration.
        
        """
        if self.done or self.timeStep == self.nstp:
            path = join(
                self.wrkspc,
                'runs',
                self.ANIMATIONFOLDER,
                f'{self.MODELNAMEGENCOUNT}.gif'
            )
            self.writeGIFtodisk(path, self.plotArrays, optimizeSize=True)

    def render_envtype_0s_c(self, return_figure, mode, dpi):
        """Render method part for ENVTYPE == '0s-c'.

        Args:
            self (object): The instance containing environment and plot state.
            return_figure (bool): Whether to return the figure as an image array.
            mode: Unused parameter (consider removing if not needed).
            dpi (int): Resolution for saving images.

        Returns:
            numpy.ndarray or None: RGB array if return_figure is True, else None.
        
        """
        if self.timeStep == 0:
            self._init_figure()

        self._update_title()
        self._load_grid()
        self._plot_base_map()

        self.hds = self._load_head_file()  # Optional head file loading
        self._plot_storm_centers()
        cb = self._plot_head_array()
        self._plot_helper_wells()

        return self._handle_display_or_return(cb, return_figure, dpi)

    def render_envtype_other(self, return_figure, dpi):
        """Render method for other environment types.

        Args:
            self (object): The instance managing the environment and plotting.
            return_figure (bool): Whether to return the figure as an image array.
            dpi (int): Resolution for saving images.

        Returns:
            numpy.ndarray or None: RGB array if return_figure is True, else None.
        
        """
        self._init_canvas_if_needed()
        self._plot_environment()

        if return_figure:
            return self._handle_return_figure(dpi)
        else:
            self._handle_display_mode()

    def _init_canvas_if_needed(self):
        """Initialize canvas and reset plotting arrays if first timestep or 
        if not initialized.

        Args:
            self (object): The instance managing canvas and plotting state.
        
        """
        if self.timeStep == 0 or not self.canvasInitialized:
            self.renderInitializeCanvas()
            self.plotfilesSaved = []
            self.plotArrays = []
            self.extent = (
                self.dRow / 2,
                self.extentX - self.dRow / 2,
                self.extentY - self.dCol / 2,
                self.dCol / 2,
            )
            self.fig.canvas.draw()

    def _plot_environment(self):
        """Plot map and all overlays for the non '0s-c' environment.

        Args:
            self (object): The instance containing environment and plotting data.
        
        """
        # Clear axes for each frame to prevent artist accumulation
        # (critical for rgb_array mode where renderClearAxes is not called by _handle_display_mode)
        if getattr(self, "timeStep", 0) > 0:
            self.clear_axis(self.ax)
            self.clear_axis(self.ax2)
            if hasattr(self, 'ax3'):
                self.clear_axis(self.ax3)
        # Plot head array directly on self.ax using pcolormesh
        # (avoids PlotMapView creating a separate figure which breaks blitting)
        heads_raw = np.asarray(self.heads, dtype=np.float64)
        heads_raw = np.squeeze(heads_raw)
        heads_2d = np.ma.masked_where(heads_raw == 999.0, heads_raw)
        x_coords = np.linspace(self.minX, self.minX + self.extentX, self.nCol + 1)
        # Row 0 (north) at TOP, matching well/particle display convention
        y_coords = np.linspace(self.minY + self.extentY, self.minY, self.nRow + 1)
        # Use narrow color range so small head changes (0.5-1 m) are visually distinct
        # Fixed color range: makes 0.5m head changes clearly visible
        # (auto-scale would normalize each frame to same visual range, hiding changes)
        h_min = float(heads_2d.min()) if not heads_2d.mask.all() else 50.0
        h_max = float(heads_2d.max()) if not heads_2d.mask.all() else 65.0
        # Use a WIDE fixed range centered on the data so inter-frame changes show
        cmin = h_min - 1.0
        cmax = h_max + 1.0  # at least 0.3 m
        self.headsplot = self.ax.pcolormesh(
            x_coords, y_coords, heads_2d,
            shading='flat', alpha=1.0, zorder=2, cmap=colormaps['terrain'],
            vmin=cmin, vmax=cmax
        )
        # Plot ibound boundary (masked cells) as a single QuadMesh overlay
        # (O(1) artists instead of O(nRow*nCol) Rectangle patches per frame)
        if hasattr(self, 'ibound'):
            ibound_arr = np.asarray(self.ibound)
            ibound_2d = ibound_arr[0] if ibound_arr.ndim == 3 else ibound_arr
            inactive_mask = ibound_2d <= 0
            if inactive_mask.any():
                overlay_data = np.ma.masked_where(~inactive_mask, np.zeros(inactive_mask.shape))
                x_ov = np.linspace(self.minX, self.minX + self.extentX, self.nCol + 1)
                y_ov = np.linspace(self.minY + self.extentY, self.minY, self.nRow + 1)
                self.ax.pcolormesh(
                    x_ov, y_ov, overlay_data,
                    shading='flat', alpha=0.7, zorder=3,
                    cmap=colormaps['gray'], vmin=0, vmax=1,
                )
        self.renderWellSafetyZone(zorder=3)
        self.renderContourLines(n=30, zorder=4)
        self.renderIdealParticleTrajectory(zorder=5)
        self.renderTextOnCanvasPumpingRate(zorder=10)
        self.renderTextOnCanvasGameOutcome(zorder=10)
        self.renderParticle(zorder=6)
        self.renderParticleTrajectory(zorder=6)
        self.renderTextOnCanvasTimeAndScore(zorder=10)
        # B3: action bar + reward indicator
        if getattr(self, '_action_bar_enabled', True):
            self.renderActionBar(zorder=11)
            self.renderRewardBar(zorder=11)
        self.renderRemoveAxesTicks()
        self.renderSetAxesLimits()
        self.renderAddAxesTextLabels()

        for ax in [self.ax, self.ax2, self.ax3]:
            ax.axis('off')

    def _prepare_figure_for_return(self, dpi):
        """Prepare figure for RGB array return: remove axes, set size and dpi.

        Args:
            self (object): The instance containing the figure to prepare.
            dpi (int): The resolution to set for the figure.

        Returns:
            tuple: Original figure size in inches (width, height).
        
        """
        s = self.fig.get_size_inches()
        ax = self.fig.gca()
        ax.set_axis_off()
        margins(0, 0)
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
        self.fig.tight_layout(pad=0)
        self.fig.set_size_inches(7, 7)
        self.fig.set_dpi(dpi)
        return s

    def _restore_figure_size(self, size):
        """Restore figure size after RGB array extraction.

        Args:
            self (object): The instance containing the figure to resize.
            size (tuple or list): The original figure size in inches.
        
        """
        self.fig.set_size_inches(size)

    def _handle_return_figure(self, dpi):
        """Handle rendering when return_figure is True.

        Args:
            self (object): The instance managing figure rendering and saving.
            dpi (int): Resolution for saving images.

        Returns:
            numpy.ndarray: RGB array of the rendered figure.
        
        """
        size = self._prepare_figure_for_return(dpi)
        imarray = self.fig_to_rgb_array(self.fig)
        self._restore_figure_size(size)

        self.plotArrays.append(imarray)

        if self.SAVEPLOT:
            self.renderSavePlot()
            if self.done or self.timeStep == self.NAGENTSTEPS:
                pathGIF = join(
                    self.wrkspc,
                    'runs',
                    self.ANIMATIONFOLDER,
                    f'{self.MODELNAME}.gif'
                )
                self.writeGIFtodisk(pathGIF, self.plotArrays, optimizeSize=True)

        self.renderClearAxes()
        return imarray

    def renderInitializeCanvas(self):
        """Initialize plot canvas with figure and axes.

        Args:
            self (object): The instance managing the plot canvas initialization.
        
        """
        self._create_figure()
        self._detect_ipython()
        if not self.flagFromIPythonNotebook:
            if self.RENDER or self.MANUALCONTROL:
                self._maximize_figure_window()
        self._setup_axes()
        self._finalize_figure()
        self.canvasInitialized = True

    def _create_figure(self):
        """Create a new figure with a fixed size.

        Args:
            self (object): The instance where the figure will be created.
        
        """
        self.fig = figure(figsize=(7, 7))

    def _maximize_figure_window(self):
        """Maximize the figure window and resize figure to fit.

        Attempts to maximize the figure window using platform-specific methods.
        After maximizing, resizes the figure to match the actual canvas size
        so content is not clipped by window decorations or DPI scaling.

        Args:
            self (object): The instance containing the figure manager.
        
        """
        self.figManager = get_current_fig_manager()
        dpi = self.fig.dpi

        # v0.7.8 -- a different maximization strategy.
        #
        # Previous versions asked the window manager to maximize
        # (state('zoomed')) and then measured the result. That is an
        # asynchronous WM operation: it produced the resolution flicker and, on
        # WMs whose toplevel reports a frame-inclusive size, the top/bottom
        # overfill. We avoid all of that here.
        #
        # Instead we (1) query the SCREEN pixel size synchronously (a
        # deterministic read, no WM round-trip), (2) subtract a modest safety
        # band to absorb window-manager decorations / client-side title bars /
        # the taskbar, and (3) pin BOTH the matplotlib figure size and the Tk
        # toplevel geometry to exactly that same pixel size.
        #
        # Why this neither clips nor shrinks: Tk's window geometry defines the
        # client (drawable) area, while the figure size defines the canvas
        # size. Setting them equal makes the canvas fill the client exactly,
        # so there is no overfill (clipping) and no 'tiny plot in a big
        # window'. The equal-data-aspect grid is limited by the smaller axis
        # and centered on the larger one, so it is never stretched. Because
        # nothing waits on the WM, there is no resolution flicker either.
        try:
            win = self.figManager.window
            sw = win.winfo_screenwidth()
            sh = win.winfo_screenheight()
        except Exception:
            # Headless / unsupported backend: keep the default figure size.
            return

        v_band = 90   # vertical headroom for title bar + taskbar
        h_band = 16   # small horizontal headroom for window borders
        sw, sh = int(sw), int(sh)
        avail_w = py_max(400, sw - h_band)
        avail_h = py_max(400, sh - v_band)

        # Size the figure to the SMALLER screen dimension (typically height),
        # producing a square canvas that the equal-aspect grid fills without
        # stretching or clipping. The toplevel window can be wider; the square
        # canvas is centred by matplotlib.
        side = py_min(avail_w, avail_h)
        self.fig.set_size_inches(side / dpi, side / dpi)
        self.fig.tight_layout(pad=0.)

        # Pin the toplevel to a SQUARE of the same size as the figure, centred
        # horizontally on screen. This prevents Tk from stretching the canvas
        # to a wider toplevel (which would re-stretch the grid and clip it).
        x_off = py_max(0, (avail_w - side) // 2)
        try:
            win.geometry("%dx%d+%d+0" % (side, side, x_off))
            # Force Tk to process the geometry change NOW so the first
            # canvas.draw() renders at the correct size (not the default 7x7).
            win.update_idletasks()
        except Exception:
            pass

    def _finalize_figure(self):
        """Finalize the figure by removing axes and adjusting layout.

        Args:
            self (object): The instance containing the figure to finalize.
        
        """
        ax = self.fig.gca()
        ax.set_axis_off()
        ax.margins(0, 0)
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
        self.fig.tight_layout(pad=0.)

    def renderIdealParticleTrajectory(self, zorder=5):
        """Plot ideal particle trajectory associated with maximum reward.

        Args:
            self (object): The instance containing plotting axes and particle data.
            zorder (int, optional): Drawing order for the plot. Defaults to 5.
        
        """
        # B15: ideal (max-reward) line is now a solid, more prominent guide
        # instead of a faint dashed reference.
        self.ax2.plot(
            [self.minX, self.minX + self.extentX],
            [self.particleY, self.particleY],
            lw=2.5,
            c='white',
            ls='-',
            zorder=zorder,
            alpha=0.85
        )

    def renderContourLines(self, n=30, zorder=4):
        """Plot n contour lines of the head field.

        Args:
            self (object): The instance containing head data and plotting methods.
            n (int, optional): Number of contour levels. Defaults to 30.
            zorder (int, optional): Drawing order for contours. Defaults to 4.
        
        """
        heads_arr = np.squeeze(np.asarray(self.heads, dtype=np.float64))
        self.levels = linspace(float(np.min(heads_arr)), float(np.max(heads_arr)), n)
        x_coords = np.linspace(self.minX, self.minX + self.extentX, self.nCol)
        # Row 0 (north) at TOP, matching pcolormesh & well
        y_coords = np.linspace(self.minY + self.extentY, self.minY, self.nRow)
        heads_plot = np.ma.masked_where(heads_arr == 999.0, heads_arr)
        self.contours = self.ax.contour(
            x_coords, y_coords, heads_plot,
            levels=self.levels,
            alpha=0.5,
            zorder=zorder
        )

    def renderWellSafetyZone(self, zorder=3):
        """Plot well safety zone for main and helper wells.

        Args:
            self (object): The instance containing well data and plotting methods.
            zorder (int, optional): Drawing order for the safety zones. Defaults to 3.
        
        """
        self._draw_well_circle(self.wellCoords, self.wellRadius, self.wellQ, self.minQ, zorder)
        self._render_helper_wells(zorder)

    def _draw_well_circle(self, coords, radius, quantity, min_quantity, zorder=3):
        """Draw a well safety zone circle with outline and filled alpha.

        Args:
            self (object): The instance managing plotting and well data.
            coords (tuple): Coordinates of the well center.
            radius (float): Radius of the safety zone circle.
            quantity (float): Well quantity to determine color and alpha.
            min_quantity (float): Minimum quantity for alpha scaling.
            zorder (int, optional): Drawing order. Defaults to 3.
        
        """
        color = self.renderGetWellColor(quantity)
        center = self._circle_coords(coords)
        # B14: scale outline width with pumping rate
        lw = 1.0 + 4.0 * (abs(quantity) / py_max(abs(min_quantity), 1e-6))
        outline = self._create_outline_circle(center, radius, color, zorder, lw=lw)
        self.ax2.add_artist(outline)

        alpha = self.renderGetWellCircleAlpha(quantity, min_quantity)
        filled = self._create_filled_circle(center, radius, color, alpha, zorder)
        self.ax2.add_artist(filled)

    def _render_helper_wells(self, zorder=3):
        """Render all helper wells safety zones.

        Args:
            self (object): The instance containing helper wells data and plotting methods.
            zorder (int, optional): Drawing order for the safety zones. Defaults to 3.
        
        """
        valid_envtypes = [
            '4s-d', '4s-c', '4r-d', '4r-c', '5s-d', '5s-c', '5s-c-cost',
            '5r-d', '5r-c', '6s-d', '6s-c', '6r-d', '6r-c'
        ]
        if self.ENVTYPE not in valid_envtypes:
            return

        for i in range(self.nHelperWells):
            idx = i + 1
            coords = self.helperWells.get(f'wellCoords{idx}')
            quantity = self.helperWells.get(f'wellQ{idx}')
            if coords is not None and quantity is not None:
                self._draw_well_circle(coords, self.helperWellRadius, quantity, self.minQhelper, zorder)

    def renderTextOnCanvasPumpingRate(self, zorder=10):
        """Plot pumping rate on figure with curved text around wells.

        Args:
            self (object): The instance containing well data and rendering methods.
            zorder (int, optional): Drawing order for the text. Defaults to 10.
        
        """
        color = self.renderGetWellColor(self.wellQ)
        self.render_all_well_labels(color)

    def _format_label(self, value, unit='m³', exponent='d⁻¹', delimiter=';'):
        """
        Format label string by inserting delimiters between characters and appending units.

        Example:
            123 -> '1;2;3;   ;m³;   ;d⁻¹'

        Args:
            self (object): The instance calling this method.
            value (int or float): Numeric value to format.
            unit (str, optional): Unit string to append. Defaults to 'm³'.
            exponent (str, optional): Exponent string to append. Defaults to 'd⁻¹'.
            delimiter (str, optional): Delimiter to insert between characters. Defaults to ';'.

        Returns:
            str: Formatted label string with delimiters and units.
        
        """
        val_str = str(int(abs(value)))
        # Insert delimiter between characters
        delimited = delimiter.join(val_str)
        label = f"{delimited}{delimiter}   {delimiter}{unit}{delimiter}   {delimiter}{exponent}"
        return label

    def _render_main_well_label(self, color):
        """Render the main well label as curved text along the well circle.

        Args:
            self (object): Instance of the class.
            color (str or tuple): Color for the label text.
        
        """
        # Generate circle coordinates for the well
        x_circle, y_circle = self._generate_circle_coords(self.wellRadius)
        # Adjust coordinates to the well's actual position in the plot
        x = x_circle + self.wellCoords[0]
        y = y_circle + self.extentY - self.wellCoords[1]

        # Format the label for the well (e.g., its discharge)
        label = self._format_label(self.wellQ)

        # Add the curved text label to the plot on ax2
        self._add_curved_text(
            x, y, label,
            va='bottom',
            axes=self.ax2,
            delimiter=';',
            fontsize=8,
            color=color
        )

    def _render_helper_wells_labels(self):
        """Render labels for all helper wells as curved text.

        Only renders labels if the environment type supports helper wells.

        Args:
            self (object): Instance of the FloPyEnv class.
        
        """
        # List of environment types that include helper wells
        helper_envtypes = [
            '4s-d', '4s-c', '4r-d', '4r-c',
            '5s-d', '5s-c', '5s-c-cost', '5r-d', '5r-c',
            '6s-d', '6s-c', '6r-d', '6r-c'
        ]

        if self.ENVTYPE not in helper_envtypes:
            return

        for i in range(self.nHelperWells):
            # Get helper well coordinates and discharge
            c = self.helperWells[f'wellCoords{i + 1}']
            Q = self.helperWells[f'wellQ{i + 1}']

            # Determine color for the well label
            color = self.renderGetWellColor(Q)

            # Generate circle coordinates for the helper well
            x_circle, y_circle = self._generate_circle_coords(self.helperWellRadius)
            x = x_circle + c[0]
            y = y_circle + self.extentY - c[1]

            # Format label (no units or exponent for helper wells)
            label = self._format_label(Q, unit='', exponent='')

            # Add the curved text label to the plot
            self._add_curved_text(
                x, y, label,
                va='bottom',
                axes=self.ax2,
                delimiter=';',
                fontsize=5,
                color=color
            )

    def render_all_well_labels(self, main_color):
        """Render labels for the main well and all helper wells.

        Args:
            self (object): Instance of the FloPyEnv class.
            main_color (str or tuple): Color for the main well label.
        
        """
        self._render_main_well_label(main_color)
        self._render_helper_wells_labels()

    def render_all_well_labels(self, main_color):
        """Render labels for the main well and all helper wells.

        Args:
            self (object): Instance of the FloPyEnv class.
            main_color (str or tuple): Color for the main well label.
        
        """
        self._render_main_well_label(main_color)
        self._render_helper_wells_labels()

    def renderGetWellColor(self, Q):
        """Return a color representing the well discharge magnitude and sign.

        Args:
            self (object): Instance of the class.
            Q (float): Well discharge (pumping or injection rate).

        Returns:
            str: Color code or name for the well.
        
        """
        # Define color map for positive and negative discharges
        # Positive Q (injection) could be blue shades, negative Q (pumping) red shades
        if Q > 0:
            # Injection well: shades of blue
            return 'blue'
        elif Q < 0:
            # Pumping well: shades of red
            return 'red'
        else:
            # No flow or zero discharge: neutral color
            return 'gray'

    def renderGetWellCircleAlpha(self, Q, maxQ):
        """Return transparency level representing pumping or injection magnitude.

        The alpha value is scaled linearly from 0 to alphaMax (0.9) based on the
        absolute value of Q relative to maxQ. If maxQ is zero, returns 0.

        Args:
            self (object): Instance of the class.
            Q (float): Discharge (pumping or injection rate) of the well.
            maxQ (float): Maximum absolute discharge among all wells.

        Returns:
            float: Alpha value (0 to alphaMax) for the well circle.
        
        """
        alphaMax = 0.9
        if maxQ == 0:
            return 0.0
        return abs(Q) / abs(maxQ) * alphaMax

    def renderTextOnCanvasGameOutcome(self, zorder=10):
        """Plot the final game outcome text on the figure.

        This method checks if the episode is done. If so, it retrieves the game
        result and renders the corresponding text on the canvas.

        Args:
            self (object): Instance of the FloPyEnv class.
            zorder (int, optional): Z-order for the rendered text. Defaults to 10.
        
        """
        if not self.done:
            return
        game_result = self._get_game_result()
        self._render_game_result_text(game_result, zorder)

    def _render_game_result_text(self, text: str, zorder=10):
        """Render the game result text on the canvas.

        Args:
            self (object): The instance of the class.
            text (str): The game result text to display.
            zorder (int, optional): Drawing order for the text. Defaults to 10.
        
        """
        self.text = self.ax2.text(
            1.25, 65., text,
            fontsize=500,
            color='red',
            zorder=zorder,
            alpha=0.25,
            bbox=dict(facecolor='none', edgecolor='none', pad=0.0)
        )
        self.textSpanAcrossAxis(
            self.text, 100., 80., fig=self.fig, ax=self.ax2
        )

    def renderTextOnCanvasTimeAndScore(self, zorder=10):
        """Plot the current score and time on the figure.

        Args:
            self (object): The instance of the class.
            zorder (int, optional): Drawing order for the text. Defaults to 10.
        
        """
        score_text = self.format_score()
        time_text = self.format_time()
        display_text = f"{score_text}\ntime: {time_text}"
        self.ax2.text(5, 92, display_text, fontsize=12, zorder=zorder)

    def renderParticle(self, zorder=6):
        """Plot particle at current state.

        Args:
            self (object): The instance of the class.
            zorder (int, optional): Drawing order for the particle. Defaults to 6.
        
        """
        x, y = self._get_particle_coords()
        self._plot_particle(x, y, zorder)

    def _plot_particle(self, x, y, zorder):
        """Plot particle at (x, y) with given zorder.

        Args:
            self (object): The instance of the class.
            x (float): X coordinate of the particle.
            y (float): Y coordinate of the particle.
            zorder (int): Drawing order for the particle.
        
        """
        # B15: the initial spawn marker (timeStep==0) recedes visually
        # (thin + translucent) so the live particle + trajectory dominate.
        if self.timeStep == 0:
            linewidth = 1.5
            alpha = 0.35
        else:
            linewidth = 2
            alpha = 1.0
        self.ax2.scatter(x, y, lw=linewidth, c='red', zorder=zorder, alpha=alpha)

    def renderParticleTrajectory(self, zorder=6):
        """Plot particle trajectory up to the current state.

        Args:
            self (object): The instance of the class.
            zorder (int, optional): Drawing order for the trajectory. Defaults to 6.
        
        """
        if self.timeStep <= 0:
            return
        total, lengths = self._count_trajectory_points()
        colors = self._generate_fade_colors(total)
        self._plot_trajectories(lengths, colors, zorder)

    def _plot_trajectories(self, lengths, colors, zorder):
        """Plot each trajectory segment with corresponding fade color.

        Args:
            self (object): The instance of the class.
            lengths (list): Lengths of each trajectory segment.
            colors (np.ndarray): RGBA colors for each point.
            zorder (int): Drawing order for the trajectories.
        
        """
        idx = 0
        for i, length in enumerate(lengths):
            color = colors[idx + length - 1]
            x_raw = np.asarray(self.trajectories['x'][i], dtype=np.float64)
            y_raw = np.asarray(self.trajectories['y'][i], dtype=np.float64)
            if len(x_raw) >= 3:
                # Cumulative arc length as parameter (non-uniform spacing)
                dx = np.diff(x_raw)
                dy = np.diff(y_raw)
                seg = np.sqrt(dx**2 + dy**2)
                s_orig = np.concatenate([[0.0], np.cumsum(seg)])
                if s_orig[-1] < 1e-10:
                    # Zero-length trajectory (well didn't move)
                    xs, ys = x_raw, y_raw
                else:
                    # Deduplicate points to ensure strictly increasing s_orig
                    keep = np.concatenate([[True], np.diff(s_orig) > 1e-12])
                    x_dedup = x_raw[keep]
                    y_dedup = y_raw[keep]
                    s_dedup = s_orig[keep]
                    if len(s_dedup) >= 3:
                        s_new = np.linspace(0.0, s_dedup[-1], len(s_dedup) * 10)
                        from scipy.interpolate import PchipInterpolator
                        xs = PchipInterpolator(s_dedup, x_dedup)(s_new)
                        ys = PchipInterpolator(s_dedup, y_dedup)(s_new)
                    else:
                        xs = np.linspace(x_dedup[0], x_dedup[-1], 20)
                        ys = np.linspace(y_dedup[0], y_dedup[-1], 20)
            elif len(x_raw) == 2:
                # Too few points for spline — linear is fine
                xs = np.linspace(x_raw[0], x_raw[1], 20)
                ys = np.linspace(y_raw[0], y_raw[1], 20)
            else:
                xs, ys = x_raw, y_raw
            self.ax2.plot(xs, ys, lw=2, c=color, zorder=zorder)
            idx += length

    def renderRemoveAxesTicks(self):
        """Remove axes ticks from all relevant figure axes.

        Args:
            self (object): The instance of the class.
        
        """
        for ax in (self.ax, self.ax2):
            ax.set_xticks([])
            ax.set_yticks([])

        envtypes_with_ax3 = {
            '1s-d', '1s-c', '1r-d', '1r-c',
            '3s-d', '3s-c', '3r-d', '3r-c',
            '4s-d', '4s-c', '4r-d', '4r-c',
            '5s-d', '5s-c', '5s-c-cost', '5r-d', '5r-c',
            '6s-d', '6s-c', '6r-d', '6r-c'
        }
        if self.ENVTYPE in envtypes_with_ax3:
            self.ax3.set_xticks([])
            self.ax3.set_yticks([])

    def renderSetAxesLimits(self):
        """Set limits of axes from the extents of the environment domain.

        Args:
            self (object): The instance of the class.
        
        """
        for ax in (self.ax, self.ax2, self.ax3):
            ax.set_xlim(self.minX, self.minX + self.extentX)
            ax.set_ylim(self.minY, self.minY + self.extentY)

    def _get_lr_labels(self):
        """Return left and right axis labels.

        Args:
            self (object): The instance of the class.

        Returns:
            tuple: (left_label, right_label)
        
        """
        return (f"Start:   {self.headSpecWest:.2f} m",
                f"Destination:   {self.headSpecEast:.2f} m")

    def _get_tb_labels(self):
        """Return top and bottom axis labels based on ENVTYPE.

        Args:
            self (object): The instance of the class.

        Returns:
            tuple: (top_label, bottom_label)
        
        """
        env = self.ENVTYPE

        group1 = {'1s-d', '1s-c', '1r-d', '1r-c'}
        group2 = {'2s-d', '2s-c', '2r-d', '2r-c'}
        group3 = {
            '3s-d', '3s-c', '3r-d', '3r-c', '4s-d', '4s-c', '4r-d', '4r-c',
            '5s-d', '5s-c', '5s-c-cost', '5r-d', '5r-c',
            '6s-d', '6s-c', '6r-d', '6r-c'
        }

        if env in group1:
            top = f"{getattr(self, 'actionValueNorth', 0):.2f} m"
            bottom = f"{getattr(self, 'actionValueSouth', 0):.2f} m"
        elif env in group2:
            top = ''
            bottom = f"{getattr(self, 'actionValue', 0):.2f} m"
        elif env in group3:
            top = f"{getattr(self, 'headSpecNorth', 0):.2f} m"
            bottom = f"{getattr(self, 'headSpecSouth', 0):.2f} m"
        else:
            top = bottom = ''

        return top, bottom

    def _get_text_labels(self):
        """Return all axis labels: left, right, top, bottom.

        Args:
            self (object): The instance of the class.

        Returns:
            tuple: (left, right, top, bottom) axis labels as strings.
        
        """
        left, right = self._get_lr_labels()
        top, bottom = self._get_tb_labels()
        return left, right, top, bottom

    def renderAddAxesTextLabels(self):
        """Add labeling text to axes.

        Args:
            self (object): The instance of the class.
        
        """
        left, bottom = self.minX, self.minY
        width = abs(self.minX + self.extentX)
        height = abs(self.minY + self.extentY)
        y_center = bottom + height / 2
        x_center = left + width / 2

        text_left, text_right, text_top, text_bottom = self._get_text_labels()

        self._add_vertical_labels(text_left, text_right, y_center)
        self._add_horizontal_labels(text_top, text_bottom, x_center)

    def _add_vertical_labels(self, text_left, text_right, y_center):
        """Add vertical axis labels on left and right sides.

        Args:
            self (object): The instance of the class.
            text_left (str): Label for the left axis.
            text_right (str): Label for the right axis.
            y_center (float): Y-coordinate for vertical label placement.
        
        """
        left_x = self.minX + 2 * self.dCol
        right_x = self.extentX - 2 * self.dCol

        self.ax2.text(left_x, y_center, text_left,
                      ha='left', va='center', rotation='vertical',
                      zorder=10, fontsize=12)
        self.ax2.text(right_x, y_center, text_right,
                      ha='right', va='center', rotation='vertical',
                      zorder=10, fontsize=12)

    def _add_horizontal_labels(self, text_top, text_bottom, x_center):
        """Add horizontal axis labels on top and bottom.

        Args:
            self (object): The instance of the class.
            text_top (str): Label for the top axis.
            text_bottom (str): Label for the bottom axis.
            x_center (float): X-coordinate for horizontal label placement.
        
        """
        top_y = self.extentY - 2 * self.dRow
        bottom_y = self.minY + 2 * self.dRow

        self.ax2.text(x_center, top_y, text_top,
                      ha='center', va='top', rotation='horizontal',
                      zorder=10, fontsize=12)
        self.ax2.text(x_center, bottom_y, text_bottom,
                      ha='center', va='bottom', rotation='horizontal',
                      zorder=10, fontsize=12)

    def renderUserInterAction(self):
        """Enable user control of the environment.

        Connects key press events and waits for user input, adapting behavior
        depending on whether running in an IPython notebook or standard Python.

        Args:
            self (object): The instance of the class.
        
        """
        if self.timeStep == 0:
            self.flagFromIPythonNotebook = 'ipykernel' in modules
        if not getattr(self, '_key_press_connected', False):
            self.fig.canvas.mpl_connect('key_press_event', self.captureKeyPress)
            self._key_press_connected = True
        show(block=False)
        # Draw the current frame BEFORE waiting so the user sees it during the wait.
        # Without this the canvas buffer still holds the previous (stale) frame.
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        waitforbuttonpress(timeout=self.MANUALCONTROLTIME)

    def renderSavePlot(self, dpi=120):
        """Save plot of the currently rendered timestep.

        Args:
            self (object): The instance of the class.
            dpi (int, optional): Dots per inch for saving. Defaults to 120.
        
        """
        self._ensure_plot_dirs()
        plotfile = self._get_plot_filepath()
        original_size = self.fig.get_size_inches()
        self._prepare_figure_for_saving()

        imarray = self.figToArray(self.fig)
        self.plotArrays.append(imarray)

        self.fig.set_size_inches(original_size)
        if self.SAVEPLOT:
            imsave(plotfile, imarray)

    def _ensure_plot_dirs(self):
        """Ensure the directories for saving plots exist.

        Args:
            self (object): The instance of the class.
        
        """
        if self.timeStep == 0:
            self.plotsfolderpth = join(self.wrkspc, 'runs')
            self.plotspth = join(self.plotsfolderpth, self.ANIMATIONFOLDER)
            makedirs(self.plotsfolderpth, exist_ok=True)
            makedirs(self.plotspth, exist_ok=True)

    def _get_plot_filepath(self):
        """Construct the filepath for the current plot image.

        Args:
            self (object): The instance of the class.

        Returns:
            str: Filepath for the current plot image.
        
        """
        step_str = str(self.timeStep).zfill(
            len(str(abs(self.NAGENTSTEPS))) + 1
        )
        filename = f"{self.MODELNAME}_{step_str}.png"
        return join(self.plotspth, filename)

    def _prepare_figure_for_saving(self):
        """Prepare the figure by hiding axes and margins.

        Args:
            self (object): The instance of the class.
        
        """
        ax = self.fig.gca()
        ax.set_axis_off()
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
        self.fig.tight_layout(pad=0)
        self.fig.set_size_inches(7, 7)

    def renderClearAxes(self):
        """Clear all axes after a timestep.

        Args:
            self (object): The instance of the class.
        
        """
        self.clear_axis(self.ax)
        self.clear_axis(self.ax2)

        envtypes_with_ax3 = {
            '1s-d', '1s-c', '1r-d', '1r-c',
            '3s-d', '3s-c', '3r-d', '3r-c',
            '4s-d', '4s-c', '4r-d', '4r-c',
            '5s-d', '5s-c', '5s-c-cost', '5r-d', '5r-c',
            '6s-d', '6s-c', '6r-d', '6r-c'
        }
        if self.ENVTYPE in envtypes_with_ax3:
            self.clear_axis(self.ax3)

        # Reset blit artists so next frame creates fresh ones
        if self._blit_enabled:
            self._blit_artists = {'particle': None, 'trajectory': [], 'score_text': None}

    def render_blit_init(self):
        """Initialize blitting by capturing the static background buffer."""
        self.fig.canvas.draw()
        self._blit_background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self._blit_artists = {
            'particle': None,
            'trajectory': [],
            'score_text': None,
        }

    def render_blit_frame(self):
        """Render a single frame using blitting."""
        if self._blit_background is None:
            self.render_blit_init()
        # Update dynamic artists on top of the already-drawn environment
        self._blit_update_particle()
        self._blit_update_trajectory()
        self._blit_update_score_text()
        # B3: update action bar + reward bar
        if getattr(self, '_action_bar_enabled', True):
            self._blit_update_action_bar()
        # Full canvas draw since the head array changes every timestep,
        # making a static-background blit approach inapplicable.
        self.fig.canvas.draw()
        # Refresh the cached background so next frame's restore is current
        self._blit_background = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def _blit_update_particle(self):
        """Update the particle artist for blitting mode."""
        try:
            x, y = self._get_particle_coords()
        except (IndexError, TypeError):
            return
        linewidth = 4 if self.timeStep == 0 else 2
        if self._blit_artists.get('particle') is None:
            self._blit_artists['particle'] = self.ax2.scatter(
                x, y, lw=linewidth, c='red', zorder=6
            )
        else:
            self._blit_artists['particle'].set_offsets(
                self.ax2.transData.transform([(x, y)])
            )

    def _smooth_segment(self, x_raw, y_raw, n_subdiv=10):
        """PCHIP-interpolate a trajectory segment for smooth rendering.

        Args:
            x_raw (array): Raw x-coordinates of the segment.
            y_raw (array): Raw y-coordinates of the segment.
            n_subdiv (int): Subdivision factor for interpolation.

        Returns:
            tuple: (xs, ys) smoothed arrays.
        """
        x_raw = np.asarray(x_raw, dtype=np.float64)
        y_raw = np.asarray(y_raw, dtype=np.float64)
        if len(x_raw) < 3:
            if len(x_raw) == 2:
                return (np.linspace(x_raw[0], x_raw[1], 20),
                        np.linspace(y_raw[0], y_raw[1], 20))
            return x_raw, y_raw
        dx = np.diff(x_raw)
        dy = np.diff(y_raw)
        seg = np.sqrt(dx**2 + dy**2)
        s_orig = np.concatenate([[0.0], np.cumsum(seg)])
        if s_orig[-1] < 1e-10:
            return x_raw, y_raw
        keep = np.concatenate([[True], np.diff(s_orig) > 1e-12])
        x_dedup = x_raw[keep]
        y_dedup = y_raw[keep]
        s_dedup = s_orig[keep]
        if len(s_dedup) >= 3:
            n_pts = len(s_dedup) * n_subdiv
            if n_pts < 20:
                n_pts = 20
            s_new = np.linspace(0.0, float(s_dedup[-1]), int(n_pts))
            if _Pchip is not None:
                try:
                    xs = _Pchip(s_dedup, x_dedup)(s_new)
                    ys = _Pchip(s_dedup, y_dedup)(s_new)
                except Exception:
                    xs = np.interp(s_new, s_dedup, x_dedup)
                    ys = np.interp(s_new, s_dedup, y_dedup)
            else:
                xs = np.interp(s_new, s_dedup, x_dedup)
                ys = np.interp(s_new, s_dedup, y_dedup)
        else:
            xs = np.linspace(x_dedup[0], x_dedup[-1], 20)
            ys = np.linspace(y_dedup[0], y_dedup[-1], 20)
        return xs, ys

    def _blit_update_trajectory(self):
        """Update the trajectory artists for blitting mode (PCHIP-smoothed)."""
        if self.timeStep <= 0:
            return
        for line in self._blit_artists.get('trajectory', []):
            line.remove()
        self._blit_artists['trajectory'] = []
        total, lengths = self._count_trajectory_points()
        colors = self._generate_fade_colors(total)
        idx = 0
        n_sub = getattr(self, 'SMOOTH_TRAJ_SUBDIV', 10)
        for i, length in enumerate(lengths):
            color = colors[idx + length - 1]
            x_raw = self.trajectories['x'][i]
            y_raw = self.trajectories['y'][i]
            xs, ys = self._smooth_segment(x_raw, y_raw, n_sub)
            line, = self.ax2.plot(xs, ys, lw=2, c=color, zorder=6)
            self._blit_artists['trajectory'].append(line)
            idx += length

    def render_particle_transition(self, n_frames=4, pause_sec=0.03):
        """Animate the particle from its previous position to the current one.

        Interpolates the particle dot along the straight-line path between
        the last stored position and the current position, rendering
        intermediate sub-frames for smooth visual motion.

        Uses blit for fast updates when available; falls back to a single
        canvas.draw() at the end for non-blit mode (avoids per-frame redraw).

        Args:
            n_frames (int): Number of sub-frames to interpolate.
            pause_sec (float): Pause duration per sub-frame in seconds.
        """
        if n_frames <= 1:
            return
        try:
            x_now, y_now = self._get_particle_coords()
        except (IndexError, TypeError):
            return
        prev = getattr(self, '_prevParticleCoords', None)
        if prev is None:
            self._prevParticleCoords = (x_now, y_now)
            return
        x_prev, y_prev = prev
        # Skip if no movement
        if abs(x_now - x_prev) < 1e-8 and abs(y_now - y_prev) < 1e-8:
            self._prevParticleCoords = (x_now, y_now)
            return

        use_blit = (self._blit_enabled and
                    self._blit_artists.get('particle') is not None)

        if use_blit:
            # Fast path: blit-based sub-frame animation
            particle = self._blit_artists['particle']
            dx = x_now - x_prev
            dy = y_now - y_prev
            for i in range(1, n_frames + 1):
                t = i / n_frames
                x_i = x_prev + t * dx
                y_i = y_prev + t * dy
                particle.set_offsets(
                    self.ax2.transData.transform([(x_i, y_i)])
                )
                self.fig.canvas.blit(self.fig.bbox)
                if pause_sec > 0:
                    sleep(pause_sec)
        else:
            # Slow path: single draw at final position (avoids artist leak)
            # Remove any stale transition artists
            for art in self._blit_artists.get('_transition_artists', []):
                try:
                    art.remove()
                except (NotImplementedError, Exception):
                    pass
            self._blit_artists['_transition_artists'] = []
            # Draw a single line showing the transition path
            art, = self.ax2.plot([x_prev, x_now], [y_prev, y_now],
                                 'r-', lw=1, alpha=0.5, zorder=5)
            dot, = self.ax2.plot([x_now], [y_now], 'ro', markersize=6,
                                 zorder=6, alpha=0.9)
            self._blit_artists['_transition_artists'] = [art, dot]
            self.fig.canvas.draw()

        # Final position
        self._prevParticleCoords = (x_now, y_now)

    def _blit_update_score_text(self):
        """Update the score/time text for blitting mode."""
        score_text = self.format_score()
        time_text = self.format_time()
        display_text = f"{score_text}\ntime: {time_text}"
        if self._blit_artists.get('score_text') is None:
            self._blit_artists['score_text'] = self.ax2.text(
                5, 92, display_text, fontsize=12, zorder=10
            )
        else:
            self._blit_artists['score_text'].set_text(display_text)


    # ------------------------------------------------------------------
    # B3: Action bar + Reward indicator
    # ------------------------------------------------------------------

    _ACTION_ICONS = {
        'up': '↑', 'down': '↓', 'left': '←', 'right': '→',
        'keep': '●', 'keepQ': '●', 'moreQ': '▲', 'lessQ': '▼',
    }

    def renderActionBar(self, zorder=11):
        """Draw a horizontal action bar at the top showing available actions.

        The currently-selected action is highlighted with a filled background.
        """
        actions = getattr(self, 'actionSpace', None)
        if not actions:
            return
        last_action = getattr(self, '_lastAction', None)
        if last_action is None:
            return
        n = len(actions)
        seg_width = 9.0
        bar_y = 96
        x_end = 97.0
        x_start = x_end - n * seg_width
        for i, act in enumerate(actions):
            x0 = x_start + i * seg_width
            is_current = (act == last_action)
            if is_current:
                fg, bg, alpha, weight = 'white', '#E53935', 0.95, 'bold'
            else:
                fg, bg, alpha, weight = '#C62828', '#FFCDD2', 0.7, 'normal'
            icon = self._ACTION_ICONS.get(act, act[0].upper())
            self.ax2.text(
                x0 + seg_width / 2, bar_y, icon,
                fontsize=11, ha='center', va='center', zorder=zorder,
                color=fg, fontweight=weight,
                bbox=dict(
                    facecolor=bg, edgecolor='#C62828',
                    alpha=alpha, pad=1.5, boxstyle='round'
                )
            )

    REWARD_MAX = 1000.0

    def renderRewardBar(self, zorder=11):
        """Draw a filled reward bar (0-1000 scale) at the top-right, below the action bar."""
        reward = getattr(self, 'rewardCurrent', 0.0) or 0.0
        frac = py_min(1.0, py_max(0.0, reward) / self.REWARD_MAX)
        n = len(getattr(self, 'actionSpace', None) or [0])
        seg_width = 9.0
        x_end = 97.0
        x_start = x_end - n * seg_width
        bar_y = 93
        bar_w = n * seg_width
        bar_h = 1.6
        self.ax2.add_patch(
            _mpatches.FancyBboxPatch(
                (x_start, bar_y - bar_h / 2), bar_w, bar_h,
                boxstyle='round,pad=0.2',
                facecolor='#FFCDD2', edgecolor='#C62828', alpha=0.7, zorder=zorder
            )
        )
        if frac > 0.005:
            self.ax2.add_patch(
                _mpatches.FancyBboxPatch(
                    (x_start, bar_y - bar_h / 2), bar_w * frac, bar_h,
                    boxstyle='round,pad=0.2',
                    facecolor='#E53935', edgecolor='none', alpha=0.9, zorder=zorder + 1
                )
            )
        self.ax2.text(
            x_start - 1.0, bar_y, f"R: {reward:+.0f}",
            fontsize=8, va='center', ha='right', color='#C62828', zorder=zorder
        )

    def _blit_update_action_bar(self):
        """Update action bar + reward bar for blit mode."""
        for art in getattr(self, '_action_bar_artists', []):
            try:
                art.remove()
            except Exception:
                pass
        self._action_bar_artists = []
        actions = getattr(self, 'actionSpace', None)
        if not actions:
            return
        last_action = getattr(self, '_lastAction', None)
        if last_action is None:
            return
        n = len(actions)
        seg_width = 9.0
        bar_y = 96
        x_end = 97.0
        x_start = x_end - n * seg_width
        for i, act in enumerate(actions):
            x0 = x_start + i * seg_width
            is_current = (act == last_action)
            if is_current:
                fg, bg, alpha, weight = 'white', '#E53935', 0.95, 'bold'
            else:
                fg, bg, alpha, weight = '#C62828', '#FFCDD2', 0.7, 'normal'
            icon = self._ACTION_ICONS.get(act, act[0].upper())
            txt = self.ax2.text(
                x0 + seg_width / 2, bar_y, icon,
                fontsize=11, ha='center', va='center', zorder=11,
                color=fg, fontweight=weight,
                bbox=dict(
                    facecolor=bg, edgecolor='#C62828',
                    alpha=alpha, pad=1.5, boxstyle='round'
                )
            )
            self._action_bar_artists.append(txt)
        reward = getattr(self, 'rewardCurrent', 0.0) or 0.0
        frac = py_min(1.0, py_max(0.0, reward) / 1000.0)
        bar_y2 = 93
        bar_w = n * seg_width
        bar_h = 1.6
        bg = self.ax2.add_patch(
            _mpatches.FancyBboxPatch(
                (x_start, bar_y2 - bar_h / 2), bar_w, bar_h,
                boxstyle='round,pad=0.2',
                facecolor='#FFCDD2', edgecolor='#C62828', alpha=0.7, zorder=11
            )
        )
        self._action_bar_artists.append(bg)
        if frac > 0.005:
            fill = self.ax2.add_patch(
                _mpatches.FancyBboxPatch(
                    (x_start, bar_y2 - bar_h / 2), bar_w * frac, bar_h,
                    boxstyle='round,pad=0.2',
                    facecolor='#E53935', edgecolor='none', alpha=0.9, zorder=12
                )
            )
            self._action_bar_artists.append(fill)
        label = self.ax2.text(
            x_start - 1.0, bar_y2, f"R: {reward:+.0f}",
            fontsize=8, va='center', ha='right', color='#C62828', zorder=11
        )
        self._action_bar_artists.append(label)

    def renderFPS(self, zorder=10):
        """Render FPS counter text in the upper-right corner."""
        import time as _time
        self._frame_times.append(_time.time())
        if len(self._frame_times) < 2:
            return
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed > 0:
            self._fps = (len(self._frame_times) - 1) / elapsed
        else:
            self._fps = 0.0
        fps_text = f"FPS: {self._fps:.1f}"
        if not hasattr(self, '_fps_artist') or self._fps_artist is None:
            self._fps_artist = self.ax2.text(
                95, 92, fps_text, fontsize=12,
                ha='right', va='top', zorder=zorder
            )
        else:
            self._fps_artist.set_text(fps_text)

    def writeGIFtodisk(self, pathGIF, ims, fps=2, optimizeSize=False):
        """Write a GIF to disk and optionally optimize its size.

        Args:
            self (object): The instance of the class.
            pathGIF (str): Path to save the GIF.
            ims (list): List of image arrays.
            fps (int, optional): Frames per second. Defaults to 2.
            optimizeSize (bool, optional): Whether to optimize GIF size. Defaults to False.
        
        """
        self._write_gif(pathGIF, ims, fps)
        if optimizeSize:
            self._optimize_gif(pathGIF)

    def _write_gif(self, pathGIF, ims, fps):
        """Write images to a GIF file.

        Args:
            self (object): The instance of the class.
            pathGIF (str): Path to save the GIF.
            ims (list): List of image arrays.
            fps (int): Frames per second.
        
        """
        with get_writer(pathGIF, mode='I', fps=fps) as writer:
            for image in ims:
                writer.append_data(image)

    def _optimize_gif(self, pathGIF):
        """Optimize GIF file size using pygifsicle if available.

        Args:
            self (object): The instance of the class.
            pathGIF (str): Path to the GIF file to optimize.
        
        """
        try:
            from pygifsicle import optimize as optimizeGIF
            optimizeGIF(pathGIF)
        except ImportError:
            print('Module pygifsicle not properly installed. '
                  'Returning uncompressed animation.')

    def _update_title(self):
        """Set the plot title with current step and reward.

        Args:
            self (object): The instance of the class containing plot attributes.

        """
        self.ax.cla()
        self.ax.set_title(
            f'step {self.timeStep}, reward {self.rewardCurrent:.2f}'
        )

    def _load_head_file(self):
        """Load the head file (.hds); silently ignore if loading fails.

        Returns:
            bf.HeadFile or None: HeadFile object if loaded successfully, else None.
        
        """
        try:
            fname = join(self.model_ws, f'{self.MODELNAME}.hds')
            heads = bf.HeadFile(fname)
            return heads
        except Exception:
            return None

    def _handle_image_array(self, cb, dpi=120):
        """Convert figure to image array and handle saving if needed.

        Args:
            self (object): The instance containing figure and plot settings.
            cb: The colorbar instance to remove after processing.
            dpi (int, optional): Resolution for saving images. Defaults to 120.

        Returns:
            numpy.ndarray: The RGB image array of the figure.
        
        """
        imarray = self.fig_to_rgb_array(self.fig)

        self._ensure_plot_dirs()
        plotfile = self._get_plot_filepath()
        self.plotArrays.append(imarray)

        if self.SAVEPLOT:
            imsave(plotfile, imarray, dpi=dpi)
            self._save_gif_if_needed()

        cb.remove()
        return imarray

    def _handle_display_or_return(self, cb, return_figure, dpi):
        """Show plot or return RGB array, handle saving if needed.

        Args:
            self (object): The instance controlling plot display and saving.
            cb: The colorbar instance to remove after processing.
            return_figure (bool): If True, return the RGB array instead of showing.
            dpi (int): Resolution for saving images.

        Returns:
            numpy.ndarray or None: RGB array if return_figure is True, else None.
        
        """
        if not return_figure:
            self._display_plot(cb)
            return None  # Explicitly return None for clarity
        else:
            return self._handle_image_array(cb, dpi)

    def _handle_display_mode(self):
        """Handle rendering when return_figure is False.

        Args:
            self (object): The instance managing interactive and display rendering.
        
        """
        if self.MANUALCONTROL:
            self.renderUserInterAction()
        elif self.RENDER:
            if self._blit_enabled:
                self.render_blit_frame()
            else:
                self.fig.canvas.draw()
            # B1: smooth particle transition between steps
            if getattr(self, 'SMOOTH_TRAJ_FRAMES', 1) > 1:
                self.render_particle_transition(
                    n_frames=self.SMOOTH_TRAJ_FRAMES,
                    pause_sec=0.03
                )
            self.renderFPS()
            show(block=False)
            pause(self.MANUALCONTROLTIME)
        self.renderClearAxes()

    def _detect_ipython(self):
        """Detect if running inside an IPython notebook environment.
        
        Args:
            self (object): The instance where the flag will be set.
        
        """
        self.flagFromIPythonNotebook = 'ipykernel' in modules

    def _setup_axes(self):
        """Set up the main axes and twin axes for the figure.

        Args:
            self (object): The instance containing the figure to set up axes on.
        
        """
        self.ax = self.fig.add_subplot(1, 1, 1, aspect='equal', adjustable='box')
        self.ax3 = self.ax.twinx()
        self.ax2 = self.ax3.twiny()

    def _circle_coords(self, coords):
        """Convert input coordinates to plot coordinates.

        Args:
            self (object): The instance containing extentY for coordinate transformation.
            coords (tuple): Original (x, y) coordinates.

        Returns:
            tuple: Transformed (x, y) coordinates for plotting.
        
        """
        x, y = coords[0], self.extentY - coords[1]
        return x, y

    def _create_outline_circle(self, center, radius, color, zorder, lw=1.0):
        """Create an outline circle patch.

        Args:
            self (object): The instance creating the circle patch.
            center (tuple): Coordinates of the circle center.
            radius (float): Radius of the circle.
            color: Color of the circle outline.
            zorder (int): Drawing order.
            lw (float): Line width, scaled by pumping rate.

        Returns:
            matplotlib.patches.Circle: A Circle patch object.
        
        """
        return Circle(
            center,
            radius,
            edgecolor=color,
            facecolor='none',
            fill=False,
            zorder=zorder,
            alpha=1.0,
            lw=lw
        )

    def _create_filled_circle(self, center, radius, color, alpha, zorder):
        """Create a filled circle patch with transparency.

        Args:
            self (object): The instance creating the circle patch.
            center (tuple): Coordinates of the circle center.
            radius (float): Radius of the circle.
            color: Fill color of the circle.
            alpha (float): Transparency level of the fill.
            zorder (int): Drawing order.

        Returns:
            matplotlib.patches.Circle: A filled Circle patch object.
        
        """
        return Circle(
            center,
            radius,
            edgecolor='none',
            facecolor=color,
            fill=True,
            zorder=zorder,
            alpha=alpha
        )

    def _generate_circle_coords(self, radius, num_points=500):
        """Generate x, y coordinates of a circle with given radius.

        Args:
            self (object): The instance calling this method.
            radius (float): Radius of the circle.
            num_points (int, optional): Number of points to generate. Defaults to 500.

        Returns:
            tuple: Arrays of x and y coordinates representing the circle.
        
        """
        theta = np.linspace(0, 2 * np.pi, num_points)
        x = -radius * np.cos(theta)
        y = radius * np.sin(theta)
        return x, y

    def _add_curved_text(self, x, y, text, va, axes, delimiter,
                         fontsize, color):
        """Create and add a CurvedText object to follow a curve.

        Args:
            self (object): Object instance.
            x (np.ndarray): X coordinates of the curve.
            y (np.ndarray): Y coordinates of the curve.
            text (str): Text to display along the curve.
            va (str): Vertical alignment.
            axes (matplotlib.axes.Axes): Axes to add the text to.
            delimiter (str): Delimiter to split text into characters.
            fontsize (float): Font size for the text.
            color (str): Color of the text.
        
        """
        class CurvedText(mtext.Text):
            """A text object that follows an arbitrary curve."""

            def __init__(self, x, y, text, axes, delimiter, **kwargs):
                """Initialize CurvedText with characters positioned along a curve.

                Args:
                    self (object): Instance of CurvedText.
                    x (np.ndarray): X coordinates of the curve.
                    y (np.ndarray): Y coordinates of the curve.
                    text (str): Text to display along the curve.
                    axes (matplotlib.axes.Axes): Axes to add text artists to.
                    delimiter (str): Delimiter to split text into characters.
                    **kwargs: Additional keyword arguments for text properties.
                
                """
                super().__init__(x[0], y[0], ' ', **kwargs)
                axes.add_artist(self)
                self.axes = axes
                self.__x = x
                self.__y = y
                self.delimiter = delimiter
                self.__Characters = []
                for c in text.split(delimiter):
                    char = 'a' if c == ' ' else c
                    alpha = 0.0 if c == ' ' else 1.0
                    t = mtext.Text(0, 0, char, alpha=alpha, **kwargs)
                    self.__Characters.append((c, t))
                    axes.add_artist(t)

            def set_zorder(self, zorder):
                """Set the z-order for the main object and its character texts.

                Args:
                    self (object): Instance of the class.
                    zorder (int): Base drawing order for the main object.
                
                """
                super().set_zorder(zorder)
                for _, text in self.__Characters:
                    text.set_zorder(zorder + 1)

            def draw(self, renderer, *args, **kwargs):
                """Draw the object by updating character positions along the curve.

                Args:
                    self (object): Instance of the class.
                    renderer (RendererBase): Matplotlib renderer instance.
                    *args: Additional positional arguments.
                    **kwargs: Additional keyword arguments.
                
                """
                self.update_positions(renderer)

            def update_positions(self, renderer):
                """Update character positions and orientations along the curve.

                Args:
                    self (object): Instance of the class.
                    renderer (RendererBase): Matplotlib renderer instance.
                
                """
                aspect = self._compute_aspect_ratio()
                x_fig, y_fig = self._get_curve_figure_coords()
                cum_lengths, seg_angles, seg_degs = self._compute_curve_metrics(
                    x_fig, y_fig
                )
                rel_pos = 10
                offset_dist = 0.6
                extra_space = 2
                for char, txt in self.__Characters:
                    rel_pos = self._process_character(
                        txt, renderer, rel_pos, cum_lengths, seg_angles,
                        seg_degs, aspect, offset_dist, extra_space
                    )

            def _compute_aspect_ratio(self):
                """Compute the axes aspect ratio for coordinate transformation.

                Args:
                    self (object): Instance of the class.

                Returns:
                    float: Aspect ratio for scaling between data and figure coordinates.
                
                """
                xlim = self.axes.get_xlim()
                ylim = self.axes.get_ylim()
                fig_w, fig_h = self.axes.get_figure().get_size_inches()
                _, _, w, h = self.axes.get_position().bounds
                return ((fig_w * w) / (fig_h * h)) * (
                    (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
                )

            def _get_curve_figure_coords(self):
                """Transform curve data coordinates to figure coordinates.

                Args:
                    self (object): Instance of the class.

                Returns:
                    tuple: Arrays of x and y coordinates in figure space.
                
                """
                coords = list(zip(self.__x, self.__y))
                x_fig, y_fig = zip(*self.axes.transData.transform(coords))
                return np.array(x_fig), np.array(y_fig)

            def _compute_curve_metrics(self, x_fig, y_fig):
                """Compute curve segment metrics for positioning text along a curve.

                Args:
                    self (object): Instance of the class.
                    x_fig (np.ndarray): X coordinates in figure space.
                    y_fig (np.ndarray): Y coordinates in figure space.

                Returns:
                    tuple:
                        cum_lengths (np.ndarray): Cumulative lengths along the curve.
                        seg_angles (np.ndarray): Segment angles in radians.
                        seg_degs (np.ndarray): Segment angles in degrees.
                
                """
                seg_dist = np.sqrt(np.diff(x_fig) ** 2 + np.diff(y_fig) ** 2)
                cum_lengths = np.insert(np.cumsum(seg_dist), 0, 0)
                seg_angles = np.arctan2(np.diff(y_fig), np.diff(x_fig))
                seg_degs = np.rad2deg(seg_angles)
                return cum_lengths, seg_angles, seg_degs

            def _advance_rel_pos(self, rel_pos, width):
                """Advance the relative position by the character width.

                Args:
                    self (object): Instance of the class.
                    rel_pos (float): Current relative position along the curve.
                    width (float): Width of the character.

                Returns:
                    float: Updated relative position.
                
                """
                return rel_pos + width

            def _process_character(
                self, txt, renderer, rel_pos, cum_lengths, seg_angles, seg_degs,
                aspect, offset_dist, extra_space
            ):
                """Position and orient a character along the curve.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object for the character.
                    renderer (RendererBase): Matplotlib renderer instance.
                    rel_pos (float): Current position along the curve.
                    cum_lengths (np.ndarray): Cumulative lengths along the curve.
                    seg_angles (np.ndarray): Segment angles in radians.
                    seg_degs (np.ndarray): Segment angles in degrees.
                    aspect (float): Aspect ratio for scaling.
                    offset_dist (float): Offset distance from the curve.
                    extra_space (float): Extra spacing after the character.

                Returns:
                    float: Updated relative position for the next character.
                
                """
                self._reset_text_rotation_and_va(txt)
                width = self._get_text_width(txt, renderer)
                if self._should_hide_text(rel_pos, width, cum_lengths):
                    self._hide_text(txt)
                    return self._advance_rel_pos(rel_pos, width)
                self._show_text(txt)
                il, ir = self._find_segment_indices(cum_lengths, rel_pos, width)
                used = self._compute_used_length(cum_lengths, il, rel_pos)
                frac = self._compute_fraction(width, used, cum_lengths, il)
                x, y = self._interpolate_position(il, ir, frac)
                txt.set_va(self.get_va())
                bbox1, bbox2 = self._get_adjusted_bbox(txt, renderer)
                dr = self._compute_displacement(bbox1, bbox2)
                drp = self._rotate_displacement(dr, seg_angles[il], aspect)
                base_pos = self._compute_base_position(x, y, drp)
                normal = self._compute_normal(seg_angles[il], aspect)
                pos = self._apply_offset(base_pos, normal, offset_dist)
                self._set_text_properties(txt, pos, seg_degs[il])
                return self._update_rel_pos(rel_pos, width, used, extra_space)

            def _reset_text_rotation_and_va(self, txt):
                """Reset text rotation and vertical alignment to default.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object to reset.
                
                """
                txt.set_rotation(0)
                txt.set_va('center')

            def _get_text_width(self, txt, renderer):
                """Return the width of a text object in display units.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object.
                    renderer (RendererBase): Matplotlib renderer instance.

                Returns:
                    float: Width of the text in display units (pixels).
                
                """
                bbox = txt.get_window_extent(renderer=renderer)
                return bbox.width

            def _should_hide_text(self, rel_pos, width, cum_lengths):
                """Determine if the text should be hidden based on position.

                Args:
                    self (object): Instance of the class.
                    rel_pos (float): Current position along the curve.
                    width (float): Width of the character.
                    cum_lengths (np.ndarray): Cumulative lengths along the curve.

                Returns:
                    bool: True if the character should be hidden, False otherwise.
                
                """
                return rel_pos + width / 2 > cum_lengths[-1]

            def _hide_text(self, txt):
                """Hide the given text object by setting its alpha to zero.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object to hide.
                
                """
                txt.set_alpha(0.0)

            def _show_text(self, txt):
                """Show the given text object by setting its alpha to one.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object to show.
                
                """
                txt.set_alpha(1.0)

            def _find_segment_indices(self, cum_lengths, rel_pos, width):
                """Find segment indices for placing a character along the curve.

                Args:
                    self (object): Instance of the class.
                    cum_lengths (np.ndarray): Cumulative lengths along the curve.
                    rel_pos (float): Current position along the curve.
                    width (float): Width of the character.

                Returns:
                    tuple: Indices (il, ir) of the curve segment for the character.
                
                """
                center_pos = rel_pos + width / 2
                il = np.where(center_pos >= cum_lengths)[0][-1]
                ir = np.where(center_pos <= cum_lengths)[0][0]
                if ir == il:
                    ir += 1
                return il, ir

            def _compute_used_length(self, cum_lengths, il, rel_pos):
                """Compute the length already used along the curve for character placement.

                Args:
                    self (object): Instance of the class.
                    cum_lengths (np.ndarray): Cumulative lengths along the curve.
                    il (int): Index of the left segment.
                    rel_pos (float): Current position along the curve.

                Returns:
                    float: Length already used along the curve from rel_pos to segment il.
                
                """
                return cum_lengths[il] - rel_pos

            def _compute_fraction(self, width, used, cum_lengths, il):
                """Compute the fractional position of a character within a curve segment.

                Args:
                    self (object): Instance of the class.
                    width (float): Width of the character.
                    used (float): Length already used along the curve.
                    cum_lengths (np.ndarray): Cumulative lengths along the curve.
                    il (int): Index of the left segment.

                Returns:
                    float: Fractional position within the segment for character placement.
                
                """
                seg_len = cum_lengths[il + 1] - cum_lengths[il]
                return (width / 2 - used) / seg_len

            def _interpolate_position(self, il, ir, frac):
                """Interpolate the (x, y) position for a character along the curve.

                Args:
                    self (object): Instance of the class.
                    il (int): Index of the left segment.
                    ir (int): Index of the right segment.
                    frac (float): Fractional distance between il and ir.

                Returns:
                    tuple: Interpolated (x, y) coordinates.
                
                """
                x = self.__x[il] + frac * (self.__x[ir] - self.__x[il])
                y = self.__y[il] + frac * (self.__y[ir] - self.__y[il])
                return x, y

            def _get_adjusted_bbox(self, txt, renderer):
                """Get the bounding boxes of a text object before and after alignment.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object.
                    renderer (RendererBase): Matplotlib renderer instance.

                Returns:
                    tuple: Bounding boxes (bbox1, bbox2) before and after vertical alignment.
                
                """
                bbox1 = txt.get_window_extent(renderer=renderer)
                txt.set_va(self.get_va())
                bbox2 = txt.get_window_extent(renderer=renderer)
                return bbox1, bbox2

            def _compute_displacement(self, bbox1, bbox2):
                """Compute the displacement vector between two bounding boxes in data coords.

                Args:
                    self (object): Instance of the class.
                    bbox1 (Bbox): First bounding box (before alignment).
                    bbox2 (Bbox): Second bounding box (after alignment).

                Returns:
                    np.ndarray: Displacement vector from bbox1 to bbox2 in data coordinates.
                
                """
                pts1 = bbox1.get_points()
                pts2 = bbox2.get_points()
                pts1_data = self.axes.transData.inverted().transform(pts1)
                pts2_data = self.axes.transData.inverted().transform(pts2)
                return pts2_data[0] - pts1_data[0]

            def _rotate_displacement(self, dr, rad, aspect):
                """Rotate a displacement vector by a given angle and aspect ratio.

                Args:
                    self (object): Instance of the class.
                    dr (np.ndarray): Displacement vector to rotate.
                    rad (float): Rotation angle in radians.
                    aspect (float): Aspect ratio for scaling.

                Returns:
                    np.ndarray: Rotated displacement vector.
                
                """
                rot_mat = self._rotation_matrix(rad, aspect)
                return np.dot(dr, rot_mat)

            def _compute_base_position(self, x, y, drp):
                """Compute the base position for a character along the curve.

                Args:
                    self (object): Instance of the class.
                    x (float): X coordinate along the curve.
                    y (float): Y coordinate along the curve.
                    drp (np.ndarray): Displacement vector to adjust the base position.

                Returns:
                    np.ndarray: Adjusted (x, y) position as a NumPy array.
                
                """
                return np.array([x, y]) + drp

            def _compute_normal(self, rad, aspect):
                """Compute the normal vector at a point on the curve, accounting for aspect.

                Args:
                    self (object): Instance of the class.
                    rad (float): Angle (in radians) of the curve segment.
                    aspect (float): Aspect ratio for scaling the y-component.

                Returns:
                    np.ndarray: Normalized normal vector (2D) at the given angle.
                
                """
                normal = np.array([-np.sin(rad), np.cos(rad) * aspect])
                return normal / np.linalg.norm(normal)

            def _apply_offset(self, base_pos, normal, offset_dist):
                """Apply an offset to a base position along the normal vector.

                Args:
                    self (object): Instance of the class.
                    base_pos (np.ndarray): Base (x, y) position along the curve.
                    normal (np.ndarray): Normalized normal vector at the position.
                    offset_dist (float): Distance to offset from the base position.

                Returns:
                    np.ndarray: Offset (x, y) position as a NumPy array.
                
                """
                return base_pos + offset_dist * normal

            def _set_text_properties(self, txt, pos, deg):
                """Set the position, rotation, and alignment of a text object.

                Args:
                    self (object): Instance of the class.
                    txt (Text): Matplotlib text object to modify.
                    pos (tuple or np.ndarray): (x, y) position for the text.
                    deg (float): Rotation angle in degrees.

                """
                txt.set_position(pos)
                txt.set_rotation(deg)
                txt.set_va('center')
                txt.set_ha('center')

            def _update_rel_pos(self, rel_pos, width, used, extra_space):
                """Update the relative position for the next character along the curve.

                Args:
                    self (object): Instance of the class.
                    rel_pos (float): Current relative position along the curve.
                    width (float): Width of the current character.
                    used (float): Length already used along the curve for this character.
                    extra_space (float): Additional space to add after the character.

                Returns:
                    float: Updated relative position for placing the next character.
                
                """
                return rel_pos + width - used + extra_space

            def _rotation_matrix(self, rad, aspect):
                """Return a 2D rotation matrix with aspect ratio correction.

                Args:
                    self (object): Instance of the class.
                    rad (float): Rotation angle in radians.
                    aspect (float): Aspect ratio (y/x scaling correction).

                Returns:
                    np.ndarray: 2x2 rotation matrix for the given angle and aspect.
                
                """
                return np.array([
                    [np.cos(rad), np.sin(rad) * aspect],
                    [-np.sin(rad) / aspect, np.cos(rad)]
                ])

        CurvedText(
            x=x, y=y, text=text, va=va, axes=axes,
            delimiter=delimiter, fontsize=fontsize, color=color
        )

    def _get_game_result(self) -> str:
        """Return the game outcome string.

        Args:
            self (object): The instance of the class.

        Returns:
            str: 'Success' if the game was successful, otherwise 'Failure'.
        
        """
        return 'Success' if self.success else 'Failure'

    def textSpanAcrossAxis(self, text, width, height, fig=None, ax=None):
        """
        Auto-decrease and re-expand the fontsize of a text object to match the axis extent.

        Args:
            text (matplotlib.text.Text): Text object to resize.
            width (float): Allowed width in data coordinates.
            height (float): Allowed height in data coordinates.
            fig (matplotlib.figure.Figure): Figure containing the text.
            ax (matplotlib.axes.Axes): Axes containing the text.
        
        """
        size = fig.get_size_inches()
        whratio = size[0] / size[1]

        # 0.98 as a security to avoid buggy overlapses
        self._decrease_font_until_fit(text, 0.98*width, 0.98*height, fig, ax, whratio)
        self._increase_font_until_fit(text, 0.98*width, 0.98*height, fig, ax, whratio)

    def _fits_within_bounds(self, bbox, width, height, whratio):
        """Check if a bounding box fits within given width and height constraints.

        Args:
            self (object): The instance of the class.
            bbox (Bbox): Bounding box to check.
            width (float): Maximum allowed width.
            height (float): Maximum allowed height.
            whratio (float): Width-to-height aspect ratio correction.

        Returns:
            bool: True if bbox fits within the constraints, False otherwise.
        
        """
        fits_w = bbox.width * whratio < width if width else True
        fits_h = bbox.height / whratio < height if height else True
        return fits_w and fits_h

    def _decrease_font_until_fit(self, text, width, height, fig, ax, whratio,
                                dFontDecrease=1.):
        """Decrease font size until text fits within specified bounds.

        Args:
            self (object): The instance of the class.
            text (Text): Matplotlib text object to resize.
            width (float): Maximum allowed width.
            height (float): Maximum allowed height.
            fig (Figure): Matplotlib figure.
            ax (Axes): Matplotlib axes.
            whratio (float): Width-to-height aspect ratio correction.
            dFontDecrease (float, optional): Font size decrement step.
                Defaults to 1.
        
        """
        renderer = getattr(fig.canvas, 'renderer', None)
        if renderer is None:
            # Agg/headless backends: no renderer until draw; try to create one
            try:
                fig.canvas.draw()
            except Exception:
                pass
            renderer = getattr(fig.canvas, 'renderer', None)
        if renderer is None:
            return  # Cannot measure text without a renderer; skip adjustment
        fontsize = float(text.get_fontsize())
        while fontsize > 1:
            text.draw(renderer)
            bbox = text.get_window_extent().transformed(ax.transData.inverted())
            if self._fits_within_bounds(bbox, width, height, whratio):
                break
            fontsize = py_max(fontsize - dFontDecrease, 1)
            text.set_fontsize(fontsize)

    def _increase_font_until_fit(self, text, width, height, fig, ax, whratio,
                                dFontIncrease=0.5):
        """Increase font size until text nearly fills the given bounds.

        Args:
            self (object): The instance of the class.
            text (Text): Matplotlib text object to resize.
            width (float): Maximum allowed width.
            height (float): Maximum allowed height.
            fig (Figure): Matplotlib figure.
            ax (Axes): Matplotlib axes.
            whratio (float): Width-to-height aspect ratio correction.
            dFontIncrease (float, optional): Font size increment step.
                Defaults to 0.001.
        
        """
        renderer = getattr(fig.canvas, 'renderer', None)
        if renderer is None:
            try:
                fig.canvas.draw()
            except Exception:
                pass
            renderer = getattr(fig.canvas, 'renderer', None)
        if renderer is None:
            return
        max_iter = 500
        for _ in range(max_iter):
            text.draw(renderer)
            bbox = text.get_window_extent().transformed(ax.transData.inverted())
            if (bbox.width * whratio > width) or (bbox.height / whratio > height):
                break
            new_size = text.get_fontsize() + dFontIncrease
            text.set_fontsize(new_size)

    def format_time(self) -> str:
        """Return formatted time string in days.

        Args:
            self (object): The instance of the class.

        Returns:
            str: Time in days, formatted as '<days> d'.
        
        """
        time_days = self.timeStep * self.periodLength
        return f"{time_days:.0f} d"

    def _count_trajectory_points(self):
        """Count total points and lengths of each trajectory segment.

        Args:
            self (object): The instance of the class.

        Returns:
            tuple: (total_points, [lengths of each trajectory segment])
        
        """
        lengths = [len(xs) for xs in self.trajectories['x']]
        total = sum(lengths)
        return total, lengths

    def _generate_fade_colors(self, total_points):
        """Generate RGBA colors fading from alpha 0.1 to 1.0 in red.

        Args:
            self (object): The instance of the class.
            total_points (int): Total number of trajectory points.

        Returns:
            np.ndarray: Array of RGBA colors with increasing alpha.
        
        """
        alphas = np.linspace(0.1, 1.0, total_points)
        colors = np.zeros((total_points, 4))
        colors[:, 0] = 1.0  # Red channel
        colors[:, 3] = alphas  # Alpha channel
        return colors

    def figToArray(self, fig):
        """Convert Matplotlib figure to a NumPy array.

        Args:
            self (object): The instance of the class.
            fig (Figure): Matplotlib figure to convert.

        Returns:
            np.ndarray: Image array (height, width, 3) in uint8 RGB format.
        
        """
        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        image_array = frombuffer(
            fig.canvas.tostring_argb(), dtype=uint8
            # fig.canvas.tostring_rgb(), dtype=uint8
        ).reshape(height, width, 4)
        return image_array

    def clear_axis(self, axis):
        """Safely clear a matplotlib axis.

        Args:
            self (object): The instance of the class.
            axis (Axes): Matplotlib axis to clear.
        
        """
        try:
            axis.clear()
        except Exception:
            pass

    def captureKeyPress(self, event):
        """Capture key pressed through manual user interaction.

        Args:
            self (object): The instance of the class.
            event (Event): Matplotlib key press event.

        """
        self.keyPressed = event.key

    def _filterByTime(self, data):
        """Filter particle data by time within the period length.

        Args:
            data (pandas.DataFrame): Particle data including 'time' column.

        Returns:
            pandas.Series: Boolean mask of valid data within periodLength.

        Raises:
            ValueError: If no data points are within periodLength.

        """
        valid = data['time'] <= self.periodLength
        if not valid.any():
            raise ValueError("No particle data within periodLength.")
        return valid


    def _appendTrajectories(self, data, valid):
        """Append valid particle coordinates to trajectories.

        Args:
            data (pandas.DataFrame): Particle data.
            valid (pandas.Series): Boolean mask for valid data points.

        """
        for coord in 'xyz':
            self.trajectories[coord].append(data[coord][valid])
