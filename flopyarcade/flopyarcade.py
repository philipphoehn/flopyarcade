#!/usr/bin/python3
# -*- coding: utf-8 -*-

# FloPy Arcade
# provides: simulated groundwater flow environments to test reinforcement learning algorithms
# author: Philipp Hoehn
# philipp.hoehn@yahoo.com


# imports for environments

# shared imports (single source of truth: _core.py)
from ._core import *  # noqa: F403

# TensorFlow/Keras (optional, for DQN/agent functionality)
# https://stackoverflow.com/questions/40426502/is-there-a-way-to-suppress-the-messages-tensorflow-prints
getLogger('tensorflow').setLevel(FATAL)
from tensorflow.keras.initializers import glorot_uniform, glorot_normal, random_uniform, random_normal
from tensorflow.keras.layers import Activation, BatchNormalization, Conv2D, Dense
from tensorflow.keras.layers import Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import clone_model, load_model, model_from_json
from tensorflow.keras.models import save_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.random import SeedGenerator
from tensorflow.compat.v1 import ConfigProto, set_random_seed
from tensorflow.compat.v1 import Session as TFSession
from tensorflow.keras import backend as K
# from tensorflow.compat.v1.keras import backend as K
from tensorflow.keras.models import load_model as TFload_model
# https://github.com/keras-team/keras/issues/9964


from .env_base import EnvBaseMixin
from .actions import ActionsMixin
from .observations import ObservationsMixin
from .reward import RewardMixin
from .modflow_runner import ModflowMixin
from .modpath_runner import ModpathMixin
from .mf6_prt_runner import MF6PRTMixin
from .render import RenderMixin
from .numba_solver import NumbaSolverMixin
from .direct_solver import DirectSolverMixin


class FloPyEnv(EnvBaseMixin, ActionsMixin, ObservationsMixin,
                RewardMixin, ModflowMixin, MF6PRTMixin, ModpathMixin,
                NumbaSolverMixin, DirectSolverMixin,
                RenderMixin, gym.Env):
    """FloPyEnv - composed from mixin modules."""

    # dispatch maps for setActionValue (O(1) dict lookup vs 8-way if/elif)
    _ACTION_SINGLE = {
        '1s-d': 'update_action_1d',
        '1r-d': 'update_action_1d',
        '1s-c': 'update_action_1c',
        '1r-c': 'update_action_1c',
        '2s-d': 'update_action_2d',
        '2r-d': 'update_action_2d',
        '2s-c': 'update_action_2c',
        '2r-c': 'update_action_2c',
        '3s-d': 'update_action_3d',
        '3r-d': 'update_action_3d',
        '3s-c': 'update_action_3c',
        '3r-c': 'update_action_3c',
    }
    _MULTI_C = frozenset(('4s-c', '4r-c', '5s-c', '5s-c-cost', '5r-c', '6s-c', '6r-c'))

    # necessary to render with rllib
    # https://discourse.aicrowd.com/t/how-to-save-rollout-video-render/3246/9
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_obs_hasher', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._obs_hasher = None


__all__ = ['FloPyEnv', 'FloPyArcade', 'FloPyAgent']
