import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

project = "FloPyArcade"
copyright = "2024-2026, Philipp Hoehn"
author = "Philipp Hoehn"
release = "0.8.3"
version = "0.8"

html_theme = "alabaster"
html_title = "FloPyArcade"
html_short_title = "FloPyArcade"
html_show_sphinx = False
html_copy_source = False

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autodoc_typehints = "description"
apoleon_google_docstring = True
napoleon_numpy_docstring = True

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

# ── Mock ONLY modules NOT installed in RTD ──────────────────────────
# RTD installs: sphinx, numpy, scipy, gymnasium, matplotlib, Pillow, numba
# We mock: tensorflow, flopy, ray, torch, cupy, onnx, plotly, h5py, pathos

class _MockClass:
    """A real class supporting subclassing, instantiation, and attr access."""
    def __init__(self, *args, **kwargs):
        pass
    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return _MockClass()
    def __call__(self, *args, **kwargs):
        return self

def _mock_module(name, **attrs):
    """Create a mock module in sys.modules with named class attributes."""
    mod = types.ModuleType(name)
    for attr_name, attr_val in attrs.items():
        setattr(mod, attr_name, attr_val)
    def _fallback(attr, _mod=mod):
        return _MockClass
    mod.__getattr__ = _fallback
    sys.modules[name] = mod
    return mod

# ─── TensorFlow (NOT in RTD) ───
tf = _mock_module("tensorflow", config=_mock_module("tensorflow.config"))
tf_keras = _mock_module("tensorflow.keras", Model=_MockClass, Sequential=_MockClass, backend=_MockClass)
tf_keras.initializers = _mock_module("tensorflow.keras.initializers",
    glorot_uniform=_MockClass, glorot_normal=_MockClass,
    random_uniform=_MockClass, random_normal=_MockClass)
tf_keras.layers = _mock_module("tensorflow.keras.layers",
    Activation=_MockClass, BatchNormalization=_MockClass,
    Conv2D=_MockClass, Dense=_MockClass, Dropout=_MockClass,
    Flatten=_MockClass, MaxPooling2D=_MockClass, Layer=_MockClass)
tf_keras.models = _mock_module("tensorflow.keras.models",
    Sequential=_MockClass, Model=_MockClass,
    clone_model=lambda *a, **kw: _MockClass(),
    load_model=lambda *a, **kw: _MockClass(),
    save_model=lambda *a, **kw: None,
    model_from_json=lambda *a, **kw: _MockClass())
tf_keras.optimizers = _mock_module("tensorflow.keras.optimizers", Adam=_MockClass)
tf_keras.random = _mock_module("tensorflow.keras.random", SeedGenerator=_MockClass)
tf_keras.backend = _mock_module("tensorflow.keras.backend", get_logger=lambda *a: None)
tf_compat = _mock_module("tensorflow.compat")
tf_compat.v1 = _mock_module("tensorflow.compat.v1",
    ConfigProto=_MockClass, Session=_MockClass, set_random_seed=lambda *a: None)
tf_compat.v1.keras = _mock_module("tensorflow.compat.v1.keras")
tf_compat.v1.keras.backend = _mock_module("tensorflow.compat.v1.keras.backend")

# ─── FloPy (NOT in RTD) ───
_flopy = _mock_module("flopy")
_flopy.modflow = _mock_module("flopy.modflow",
    Modflow=_MockClass, ModflowBas=_MockClass, ModflowDe4=_MockClass,
    ModflowDis=_MockClass, ModflowGmg=_MockClass, ModflowLpf=_MockClass,
    ModflowNwt=_MockClass, ModflowOc=_MockClass, ModflowPcg=_MockClass,
    ModflowPcgn=_MockClass, ModflowSms=_MockClass, ModflowWel=_MockClass)
_mf6 = _mock_module("flopy.mf6",
    MFSimulation=_MockClass, ModflowGwf=_MockClass,
    ModflowGwfchd=_MockClass, ModflowGwfdis=_MockClass,
    ModflowGwfic=_MockClass, ModflowGwfnpf=_MockClass,
    ModflowGwfoc=_MockClass, ModflowGwfrcha=_MockClass,
    ModflowGwfsto=_MockClass, ModflowIms=_MockClass, ModflowTdis=_MockClass,
    ModflowEms=_MockClass)
_mock_module("flopy.mf6.modflow", MFSimulation=_MockClass)
_mock_module("flopy.mf6.modflow.mfgwfwel", ModflowGwfwel=_MockClass)
_mock_module("flopy.mf6.utils")
_mock_module("flopy.mf6.utils.binarygrid_util", MfGrdFile=_MockClass)
_flopy.modpath = _mock_module("flopy.modpath",
    Modpath6=_MockClass, Modpath6Bas=_MockClass,
    Modpath7=_MockClass, Modpath7Bas=_MockClass)
_mock_module("flopy.modpath.mp7particledata")
_flopy.utils = _mock_module("flopy.utils", HeadFile=_MockClass, PathlineFile=_MockClass)
_mock_module("flopy.utils.binaryfile")
_flopy.plot = _mock_module("flopy.plot", PlotMapView=_MockClass)
_mock_module("modpath", Modpath6=_MockClass, Modpath6Bas=_MockClass)

# ─── Ray / Torch / others (NOT in RTD) ───
_ray = _mock_module("ray", init=lambda *a, **kw: None)
_ray.tune = _mock_module("ray.tune", register_env=lambda *a, **kw: None)
_ray.rllib = _mock_module("ray.rllib")
_ray.rllib.agents = _mock_module("ray.rllib.agents")
_ray.rllib.agents.dqn = _mock_module("ray.rllib.agents.dqn", ApexTrainer=_MockClass)
_mock_module("tune", register_env=lambda *a, **kw: None)
_mock_module("torch")
_mock_module("torch.nn")
_mock_module("cupy")
_mock_module("onnx")
_mock_module("onnxruntime")
_mock_module("plotly")
_mock_module("plotly.graph_objects")
_mock_module("h5py")
_mock_module("pathos")
_mock_module("pathos.multiprocessing")
_mock_module("flopyarcade_solvers", FloPyAgent=_MockClass)

exclude_patterns = ["_build"]
