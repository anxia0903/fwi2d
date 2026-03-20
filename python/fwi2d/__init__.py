"""
fwi2d — 2D Elastic Full Waveform Inversion (CUDA-accelerated)

This package wraps the fwi2d C++/CUDA library via pybind11.

Quick start
-----------
>>> import numpy as np
>>> import fwi2d
>>>
>>> cfg = fwi2d.FwiConfig()
>>> cfg.grid.nz = 187; cfg.grid.nx = 801; cfg.grid.pml = 20
>>> cfg.grid.dz = 15.0; cfg.grid.dx = 15.0
>>> cfg.grid.compute()
>>> cfg.itmax = 3000; cfg.dt = 1e-3
>>> cfg.multiscale = True
>>>
>>> sources = fwi2d.SourceArray()
>>> sources.ix = list(range(20, 800, 25))
>>> sources.iz = [25] * len(sources.ix)
>>>
>>> model = fwi2d.ElasticModel.load(
...     "input/ini_vp_cut.dat",
...     "input/ini_vs_cut.dat",
...     "input/ini_rho_cut.dat",
...     cfg.grid)
>>> model.compute_lame()
>>> model.extend_pml_halos()
>>>
>>> engine = fwi2d.FwiEngine(cfg)
>>> engine.run_inversion(model, sources)   # GIL released during CUDA
>>>
>>> vp_result = np.array(model.vp)        # zero-copy numpy view
>>> np.save("result_vp.npy", vp_result)
"""

# Import the compiled extension module.  The .so is placed next to this file
# by CMake (OUTPUT_NAME "fwi2d").
from fwi2d import (          # noqa: F401  (re-export all public symbols)
    FwiConfig,
    GridParams,
    ElasticModel,
    SourceArray,
    FwiEngine,
    Gradient,
)

__all__ = [
    "FwiConfig",
    "GridParams",
    "ElasticModel",
    "SourceArray",
    "FwiEngine",
    "Gradient",
]
