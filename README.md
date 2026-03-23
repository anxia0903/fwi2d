# fwi2d

**2D Elastic Full Waveform Inversion — CUDA-accelerated**

This repository is a **clean refactor of an earlier monolithic CUDA implementation**
([original code](https://github.com/anxia0903/FWI)).  The original ~3000-line single
`.cu` file mixed CUDA kernels, filter routines, I/O helpers, and the inversion loop
into one translation unit with global-scope arrays and hard-coded parameters.
`fwi2d` restructures that code into a proper C++17/CUDA library with clear module
boundaries, a CMake build system, a Python (pybind11) interface, and a test suite,
while preserving all physical algorithms exactly.

---

## Features

- **4th-order FDTD** elastic wave propagation with **CPML** absorbing boundaries
- **Multiscale FWI** — sequential low-pass filtering of source wavelet and observed data (6 frequency bands by default)
- **Border-strip wavefield reconstruction** — stores only thin boundary strips (not full snapshots) to reconstruct the forward wavefield during adjoint propagation, dramatically reducing memory usage
- **Conjugate gradient** model update with backtracking line search
- **Gradient depth-weighting / preconditioning** for Vp and Vs
- Optional **shared-memory CUDA kernels** (`config.h: use_shared_memory`)
- **Python bindings** via pybind11 — zero-copy NumPy views of model arrays
- Unit tests (Google Test) + integration tests (adjoint-state dot-product test, homogeneous half-space forward)

---

## Repository layout

```
fwi2d/
├── include/fwi2d/          # Public C++ headers
│   ├── config.h            # FwiConfig — all run-time parameters
│   ├── grid.h              # GridParams (nz, nx, pml, dx, dz)
│   ├── model.h             # ElasticModel (Vp, Vs, ρ, Lamé params)
│   ├── cpml.h              # CPML coefficient arrays
│   ├── data.h              # SeismogramBank, Gradient, CGState
│   ├── device_memory.h     # GpuArena — single-allocation GPU memory pool
│   ├── filter.h            # Ricker wavelet + low-pass filter utilities
│   ├── fwi_engine.h        # FwiEngine — top-level inversion orchestrator
│   └── optimizer.h         # Conjugate gradient / line search
├── src/
│   ├── kernels/
│   │   ├── forward_kernels.cu    # Forward FDTD stress-velocity update
│   │   ├── backward_kernels.cu   # Backward (adjoint) wavefield propagation
│   │   ├── adjoint_kernels.cu    # Adjoint source injection
│   │   ├── gradient_kernels.cu   # Cross-correlation imaging condition (λ, μ)
│   │   ├── border_kernels.cu     # Save / restore PML border strips
│   │   └── fdtd_driver.cu        # Host-side FDTD loop (forward & backward)
│   ├── model.cpp / cpml.cpp / filter.cpp
│   ├── optimizer.cpp / fwi_engine.cpp
│   ├── data.cpp / device_memory.cpp
│   └── main.cpp            # Standalone CLI entry point
├── python/
│   ├── bindings.cpp        # pybind11 module
│   └── fwi2d/__init__.py
├── tests/
│   ├── unit/               # test_cpml, test_filter, test_lame
│   └── integration/        # test_forward_homogeneous, test_adjoint_reciprocity
└── CMakeLists.txt
```

---

## Requirements

| Dependency | Minimum version | Notes |
|---|---|---|
| CUDA Toolkit | 11.8 | GPU arch 70/80/86/89 compiled by default |
| CMake | 3.20 | |
| C++ compiler | GCC 9 / Clang 12 | C++17 required |
| pybind11 | 2.10 | Optional, for Python module |
| Google Test | 1.12 | Optional, for tests |

---

## Build

```bash
git clone https://github.com/anxia0903/fwi2d.git
cd fwi2d
mkdir build && cd build

# Basic build (executable + Python module + tests)
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Disable Python / tests
cmake .. -DFWI2D_BUILD_PYTHON=OFF -DFWI2D_BUILD_TESTS=OFF
make -j$(nproc)

# Target specific GPU architecture (e.g., A100 = sm_80)
cmake .. -DCMAKE_CUDA_ARCHITECTURES=80
make -j$(nproc)
```

The compiled executable is `build/fwi2d_run`.

---

## Run (C++ CLI)

Place binary input model files in `input/` (little-endian float32, row-major, shape `[nz × nx]`):

```
input/ini_vp_cut.dat    # Initial P-wave velocity  (m/s)
input/ini_vs_cut.dat    # Initial S-wave velocity  (m/s)
input/ini_rho_cut.dat   # Initial density          (kg/m³)
input/acc_vp_cut.dat    # True Vp  (for synthetic observed data)
input/acc_vs_cut.dat    # True Vs
input/acc_rho_cut.dat   # True density
```

```bash
./build/fwi2d_run
```

Results are written to `output/` as float32 binary files.

---

## Run (Python)

```python
import numpy as np
import fwi2d

cfg = fwi2d.FwiConfig()
cfg.grid.nz = 187;  cfg.grid.nx = 801;  cfg.grid.pml = 20
cfg.grid.dz = 15.0; cfg.grid.dx = 15.0
cfg.grid.compute()
cfg.itmax = 3000;   cfg.dt = 1e-3
cfg.multiscale = True

sources = fwi2d.SourceArray()
sources.ix = list(range(20, 800, 25))
sources.iz = [25] * len(sources.ix)

model = fwi2d.ElasticModel.load(
    "input/ini_vp_cut.dat",
    "input/ini_vs_cut.dat",
    "input/ini_rho_cut.dat",
    cfg.grid)
model.compute_lame()
model.extend_pml_halos()

engine = fwi2d.FwiEngine(cfg)
engine.run_inversion(model, sources)   # GIL released during CUDA

vp_result = np.array(model.vp)        # zero-copy NumPy view
np.save("result_vp.npy", vp_result)
```

---

## Test

```bash
cd build
ctest --output-on-failure
```

---

## Model parameters (2D Overthrust default)

| Parameter | Value |
|---|---|
| Grid | nz = 187, nx = 801 |
| Grid spacing | dx = dz = 15 m |
| PML thickness | 20 cells |
| Time step | dt = 1 ms, itmax = 3000 |
| Sources | ns = 30 |
| Frequency bands | 5 / 8 / 10 / 13 / 16 / 20 Hz |
| Iterations per band | 10 |

---

## Physical formulation

The code solves the 2D isotropic elastic velocity-stress equations:

```
ρ ∂vx/∂t = ∂σxx/∂x + ∂σxz/∂z
ρ ∂vz/∂t = ∂σxz/∂x + ∂σzz/∂z
∂σxx/∂t = (λ+2μ) ∂vx/∂x + λ ∂vz/∂z
∂σzz/∂t = λ ∂vx/∂x + (λ+2μ) ∂vz/∂z
∂σxz/∂t = μ (∂vx/∂z + ∂vz/∂x)
```

Spatial discretization uses a **4th-order staggered-grid** finite difference scheme.
Absorbing boundaries follow the **C-PML** (Convolutional PML) formulation.
The adjoint-state method is used to compute gradients with respect to the Lamé
parameters λ and μ, which are then converted back to Vp/Vs updates.

---

## License

MIT — see [LICENSE](LICENSE).
