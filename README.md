# Reciprocity-corrected reduced coupling model

Fast 3-D full-wave scattering analysis of finite dielectric metasurface arrays built from a small library of elements, with an estimate of the output error.

1. **Once per library and frequency:** exact element inverses, a few response modes per element type, and a table of all couplings between types and lattice distances (FFT products).
2. **Per layout:** look up and factorise the small coupled system, then correct every scattering coefficient with `eta = R^T M R`. Reciprocity (`A = A^T`) makes the residual serve as primal and adjoint residual, so no adjoint solve is needed. `|eta|` estimates the error before correction.
3. **If the estimate is too large:** continue with block COCG, deflated by the same modes.

## Layout
| Path | Content |
|---|---|
| `src/physics/vie3d.py` | 3-D vector volume integral operator (FFT and dense), Mie series |
| `src/physics/halfspace.py` | reflected Green's function and plane waves of a dielectric half-space below the array |
| `src/correction/arraymodel.py` | library, coupling table, layout solver, correction, block COCG |
| `experiments/study3d.py`, `analyse3d.py` | calibration and held-out queries, statistics |
| `experiments/fine3d.py`, `reref3d.py` | mesh of half the cell size (two-grid element inverse), references recomputed with GCR |
| `experiments/substrate3d.py` | held-out queries on a substrate |
| `experiments/timing3d.py`, `timing_ext3d.py`, `design3d.py` | run times, beam-deflector search |
| `experiments/memory3d.py` | peak GPU and system memory, stored tensors (`results/raw/memory3d.json`) |
| `experiments/openems3d_cases.py`, `phase3d.py`, `openems_sub_cases.py`, `src/simulation/openems3d.py`, `openems_sub.py` | comparison with openEMS (FDTD) in free space and on a substrate |
| `src/correction/cbfm.py`, `experiments/cbfm3d.py`, `cbfm_stats.py`, `cbfm_time.py` | CBFM-enhanced baselines adapted to a fixed element library (not the published algorithms), acceptance statistics, paired run times |
| `results/raw/*3d*.json` | raw results of the 3-D study |
| `scripts/dev3d_*.py` | development tests, including variants that failed |
| `tests/` | unit tests: FFT = dense, symmetry, optical theorem, error identities |
| other files in `src/`, `experiments/`, `scripts/` | earlier 2-D study with a neural operator (`gsnso`), kept for completeness |

## Run
Windows, NVIDIA GPU with 6 GB or more. `setup.bat` creates the environment; `run_3d.bat` repeats the 3-D study. `run_cbfm.bat` repeats the CBFM comparison (use `cbfm_stats.py` for its counts; `cbfm_analyse.py` also counts outputs that were never accepted). openEMS is optional: set `OPENEMS_INSTALL_PATH` before `setup.bat`.

```python
import numpy as np
from src.correction.arraymodel import box, Library, Layout
kh = 2*np.pi/30                                            # cell size: wavelength / 30
lib = Library([box(10, 16, 7, 9, 5.0), box(10, 16, 12, 6, 3.0)], kh, n=8, r=32)   # contrast = eps_r - 1
array = Layout(lib, np.random.default_rng(0).integers(2, size=(8, 8)))
B = array.op.plane([[0, 0, 1], [0.3, 0, -0.954]], [[0, 1, 0], [0, 1, 0]])          # directions, polarisations
S, eta, _, _ = array.one_shot(B)                           # S + eta: corrected output; |eta|: error estimate of S
```

## Data
Layouts are generated from fixed seeds in `experiments/study3d.py`. Generated 2-D datasets (3.3 GB), trained 2-D networks and third-party measurements are not included; `scripts/generate_dataset.py` and `scripts/download_data.py` recreate or fetch them.

## Limits
Free space or a homogeneous dielectric half-space (no slab, no ground plane), one frequency per table, identical orientation on a regular lattice. `|eta|` is an estimate, not a bound. At 30 cells per wavelength the mesh error can exceed the model error, in particular for resonant elements; `Library(..., K=48, twogrid=True)` takes patterns with half the cell size. Nearly touching elements are difficult: on the fine mesh 2 of 12 such held-out queries were accepted with an error above the 1 % tolerance. `results/raw/mesh3d.json` fits one phase per array and hides part of the mesh error; use `phase3d.json`.
