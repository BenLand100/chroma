# Chroma: GPU-Accelerated Optical Photon Monte Carlo

Chroma is a high-performance optical photon simulation originally developed by A. LaTorre and S. Seibert. It tracks individual photons through arbitrary triangle-mesh geometries on NVIDIA GPUs using CUDA and a bounding volume hierarchy (BVH), simulating reflection, refraction, coherent linear polarization, dispersive group velocity, Rayleigh scattering, bulk absorption/reemission, thin-film complex surfaces, wavelength shifters, scintillators, and dichroic filters.

For background on Chroma's design and ray-tracing architecture, see the [Chroma whitepaper](doc/source/chroma.pdf) and the original [Bitbucket documentation](https://chroma.bitbucket.io/index.html).

## Features

- **GPU ray tracing & BVH acceleration**: Propagates tens of millions of optical photons per second on modern NVIDIA GPUs using PyCUDA-compiled CUDA kernels.
- **Optical physics**:
  - Dielectric boundaries with algebraic Fresnel reflection/transmission, total internal reflection (TIR), and coherent linear $s$/$p$ polarization projection.
  - Dispersive transit times using group velocity $v_g = c / (n - \lambda\,\mathrm{d}n/\mathrm{d}\lambda)$.
  - Specular and cosine-weighted diffuse (Lambertian) reflectors, thin-film complex optical surfaces, wavelength-shifting (WLS) surfaces, and angle/wavelength-dependent dichroic filters.
  - Bulk absorption, multi-component bulk reemission (wavelength + time CDFs), and polarized Rayleigh scattering.
- **Flexible geometry & detectors**: Construct triangle meshes procedurally (`chroma.make`), from ASCII/binary `.stl` / `.stl.bz2` files (`chroma.stl`), or from GDML (`chroma.gdml`), and attach photosensitive detector channels with configurable time/charge response (`chroma.detector.Detector`).
- **Optional particle-physics integrations**: Geant4 particle generation (`chroma.generator`) and CERN ROOT I/O (`chroma.io.root`) are completely optional and not required for optical photon transport.

## Requirements & Installation

### Core requirements (optical photon simulation)
- NVIDIA GPU + CUDA toolkit (`nvcc` and `libcurand` available in your environment)
- Python 3
- `numpy`, `pycuda`, `pytools`

Install in editable mode into a virtual environment:

```bash
pip install -e .
```

### Optional extras
- `pip install -e .[camera]` — interactive GPU ray-traced viewer (`pygame`)
- `pip install -e .[server]` — ZeroMQ propagation servers (`pyzmq`)
- `pip install -e .[gdml]` — GDML geometry import (`gmsh`)
- `pip install -e .[analysis]` — likelihood/fitting utilities (`uncertainties`, `scipy`)
- **Geant4** — if `geant4-config` is on `PATH` during `pip install`, the optional C++ extensions (`chroma.generator._g4chroma`, `chroma.generator.mute`) are compiled automatically.
- **CERN ROOT** — if `ROOT` (PyROOT) is installed, `chroma.io.root` and `chroma.histogram.root` are available.

Legacy Docker and Singularity build files are archived in [containers/](containers/README.md).

## Quickstart

Chroma uses **mm** for length, **ns** for time, and **nm** for wavelength ($c = 299.792458\text{ mm/ns}$).

```python
import numpy as np
from chroma.detector import Detector
from chroma.event import Photons
from chroma.geometry import Material, Solid, Surface
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation

# 1. Define materials and surfaces
vac = Material('ideal_vacuum')
vac.set('refractive_index', 1.0)
vac.set('absorption_length', 1e12)
vac.set('scattering_length', 1e12)

glass = Material('glass')
glass.set('refractive_index', 1.5)
glass.set('absorption_length', 1e12)
glass.set('scattering_length', 1e12)

sensor = Surface('sensor')
sensor.set('detect', 1.0)

# 2. Build detector geometry and BVH
det = Detector(vac)
det.add_solid(Solid(box(200, 200, 100), glass, vac), displacement=(0, 0, 200))
det.add_pmt(Solid(box(200, 200, 10), vac, vac, surface=sensor), displacement=(0, 0, 405))
geo = create_geometry_from_obj(det, update_bvh_cache=False)

# 3. Create photons and propagate on the GPU
n = 100_000
photons = Photons(
    pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
    pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    wavelengths=np.full(n, 450.0, dtype=np.float32),
)

with Simulation(geo, seed=42) as sim:
    ev = next(sim.simulate([photons], keep_photons_end=True, keep_flat_hits=True))
    print(f"Detected hits: {len(ev.flat_hits)} / {n}")
```

## Running Tests

Run the full unit test suite (including optical physics, reemission/WLS, BVH, detector/DAQ, PDF, and low-level CUDA math tests; Geant4 and ROOT tests are skipped automatically when those dependencies are not installed):

```bash
python -m unittest discover -s test -t .
```
