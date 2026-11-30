# cuEChem-sim

Simulate cyclic voltammograms for reaction mechanisms at a planar electrode. The native C++ and CUDA solvers couple diffusion, Butler–Volmer electron transfer and bulk mass-action chemistry in double precision. Both accept the same mechanism and experiment and return PyTorch tensors for voltage, current density and final concentrations.

[Public simulator manual and Python API](https://uncsciml.github.io/cuEChem-sim/)

[Launch the interactive CV simulator](https://uncsciml.github.io/cuEChem-sim/simulator/) to edit a mechanism, compare scan rates, and plot current and concentrations at the electrode.

## Install

Use Python 3.10 or newer, PyTorch 2.1 or newer, a C++ compiler compatible with your PyTorch installation, and Ninja. For CUDA, install CUDA-enabled PyTorch and a compatible CUDA toolkit with `nvcc` on a machine with an NVIDIA GPU. Choose the PyTorch build for your machine first. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

To install from source, authenticate with a GitHub account that has access to this repository, then run the following commands.

```bash
git clone https://github.com/UNCSciML/cuEChem-sim.git
cd cuEChem-sim
python -m pip install .
```

The first CPU or CUDA simulation compiles that backend. Subsequent calls can reuse the compiled extension. To choose the cache location, set `CUECHEM_NATIVE_BUILD_DIR` to a writable directory.

## Run a voltammogram on CPU

Save this example as `first_cv.py` and run `python first_cv.py`. It starts with 1 mol/m³ of O and sweeps from +0.5 V to −0.5 V and back. The main guard lets the CPU runner start its worker process safely.

```python
from cuEChem import sim


def main():
    case = sim.cv_graph_case_from_dict({
        "graph": {
            "states": [
                {"id": "O", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
                {"id": "R", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
            ],
            "events": [{
                "id": "E1", "class": "electron_transfer", "context": "electrode",
                "kinetics": "butler_volmer",
                "inputs": [{"state": "O"}], "outputs": [{"state": "R"}],
                "parameters": {
                    "n_electrons": 1, "e0_volt": 0.0, "k0_m_per_s": 1e-3, "alpha": 0.5,
                },
            }],
        },
        "experiment": {
            "e_start_volt": 0.5, "e_vertex_volt": -0.5, "scan_rate_v_per_s": 0.1,
            "cycles": 1, "points_per_segment": 200,
        },
    })
    result = sim.simulate_cv_graph_batch_processes([case])
    potential = result["voltage_v"][0]
    current = result["current_density_a_per_m2"][0]
    print(f"{potential.numel()} samples, peak reduction current {current.max().item():.3g} A/m²")


if __name__ == "__main__":
    main()
```

This scan returns 401 samples. Plot `current` against `potential` for the voltammogram. Positive current denotes reduction. For the same case on CUDA, change the call to `sim.simulate_cv_graph_batch([case])`. A batch can include different mechanisms, concentrations and scan rates when the cases share the cycle count and points per segment.

## Documentation

- [Simulation guide](docs/simulation.rst) covers graph inputs, result arrays, scan-rate series, chemical waiting and solver controls.
- [Automatic resolution](docs/automatic_resolution.rst) explains how to choose mesh and timestep settings and interpret diagnostics.
- [Python API](docs/api.rst) lists the runners, mechanism types, preparation functions and resolution planner.

To build the searchable HTML documentation locally, run the following commands from the checkout, then open `docs/_build/html/index.html`.

```bash
python -m pip install ".[docs]"
python -m sphinx -W --keep-going -b html docs docs/_build/html
```
