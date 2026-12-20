cuEChem-sim
===========

Calculate a cyclic voltammogram from a reaction mechanism, initial concentrations
and a potential program. The simulator solves one-dimensional diffusion normal
to a planar electrode with Butler–Volmer electron transfer at the surface and
mass-action reactions in solution. The native C++ CPU and CUDA backends use
double precision and share the same Python interface for specifying cases.

.. container:: simulator-launch

   **Interactive CV simulator**

   Build a reaction graph, compare scan rates, and plot current and species
   concentrations. The first run loads about 65 MB of runtime files.

   `Launch the CV simulator <simulator/>`_

Install
-------

Use Python 3.10 or newer and a C++ compiler compatible with PyTorch.
To install from `PyPI <https://pypi.org/project/cuechem/>`_, choose one command in a fresh environment.
The extra selects the PyTorch build. The ``--find-links`` option tells pip
where to find the official PyTorch wheels.

**CPU only** requires no CUDA libraries or toolkit.

.. code-block:: bash

   python -m pip install "cuechem[cpu]" --find-links https://download.pytorch.org/whl/torch/

On macOS the default PyPI wheels are CPU-only and you can omit ``--find-links``.

**CUDA 13.2** requires an NVIDIA GPU, a compatible driver and the CUDA
toolkit with ``nvcc``.

.. code-block:: bash

   python -m pip install "cuechem[cuda]" --find-links https://download.pytorch.org/whl/torch/

If you already have PyTorch 2.1 or newer, use ``python -m pip install cuechem``
to keep that build. For a different CUDA version, first install the matching
`PyTorch build <https://pytorch.org/get-started/locally/>`_. In a new environment
the plain install uses PyPI's default PyTorch build, which can install CUDA
dependencies on Linux.

To install from source, replace ``cuechem`` with ``.`` in the command for
your platform. For example, to install the CPU version from the checkout, run

.. code-block:: bash

   git clone https://github.com/UNCSciML/cuEChem-sim.git
   cd cuEChem-sim
   python -m pip install ".[cpu]" --find-links https://download.pytorch.org/whl/torch/

Installation includes Ninja. PyTorch compiles only the requested native
extension on first use. To select a persistent build directory, set
``CUECHEM_NATIVE_BUILD_DIR`` to a writable path. Set
``CUECHEM_NATIVE_VERBOSE=1`` to see compiler commands when diagnosing a build.

If you used an earlier source checkout, change ``from cuEChem import sim``
to ``import cuechem.sim as sim`` in your scripts.

Run a CPU simulation
--------------------

Save the following script as ``first_cv.py`` and run ``python first_cv.py``.
It simulates one cycle of O + e⁻ ⇌ R, starting with 1 mol/m³ of O. The
CPU runner spawns a worker, so call it under the main guard in a script.

.. literalinclude:: ../README.md
   :language: python
   :start-after: ```python
   :end-before: ```

The voltage and current density each contain 401 samples. To run the same
experiment on CUDA, call ``sim.simulate_cv_graph_batch([case])``.

.. toctree::
   :maxdepth: 2

   simulation
   automatic_resolution
   api
