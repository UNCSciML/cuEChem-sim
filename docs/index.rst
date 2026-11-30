cuEChem-sim
===========

Calculate a cyclic voltammogram from a reaction mechanism, initial concentrations
and a potential program. The simulator solves one-dimensional diffusion normal
to a planar electrode with Butler–Volmer electron transfer at the surface and
mass-action reactions in solution. The native C++ CPU and CUDA backends use
double precision and share the same Python interface for specifying cases.

.. container:: simulator-launch

   **Interactive CV simulator**

   Build a reaction graph, set the scan rates and plot the current. The first
   run loads about 65 MB of runtime files. Your device's CPU carries out the
   calculation.

   `Launch the CV simulator <simulator/>`_

Install from source
-------------------

Use Python 3.10 or newer, PyTorch 2.1 or newer, Ninja, and a C++ compiler
compatible with PyTorch. For the CUDA backend you also need an NVIDIA GPU,
CUDA-enabled PyTorch, and a compatible CUDA toolkit with ``nvcc``. Install
the appropriate `PyTorch build <https://pytorch.org/get-started/locally/>`_
for your machine. Source installation requires a GitHub account with access
to the private repository. Authenticate with that account, then run the
following commands.

.. code-block:: bash

   git clone https://github.com/UNCSciML/cuEChem-sim.git
   cd cuEChem-sim
   python -m pip install .

PyTorch compiles each native extension on its first use. To select a persistent
build directory, set ``CUECHEM_NATIVE_BUILD_DIR`` to a writable path. Set
``CUECHEM_NATIVE_VERBOSE=1`` to see compiler commands when diagnosing a build.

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
