Simulation
==========

Use :mod:`cuechem.sim` to simulate a reaction graph on CUDA or CPU. This
chapter covers the mechanism, experiment, explicit resolution settings, and
returned arrays. For input-based resolution selection, continue to
:doc:`automatic_resolution`.

Define a mechanism and experiment
---------------------------------

A case is a mechanism graph plus the experiment. Each species is a bulk state
with an initial concentration (mol/m\ :sup:`3`) and a diffusion coefficient
(m\ :sup:`2`/s). Each event is either a Butler--Volmer electron transfer at the
electrode, with one input and one output species, or a mass-action chemical
step. The production default is two triangular cycles from ``e_start_volt`` to
``e_vertex_volt`` and back, after a rest of ``rest_time_s`` (default 1 s) at
``e_start_volt``.

At the default 240 points per segment, two cycles return 961 samples. Specify
``cycles=1`` for one cycle and 481 samples. The experiment duration also enters
the calculation of the spatial domain length. In the following example, the
electrode reduces O to R and two molecules of R can combine in solution to form P.

.. code-block:: python

   import cuechem.sim as sim

   payload = {
       "graph": {
           "states": [
               {"id": "O", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
               {"id": "R", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
               {"id": "P", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
           ],
           "events": [
               {"id": "E1", "class": "electron_transfer", "context": "electrode",
                "kinetics": "butler_volmer", "inputs": [{"state": "O"}], "outputs": [{"state": "R"}],
                "parameters": {"n_electrons": 1, "e0_volt": 0.0, "k0_m_per_s": 1e-4, "alpha": 0.5}},
               {"id": "C1", "class": "chemical", "context": "bulk", "kinetics": "mass_action",
                "inputs": [{"state": "R", "nu": 2}], "outputs": [{"state": "P"}],
                "parameters": {"k_forward_per_s": 10.0, "k_backward_per_s": 0.1}},
           ],
       },
       "experiment": {"e_start_volt": 0.5, "e_vertex_volt": -0.5, "scan_rate_v_per_s": 0.1,
                      "points_per_segment": 240},
   }
   case = sim.cv_graph_case_from_dict(payload)
   config = sim.CudaCVRuntimeConfig(grid_points=160, grid_growth_factor=1.02, time_substeps=2)
   result = sim.simulate_cv_graph_batch([case], config=config)

   result["voltage_v"]                 # [cases, 2 * cycles * points_per_segment + 1]
   result["current_density_a_per_m2"]  # same shape; reduction current is positive
   result["final_state_mol_per_m3"]    # [cases, grid_points, species] at the end of the scan

Using the interactive simulator
-------------------------------

Open the `CV workbench <simulator/>`_ to edit a mechanism or start from the
EC preset. Enter scan rates separated by commas, for example
``0.05, 0.1, 0.5`` V/s. Chemical waiting time evolves the bulk mixture
before the electrode rest. Each scan starts from the same prepared case.

In the EC preset, Ox is reduced to Red, which converts irreversibly to P
at 0.20 s⁻¹. The sweep from +0.25 V to −0.25 V and back at 0.10 V/s
shows a cathodic peak and a smaller return peak. Increasing the scan rate
leaves less time for Red to react, so more Red is available for oxidation.
See `Nicholson and Shain, Analytical Chemistry (1964) <https://doi.org/10.1021/ac60210a007>`_.

Automatic timestep configuration applies the resolution planner for each
rate. Clear the checkbox to set the points per potential segment and internal
time substeps. Expand **Solver resolution** under the voltammogram to inspect
the values used. See :doc:`automatic_resolution` for the numerical details.

The workbench displays oxidation above zero and reduction below zero.
Its CSV uses the same sign convention. To compare with the Python API,
negate the values in ``current_density_a_per_m2``.
`IUPAC electrode current density <https://goldbook.iupac.org/terms/view/E01952>`_

The concentration panel plots dissolved species at the electrode surface
against time from the start of the scan. Select a rate to inspect its traces.
When a chemical wait is set, the table reports bulk concentrations before and
after that wait. The CSV contains one row per sampled time and scan rate,
including potential, signed current density, and a concentration column in
mol/m³ for each species.

Run on CUDA or CPU
------------------

Cases in one call must share ``cycles`` and ``points_per_segment``. Their
mechanisms, scan rates, potential windows and concentrations can differ.
The CUDA runner accepts up to 16 species per case. Set
``CudaCVRuntimeConfig(max_cases_per_solve=...)`` to split a large batch
into smaller groups on the GPU.

To run the example on CPU, replace the CUDA configuration and call with
the following inside the main function of a script. See :doc:`index` for a
complete script with the required main guard.

.. code-block:: python

   cpu_config = sim.CpuCVProcessConfig(grid_points=160, grid_growth_factor=1.02, time_substeps=2)
   result = sim.simulate_cv_graph_batch_processes([case], config=cpu_config)

For multiple cases, use ``chunk_size`` to choose how many cases a CPU worker
solves together and ``max_workers`` to choose how many single-threaded
processes can run concurrently. The defaults are eight cases per chunk and
one worker.

Before either native solve, the simulator identifies reactions that cannot
be reached from the prepared concentrations. It removes these reactions only
from its internal execution tables, preventing roundoff from activating absent
autocatalytic species. This follows reaction chains, including electrode
reactions, and uses exact zeros: any nonzero seed remains active. Input graphs,
species slots, meshes, schedules, and result metadata are preserved. General
reaction orders that use a concentration floor retain their existing semantics.
Chemical waiting applies the same principle using only bulk chemical reactions.

Read a result
-------------

For case ``i``, plot ``current_density_a_per_m2[i]`` against ``voltage_v[i]``.
Reduction current is positive. The waveform begins after the electrode rest.
The principal result fields are PyTorch tensors on the selected backend.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Field
     - Meaning
   * - ``times_s``, ``voltage_v``, ``current_density_a_per_m2``
     - Time, potential and current density for every case and sample. Each row contains ``2 * cycles * points_per_segment + 1`` samples.
   * - ``final_state_mol_per_m3``
     - Concentration at each interior grid node after the last scan. Dimensions are case, node and species. Species follow ``state_ids[i]``, with zero padding for smaller mechanisms in a mixed batch.
   * - ``surface_concentration_mol_per_m3``
     - In a CPU run, set ``CpuCVProcessConfig(return_surface_concentration=True)`` to record the dissolved concentrations at the electrode boundary. The dimensions are case, scan sample and species. The first sample follows electrode rest. Species follow ``state_ids[i]``.
   * - ``grid_x_m``, ``domain_length_m``
     - Interior node coordinates measured from the electrode, and the distance to the fixed bulk boundary, for each case.
   * - ``state_finite_mask``
     - One Boolean per case. A false value indicates nonfinite final concentrations. A case that exhausts the nonlinear recovery attempts returns NaNs for its current and final state.

Set the mesh and timestep
-------------------------

Both backend configurations accept the same numerical controls.
``grid_points`` sets the number of interior nodes (default 96).
``grid_growth_factor`` sets the ratio between successive cell widths,
starting at the electrode. A ratio of 1 gives a uniform grid. At the default
of 1.03, each cell is 3% wider than its neighbor toward the electrode.
``domain_factor`` (default 8) scales the distance to the far boundary in
units of the diffusion length :math:`\sqrt{D_{\max}(t_{\rm scan}+t_{\rm rest})}`.

``points_per_segment`` sets the output sampling on each sweep.
``time_substeps`` sets how many nominal integration steps the solver takes
between samples (default 1). Raising it refines the evolution while retaining
the requested output waveform. The experiment field ``rest_dt_s`` caps the
nominal interval during electrode rest (default 0.001 s).

Apply a common scan-rate list
-----------------------------

Both public runners accept ``scan_rates_v_per_s`` to run each input case at
every supplied rate. Reuse the same list in later calls for other mechanisms
or concentration configurations:

.. code-block:: python

   rates = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]  # V/s
   base_cases = [case]
   result = sim.simulate_cv_graph_batch(
       base_cases, config=config, scan_rates_v_per_s=rates,
   )
   # CPU alternative:
   result = sim.simulate_cv_graph_batch_processes(
       base_cases, scan_rates_v_per_s=rates,
   )

Outputs remain flat with ``len(base_cases) * len(rates)`` rows. Row
``case_index * len(rates) + rate_index`` corresponds to that base case and
rate, in the supplied order. Rates are neither sorted nor deduplicated.
Each base case keeps its own potential window, temperature, and electrode-rest
settings; input objects remain unchanged. Expansion happens before optional
resolution planning and before CUDA microbatching or CPU chunking.

The list must be nonempty and contain finite, positive real numbers. Boolean
and string entries are rejected. Omitting the argument, or passing ``None``,
uses each case's existing ``scan_rate_v_per_s``.

Chemical waiting before CV
--------------------------

Bulk chemistry can change the prepared solution before the electrode experiment
begins. The separate preparation adapter uses the existing PyTorch dependency:

.. code-block:: python

   waited_case = sim.chem_step_bef_CV(case, waiting_time_s=10.0)  # CPU
   result = sim.simulate_cv_graph_batch([waited_case], config=config)

   # Prepare the same mechanism after two different waits on the GPU.
   cases = [case, case]
   waits_s = [1.0, 10.0]
   waited_cases = sim.chem_step_bef_CV_batch(
       cases, waiting_time_s=waits_s, device="cuda", batch_size=1024,
   )
   result = sim.simulate_cv_graph_batch(waited_cases, config=config)

The adaptor accepts either a ``MechanismGraph`` or a ``CVGraphCase`` and returns
an independent copy with updated ``StateNode.initial`` concentrations. All
species are retained, including those formed from initially absent species.
The original object, kinetic parameters, and experiment settings are preserved.
Applying the adaptor again evolves the returned solution for an additional wait.

Both public simulation runners also accept ``waiting_time_s`` as a convenience
for applying the same wait to every case before resolution planning and batch
compilation:

.. code-block:: python

   result = sim.simulate_cv_graph_batch([case], config=config, waiting_time_s=10.0)
   # CPU alternative:
   result = sim.simulate_cv_graph_batch_processes([case], waiting_time_s=10.0)

Use either the explicit adaptor or the runner argument for a given wait;
using both applies two waits. For different waits per case or custom
``rtol``/``atol``, use the explicit batch adapter. The CUDA runner prepares waits
on CUDA; the CPU runner prepares them on CPU. An explicitly requested CUDA
device never falls back to CPU. The default zero wait preserves the existing
simulation path without invoking the chemical solver.

When ``scan_rates_v_per_s`` is also supplied, the chemical wait runs once per
base case before rate expansion. Its prepared concentrations are reused for
every rate of that case. The subsequent electrode rest still runs separately
for each scan at its own spatial mesh and starting potential.

Repeated calls can also reuse chemical preparation through an explicit bounded
cache:

.. code-block:: python

   cache = sim.ChemicalPreparationCache(max_entries=4096)
   result = sim.simulate_cv_graph_batch(
       cases, scan_rates_v_per_s=rates, waiting_time_s=10.0,
       chemical_cache=cache,
   )
   # The same cache can be passed to later calls with new CV parameters.
   print(cache.cache_info())
   cache.clear()

The CPU runner accepts the same ``chemical_cache`` argument. The explicit
``chem_step_bef_CV`` and ``chem_step_bef_CV_batch`` adapters accept ``cache=cache``.
There is no implicit global cache. Entries hold immutable concentration vectors
and chemical input keys in host memory, bounded by ``max_entries``. They do not
retain GPU tensors or caller graph objects.

Reuse requires matching chemical stoichiometry, reaction orders, rates, initial
concentrations, waiting duration, integration tolerances and limits, and backend.
Changing scan rates, electrode parameters or diffusion coefficients can reuse the
same chemical preparation. Inputs are still validated on every call. Changed
chemical inputs miss the cache and use the regular adaptive solver; numerical
tolerances are never relaxed. Identical missing preparations within one call
are integrated once, while output order and independent graph copies are retained.

Chemical preparations that need multiple chunks can also be grouped by a
kinetic-timescale proxy. This applies only when the remaining systems share the
same ordered chemical equations and their concentration-scaled rate/wait proxies
span at least a factor of 100. Similar proxies then share a chunk, reducing work
on already-finished lanes. Chunk size, adaptive integration, tolerances and output
order are preserved. Single-chunk, mixed-topology and narrow-spread workloads
keep their input order. Set ``group_by_kinetics=False`` on
``chem_step_bef_CV_batch`` to disable this scheduling heuristic.

``cache_info()`` reports hits, misses, successfully published unique integrations,
capacity and current entry count. ``clear()`` removes entries and resets counters.
The cache is thread safe; concurrent callers may independently compute a miss.
This cache covers the homogeneous wait only. Electrode rest and the chemical
reaction terms during CV continue to use each trajectory's evolving state.

The sequence is **preparation → chemical wait → electrode rest → CV**. During
the wait the solution is closed and well mixed: only bulk mass-action C steps
operate, with no electrode reaction or spatial transport. The wait does not
change ``rest_time_s``, the CV output time axis, or the diffusion-domain duration.
During CV the existing boundary model applies: the evolved concentrations set
both the uniform initial state and the fixed far-field bulk concentrations.
This adaptor does not add a time-dependent far-field reservoir during CV.

Each participant's ``nu`` controls consumption/production; ``order`` controls
the concentration exponent and defaults to ``nu``. Forward and backward rates
use ``k_forward_per_s`` and ``k_backward_per_s``; the latter defaults to zero,
as in the simulator. Despite these field names, units depend on total order:
s\ :sup:`-1` for first order and m\ :sup:`3` mol\ :sup:`-1` s\ :sup:`-1` for second
order. No factorial multiplier is added. Stoichiometry and orders must be finite
and nonnegative, as must rates and concentrations. General non-elementary orders
use the native solver's 1e-12 mol/m³ concentration floor; polynomial sides with
integer orders totaling at most two use exact zeros. Consequently, a general
empirical rate law need not preserve an all-zero blank.

The adapter solves the coupled mass-action system in FP64 using three-stage,
fifth-order Radau IIA with analytic Newton matrices and step-doubling error
control, implemented with batched PyTorch operations. Reactions sharing a species
evolve together. Each case has its own adaptive step size and error check; graph preparation and final conversion back
to graph objects happen on the host, outside the ODE loop. SciPy is used only as
an optional test/benchmark reference, never as a runtime fallback. No additional
CUDA extension is required for preparation.

Defaults are ``rtol=1e-8`` and ``atol=1e-12``, with concentrations scaled by each
case's largest initial concentration (or 1 mol/m³ for a blank). Tighten ``atol``
when relative accuracy of trace species matters. ``batch_size`` bounds the
number of cases integrated together; use smaller chunks for larger mechanisms.
Dense three-stage solves require quadratic memory in the number of species.
Padding and host-controlled adaptive iterations can limit throughput for very
dissimilar or large mechanisms; GPU preparation is not necessarily faster for
a small batch. ``max_steps=10000`` bounds attempted steps per chunk, including
rejections. The returned Python graph copies are not differentiable.
A finite wait does not imply equilibrium. Solver failure, exhausted step budget,
nonfinite values, significant negative concentrations, and violated
stoichiometric conservation raise ``ChemicalIntegrationError``. Negative
numerical noise within ten scaled absolute tolerances is clipped, followed by
a conservation check. No equilibrium projection is performed.

Tune startup and reversal steps
-------------------------------

Both runtime configs expose the same optional controls, with the defaults
shown here:

.. code-block:: python

   config = sim.CudaCVRuntimeConfig(
       startup_ramps=4,
       startup_grading_depth=16,
       cn_retry_depth=0,
   )
   cpu_config = sim.CpuCVProcessConfig(
       startup_ramps=4,
       startup_grading_depth=16,
       cn_retry_depth=0,
   )

``startup_ramps`` is a positive integer. ``startup_grading_depth`` is an integer
from 0 to 30. Boolean and fractional values are rejected. These settings apply
to the whole call, including all CPU chunks or CUDA microbatches; the selected
values are returned as scalar result fields with the same names.

At rest startup, scan startup, and each scan reversal, the solver refines only
the first nominal microstep. If its duration is :math:`\Delta`, ``startup_ramps``
is :math:`R`, and ``startup_grading_depth`` is :math:`D`, each ramp spans
:math:`h=\Delta/R`. For :math:`D\geq1`, its step durations are

.. math::

   h/2^D,\quad h/2^D,\quad h/2^{D-1},\quad\ldots,\quad h/2.

They sum to :math:`h`; all :math:`R` ramps together span exactly :math:`\Delta`.
This replaces one step with :math:`R(D+1)` steps, adding :math:`R(D+1)-1` solves
per event: 67 at the defaults. These are internal steps; output times and the
remaining nominal timesteps are unchanged. Rejection handling is controlled
separately by ``cn_retry_depth``, as described below.

At the start of rest, the first complete ramp uses backward Euler to damp the
stiff electrode boundary layer before switching to Crank--Nicolson. This is
:math:`D+1` existing steps spanning :math:`\Delta/R` (17 steps and
:math:`\Delta/4` at the defaults). At scan start and reversals, only the first
two equal microsteps use backward Euler, together spanning
:math:`\Delta/131072` at the defaults. No step durations, output times, or
numerical acceptance tolerances change. Depth-zero schedules omit this preset
backward Euler damping; rejected CN steps can still use the fallback below.
This damping is not an integration-error estimator;
it reduces startup sign oscillations but does not guarantee that every
configuration completes or is accurate.

More ramps shorten the largest local timestep. Greater grading depth reduces
the smallest initial timestep without changing the largest step when
:math:`D\geq1`. Either can help resolve a difficult startup transient at extra
cost, but **higher values do not guarantee higher overall accuracy**. They do
not refine the remainder of the trajectory. Assess convergence of current,
charge, and concentrations with ``time_substeps`` and spatial resolution, as
well as these controls; very small steps can also become limited by roundoff.
The supported depth limit is a numerical implementation bound, not an accuracy
target or a guarantee against arbitrary stiffness.

At depth zero, each ramp is one uniform step. Setting ``startup_ramps=1`` and
``startup_grading_depth=0`` restores ungraded scheduling for comparisons; it can
restore the startup failures or ringing that grading suppresses. The automatic
resolution planner preserves these settings but does not tune them, and its
nominal work estimate excludes these extra steps and rejection-driven retries.

Control rejected Crank--Nicolson steps
--------------------------------------

``cn_retry_depth`` is the maximum subdivision depth, an integer from 0 to 12
defaulting to 0. Boolean and fractional values are rejected. Both runtime
configs and ``simulate_cv_sparse`` accept it, and results return it as a scalar
field. The automatic resolution planner preserves it when selecting the mesh
and nominal substeps. The upper bound of 12 limits allowed configuration values;
there is no separate fixed subdivision limit.

This replaces the previous internal depth-12 limit; there was no public retry
depth option to deprecate. Setting ``cn_retry_depth=12`` preserves that CN
refinement allowance and adds the final BE recovery attempt.

Outside the preset startup damping described above, each scheduled coupled
step starts with Crank--Nicolson. If it is rejected below ``cn_retry_depth``,
the solver halves it and retries with CN. At the configured depth limit, a
rejected CN attempt is retried with backward Euler at the same timestep, from
the same input state. If that BE attempt also fails, the case is quarantined;
the solver does not subdivide beyond the configured limit. The next scheduled
step starts with CN again, unless it is one of the preset startup BE steps.

Preset startup BE steps may be halved below the same depth limit, keeping BE
for their children. At the limit, a rejected BE step quarantines the case
directly. Thus the default 0 allows no halvings: a rejected CN root receives
one same-timestep BE attempt, while a rejected preset BE root quarantines
directly. A value of 12 permits up to 12 recursive halvings before the final
CN-to-BE attempt.

The result counters ``coupled_be_fallback_attempted_case_steps`` and
``coupled_be_fallback_accepted_case_steps`` count these same-timestep CN-to-BE
retries and their acceptances per case. They exclude preset startup BE steps
and BE subdivision children, and sum across CPU chunks or CUDA microbatches.
These counters describe nonlinear recovery, not estimated time-integration
error or an accuracy certificate.

See :doc:`automatic_resolution` to select mesh and substep settings from the
mechanism and scan conditions. The :doc:`api` lists the public Python functions
and configuration classes.
