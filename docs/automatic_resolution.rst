Automatic resolution configuration
==================================

This chapter uses the case from :doc:`simulation` to select spatial resolution
and scan substeps with the optional planner in :mod:`cuechem.sim`.

Enable planning
---------------

A resolution policy chooses the geometric grid ratio and scan substeps from
input scalars before the normal simulation. It does not run pilot simulations,
compare repeated production solutions, or change the number of output samples.
Resolution planning is disabled by default. Without a policy, the requested
grid and substep settings are used directly; runtime defaults are 96 interior
nodes, grid ratio 1.03, and one substep per output interval.

.. code-block:: python

   import cuechem.sim as sim

   # Use the case defined in the simulation chapter.
   cases = [case]
   config = sim.CudaCVRuntimeConfig(resolution_policy=sim.ResolutionPolicy())
   plan = sim.plan_cv_resolution(cases, config=config)  # optional; no native solve
   result = sim.simulate_cv_graph_batch(cases, config=config)
   selected = result["resolution_plan"]
   print(selected.grid_growth_factor, selected.time_substeps)
   print(selected.estimated_work_ratio, selected.resolution_limited)

``CpuCVProcessConfig`` accepts the same ``resolution_policy`` option. Planning
happens before CPU chunking or CUDA microbatching, so every chunk uses the same
selected settings. A batch must still share cycles and points per segment.
Batches containing very different mechanisms or scan rates use the most
restrictive shared mesh and scan substep count.
The returned plan identifies this policy as ``graph-scales-v5``. Calling the
planner separately is optional: the public runner always computes its own plan
when a policy is enabled. Neither planning call executes the native solver.

How the estimate works
~~~~~~~~~~~~~~~~~~~~~~

The existing scan interval is already
``abs(e_start_volt - e_vertex_volt) / (scan_rate * points_per_segment)``.
The domain is ``domain_factor * sqrt(D_max * (scan_time + rest_time))``.
Consequently, a slow scan already enlarges the domain, while a fast scan with
fixed rest can leave a relatively large domain compared with its diffusion
layer. The policy accounts for these effects instead of assigning a grid ratio
from scan rate alone.

The characteristic length is the smaller of the voltage-driven diffusion length
``sqrt(D_min * R*T / (n_max*F*scan_rate))`` and the chemical reaction-diffusion
length ``sqrt(D_min / Lambda)``. ``Lambda`` estimates the infinity norm of the
mass-action source Jacobian, including reaction orders, stoichiometric factors,
forward/backward rates, and concentrations. A bimolecular rate constant alone
is not a rate in inverse seconds: its effective scale includes concentration.
For nonlinear reactions, the estimate assumes each concentration is bounded by
the sum of initial concentrations. That assumption is recorded in the plan and
is not a general conservation theorem for arbitrary reaction graphs.

For ``N`` interior nodes, domain length ``L``, and geometric ratio ``q``, the
first spacing is ``h0 = L*(q-1)/(q**(N+1)-1)``. Increasing ``q`` refines the
surface spacing but eventually coarsens the interior. The selector searches a
bounded scalar formula for the smallest ratio meeting the characteristic-layer
spacing target; this search does not execute the PDE solver. It keeps ``N``
unchanged and never reduces a user-specified ratio.

At every scan rate, the base target is a dimensionless voltage increment
``n_max*F*scan_rate*dt_internal/(R*T) <= 0.25``. This increment depends on the
potential window, output sampling, electron count, and temperature; scan rate
cancels because the output interval already scales inversely with scan rate.
For a 1 V window, one-electron transfer, and 298.15 K, this base target requires
one substep at 240 points per segment and two at 100 or 120 points. Thus a
regular scan can receive more substeps when its voltage sampling is coarse.

A shared grid ratio can make one case's mesh much finer than its own spatial
target. Temporal error can then dominate, including in a slow scan sharing a
batch with a fast scan. After selecting ``q``, the policy tightens each case's
voltage target using its characteristic length ``ell``::

   hrel = h0 / ell
   desired_hrel = near_surface_spacing_fraction - (q - 1)
   mesh_time_factor = sqrt(min(1, hrel / desired_hrel))
   effective_voltage_step_limit = voltage_step_limit * mesh_time_factor

This formula applies when ``desired_hrel`` is positive and ``ell`` is finite
and positive. Otherwise the factor remains one and unresolved spatial targets
remain visible. An unmet spacing target does not relax the base voltage limit.
The planner uses the effective limit when selecting substeps and reporting
unmet voltage targets. Diagnostics expose both ``mesh_time_factor`` and
``effective_voltage_step_limit``. This coupling is an empirical response to
spatial/temporal error cancellation seen in offline tests; it is neither an
explicit-diffusion stability restriction nor a proved error bound. Even at
240 points per segment, a mixed batch can therefore need more than one substep.

Chemical resolution targets ``dt_internal*Lambda <= 1``. Additional substeps
requested by this target are selected only below 0.1 V/s. Unmet chemical
targets are still reported at every scan rate. A shared batch can inherit
additional substeps from its slow cases.

The planner chooses an integer substep count no smaller than the original
``m0`` and no greater than the requested resolution target or ``4*m0``. It
also enforces a default budget of 1.8 times the original total nominal native
steps. This reserves empirical runtime headroom because nominal steps do not
capture every per-step cost. An explicit ``max_work_factor`` may range from
1 to 2; 2 is the hard limit on this configurable nominal-work multiplier,
not a wall-time guarantee. For each configured CPU chunk or CUDA microbatch,
the nominal count is::

   m * (2 * cycles * points_per_segment
        + ceil(max(rest_time_s / adjusted_rest_dt_s)))

The planner sums these counts across chunks, including the exact integer
rounding of rest intervals, and selects the largest eligible ``m`` within the
budget. Consequently, a fourfold scan increase is possible when rest dominates
the original work. With two cycles, 240 points per segment, a 1 s rest, and
the default 0.001 s rest interval, ``m0=1`` permits at most ``m=2`` under the
default budget: the count increases from 1960 to 2920. Explicitly setting
``max_work_factor=2`` permits ``m=3`` with 3882 steps. At 120 points per
segment, the default budget permits ``m=3`` with 2442 steps instead of 1480.
Without rest and with ``m0=1``, the default budget retains ``m=1``; an explicit
budget of 2 permits ``m=2``. ``max_time_substeps_factor`` can impose a lower
scan-substep limit.

The requested rest interval is multiplied by ``m/m0`` to preserve its effective
internal-step cap. This avoids multiplying all rest work by the selected scan
substeps. The actual rounded rest step can change in either direction; each
case's ``rest_step_cap_s`` is an upper bound that remains valid under chunking.
The policy reports unresolved rest chemistry without changing that cap. It
does not cache or reuse concentration profiles between simulations. Such reuse
would require identical spatial domains and meshes or validated remapping.

Limits and validation
~~~~~~~~~~~~~~~~~~~~~

``estimated_work_ratio`` counts nominal native steps for the configured chunk
sizes. It excludes startup grading, Newton iterations, subdivision retries, differences in
per-step cost, and CPU scheduling. Neither the default 1.8-fold budget nor the
maximum configurable twofold budget guarantees wall-clock performance.
The planner preserves ``startup_ramps`` and ``startup_grading_depth`` from the
runtime config but does not select them; see :doc:`simulation` for their effects.
When a target is unmet or an input is outside the candidate range,
the public runner emits ``ResolutionWarning`` and the plan reports reasons in
``plan.cases[i].limiting_reasons``. The caller can treat the warning as an error
when an unresolved target is unacceptable. ``resolution_limited=False`` means
the heuristic targets were met, not that an error tolerance was certified.

The default candidate calibration interval is 0.01--100 V/s. It is not a
guaranteed operating range for arbitrary kinetics or graphs. Nonlinear
concentration bounds, unequal diffusion coefficients, large electron counts,
and extreme rates can invalidate an accuracy expectation based only on scan
rate. Fractional and zero reaction orders are reported as outside calibration;
orders between zero and one have an unbounded derivative at zero concentration.

Crank–Nicolson is stable for linear diffusion without an explicit diffusion CFL
restriction, but stability and Newton convergence do not certify temporal
accuracy or suppress oscillations from unresolved transients. The development
study therefore compares nested spatial/temporal refinements, checks the
trapezoidal PDE residual independently, and tests a known diffusion solution.
These are offline checks; none are added to the production loop. Runtime
comparisons include planning and packing through the public APIs, with a 1 s
rest and two cycles for both the baseline and candidate. Numerical agreement
and runtime measurements establish an operating envelope only for the tested
mechanisms and configurations.

The numerical rationale follows the Crank–Nicolson discussion in
`M. B. Giles, Crank–Nicolson time-marching
<https://people.maths.ox.ac.uk/gilesm/files/eqf_2010.pdf>`_. The adaptive constants
are empirical settings for this simulator, not claims from that reference.
