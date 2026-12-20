Python API
==========

Simulation
----------

.. currentmodule:: cuechem.sim

Import the simulation API with ``import cuechem.sim``. Use
``simulate_cv_graph_batch`` for CUDA and ``simulate_cv_graph_batch_processes``
for CPU. See :doc:`simulation` for examples.

.. autosummary::
   :toctree: generated/

   simulate_cv_graph_batch
   CudaCVRuntimeConfig
   simulate_cv_graph_batch_processes
   CpuCVProcessConfig
   cv_graph_case_from_dict
   mechanism_graph_from_dict
   CVGraphCase
   MechanismGraph
   StateNode
   ReactionEvent
   EventParticipant
   CVExperiment
   GraphValidationError
   CudaCVUnavailableError
   chem_step_bef_CV
   chem_step_bef_CV_batch
   ChemicalIntegrationError
   ChemicalPreparationCache

Resolution planning
-------------------

Set ``resolution_policy=cuechem.sim.ResolutionPolicy()`` in either
``CudaCVRuntimeConfig`` or ``CpuCVProcessConfig`` to enable planning. The
default ``None`` uses explicit resolution settings. A public solve with a
policy returns a ``ResolutionPlan`` as ``result["resolution_plan"]``.
``plan_cv_resolution(cases, config)`` previews the same selection without a
native solve; unless an explicit policy is passed, it uses the policy on the
config or the default policy.

The current ``graph-scales-v5`` policy considers voltage resolution at all scan
rates and additional chemistry-driven substeps below 0.1 V/s. Its default
``max_time_substeps_factor=4`` is constrained by ``max_work_factor=1.8`` over
total nominal steps, including rounded rest intervals for the configured
chunks. The default reserves empirical runtime headroom; an explicit
``max_work_factor`` may be between 1 and 2. These are nominal-work limits,
not measured wall-time or error guarantees.
After selecting the shared mesh, the policy tightens each case's voltage
target when that mesh is finer than its characteristic-layer spacing target.
``CaseResolutionDiagnostics.mesh_time_factor`` records the multiplier and
``effective_voltage_step_limit`` records the resulting limit. This mesh/time
coupling is empirical and can add substeps to regular scans in a mixed batch.
See :doc:`automatic_resolution` for the concentration-bound assumptions and the meaning
of unresolved targets.

Experiment defaults are two cycles and 1 s rest. Set ``cycles=1`` explicitly
for the earlier one-cycle protocol; resolution planning never changes a
case's cycle count or output sampling.

.. autosummary::
   :toctree: generated/

   ResolutionPolicy
   ResolutionPlan
   CaseResolutionDiagnostics
   ResolutionWarning
   plan_cv_resolution

Physical constants
------------------

.. autodata:: cuechem.sim.FARADAY_CONSTANT
   :annotation: = 96485.33212 C/mol

.. autodata:: cuechem.sim.GAS_CONSTANT
   :annotation: = 8.314462618 J/(mol K)
