"""A single browser Worker runs one native CPU solve at a time."""

import json
import torch
import cuEChem_native_cpu

from cuEChem import sim
from cuEChem.sim import native
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.chem_step_bef_CV import _prepare_chemical_wait
from cuEChem.sim.compiler import _scalar_value
from cuEChem.sim.cpu import _validate_native_cpu_result
from cuEChem.sim.driver import simulate_cv_sparse
from cuEChem.sim.simulate import _apply_resolution_policy

# Both platforms use the same native argument ordering, validation and decoding.
# The only browser-specific part of loading is importing the prebuilt extension.
native._load_cpu_extension = lambda: cuEChem_native_cpu

NUMERICAL_OPTIONS = {
    "grid_points", "domain_factor", "grid_growth_factor", "time_substeps",
    "startup_ramps", "startup_grading_depth", "cn_retry_depth",
}


def run(request_json):
    request = json.loads(request_json)
    case = sim.cv_graph_case_from_dict(request["payload"])
    options = dict(request.get("config") or {})
    waiting = options.pop("waiting_time_s", 0.0)
    policy = options.pop("resolution_policy", None)
    unknown = options.keys() - NUMERICAL_OPTIONS
    if unknown:
        raise ValueError("Unknown numerical settings: " + ", ".join(sorted(unknown)))
    if policy is not None:
        options["resolution_policy"] = sim.ResolutionPolicy(**policy)
    config = sim.CpuCVProcessConfig(**options)
    cases = _prepare_chemical_wait([case], waiting, device="cpu")
    cases, config, _plan = _apply_resolution_policy(cases, config)
    sparse = CVGraphBatchBuilder().build(cases).to_sparse_reaction_batch()
    with torch.no_grad():
        result = simulate_cv_sparse(sparse, device="cpu", return_surface_concentration=True,
                                    **{key: getattr(config, key) for key in NUMERICAL_OPTIONS})
    _validate_native_cpu_result(result)
    fields = ("times_s", "voltage_v", "current_density_a_per_m2", "surface_concentration_mol_per_m3")
    if not result["state_finite_mask"].all() or not all(torch.isfinite(result[key]).all() for key in fields):
        raise ArithmeticError("The solver returned a non-finite concentration or current. Check the reaction parameters and time resolution.")
    output = {key: result[key][0].tolist() for key in fields}
    output.update(
        state_ids=sparse.state_ids[0],
        bulk_before_wait_mol_per_m3=[_scalar_value(state.initial) for state in case.graph.states],
        bulk_after_wait_mol_per_m3=sparse.state_initial.tolist(),
        resolution={
            "points_per_segment": int(sparse.points_per_segment[0]),
            "time_substeps": config.time_substeps,
            "grid_growth_factor": config.grid_growth_factor,
        },
    )
    return json.dumps(output, allow_nan=False, separators=(",", ":"))
