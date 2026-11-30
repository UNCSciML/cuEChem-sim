"""Input-algebra planning checks; no native solver or convergence trial runs."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from cuEChem.sim.mechanism import cv_graph_case_from_dict
from cuEChem.sim.resolution import ResolutionPolicy, plan_cv_resolution


CONFIG = SimpleNamespace(grid_points=96, grid_growth_factor=1.03,
                         domain_factor=8.0, time_substeps=1)


def _case(scan=1.0, chemical=False, k=10.0, order=2.0, concentration=1.0, cycles=1):
    states = [{"id": s, "initial": concentration if s == "O" else 0.0,
               "diffusion_m2_per_s": 1.0e-9} for s in ("O", "R", "P")]
    events = [{"id": "E", "class": "electron_transfer", "context": "electrode",
               "kinetics": "butler_volmer", "inputs": [{"state": "O"}],
               "outputs": [{"state": "R"}], "parameters": {"n_electrons": 1.0,
               "e0_volt": 0.0, "k0_m_per_s": 0.01, "alpha": 0.5}}]
    if chemical:
        events.append({"id": "C", "class": "chemical", "context": "bulk",
                       "kinetics": "mass_action", "inputs": [{"state": "R", "nu": 2.0,
                       "order": order}], "outputs": [{"state": "P"}],
                       "parameters": {"k_forward_per_s": k, "k_backward_per_s": 0.1}})
    return cv_graph_case_from_dict({"name": "planner_case", "graph": {
        "states": states, "events": events}, "experiment": {
        "e_start_volt": 0.5, "e_vertex_volt": -0.5, "scan_rate_v_per_s": scan,
        "cycles": cycles, "points_per_segment": 240, "rest_time_s": 1.0, "rest_dt_s": 0.001}})


def test_fast_scan_refines_electrode_spacing_without_adding_steps():
    regular = plan_cv_resolution([_case()], CONFIG)
    fast = plan_cv_resolution([_case(scan=100.0)], CONFIG)
    assert regular.grid_growth_factor == CONFIG.grid_growth_factor
    assert fast.grid_growth_factor > regular.grid_growth_factor
    assert fast.cases[0].local_spacing_ratio <= 0.20 * (1 + 1e-12)
    assert fast.time_substeps == regular.time_substeps == 1
    assert fast.estimated_work_ratio == 1.0


def test_shared_fast_scan_mesh_tightens_time_resolution_for_slow_and_regular_cases():
    cases = [_case(scan=rate, cycles=2) for rate in (0.01, 1.0, 100.0)]
    individual = [plan_cv_resolution([case], CONFIG) for case in cases]
    shared = plan_cv_resolution(cases, CONFIG)
    assert all(plan.time_substeps == 1 for plan in individual)
    assert shared.grid_growth_factor == individual[-1].grid_growth_factor
    assert shared.time_substeps == 2
    assert shared.estimated_work_ratio <= ResolutionPolicy().max_work_factor
    for diagnostic in shared.cases[:2]:
        assert diagnostic.mesh_time_factor < 0.5
        assert diagnostic.effective_voltage_step_limit < 0.125
        assert diagnostic.required_time_substeps == 2
        assert diagnostic.voltage_step_number <= diagnostic.effective_voltage_step_limit
        assert "voltage_timestep_target_unmet" not in diagnostic.limiting_reasons
    assert shared.cases[-1].mesh_time_factor == pytest.approx(1.0)


def test_work_budget_reports_unmet_mesh_adjusted_voltage_target():
    cases = [_case(scan=rate, cycles=2) for rate in (0.01, 100.0)]
    plan = plan_cv_resolution(cases, CONFIG, ResolutionPolicy(max_work_factor=1.0))
    slow = plan.cases[0]
    assert plan.time_substeps == 1
    assert slow.voltage_step_number < ResolutionPolicy().voltage_step_limit
    assert slow.voltage_step_number > slow.effective_voltage_step_limit
    assert "voltage_timestep_target_unmet" in slow.limiting_reasons


@pytest.mark.parametrize("work_factor, substeps, rest_steps", [(None, 3, 334), (2.0, 4, 250)])
def test_slow_stiff_scan_caps_work_and_preserves_rest_microstep(work_factor, substeps, rest_steps):
    case = _case(scan=0.01, chemical=True, k=100.0)
    policy = ResolutionPolicy() if work_factor is None else ResolutionPolicy(max_work_factor=work_factor)
    plan = plan_cv_resolution([case], CONFIG, policy)
    assert plan.time_substeps == substeps
    assert plan.rest_dt_s == (0.001 * substeps,)
    assert plan.estimated_native_steps == substeps * (480 + rest_steps)
    assert plan.baseline_native_steps == 480 + 1000
    assert plan.estimated_work_ratio <= policy.max_work_factor
    assert plan.resolution_limited
    assert "chemical_timestep_target_unmet" in plan.cases[0].limiting_reasons
    assert plan.cases[0].required_time_substeps > plan.time_substeps


@pytest.mark.parametrize("work_factor, substeps", [(None, 1), (2.0, 2)])
def test_scan_without_rest_respects_default_headroom_or_explicit_budget(work_factor, substeps):
    case = _case(scan=0.01, chemical=True, k=100.0)
    case = replace(case, experiment=replace(case.experiment, rest_time_s=0.0))
    policy = ResolutionPolicy() if work_factor is None else ResolutionPolicy(max_work_factor=work_factor)
    plan = plan_cv_resolution([case], CONFIG, policy)
    assert plan.time_substeps == substeps
    assert plan.estimated_native_steps == substeps * 480
    assert plan.estimated_work_ratio == substeps
    assert plan.estimated_work_ratio <= policy.max_work_factor


def test_rest_interval_below_native_floor_cannot_claim_exact_step_budget():
    case = _case()
    case = replace(case, experiment=replace(case.experiment, rest_dt_s=1e-31))
    with pytest.raises(ValueError, match="native floor"):
        plan_cv_resolution([case], CONFIG)


def test_two_cycle_protocol_reserves_headroom_unless_explicitly_overridden():
    case = _case(scan=0.01, chemical=True, k=100.0, cycles=2)
    plan = plan_cv_resolution([case], CONFIG)
    assert plan.baseline_native_steps == 960 + 1000
    assert plan.time_substeps == 2
    assert plan.estimated_native_steps == 2 * (960 + 500)
    assert plan.estimated_work_ratio <= ResolutionPolicy().max_work_factor
    assert 3 * (960 + 334) > ResolutionPolicy().max_work_factor * plan.baseline_native_steps
    full_budget = plan_cv_resolution([case], CONFIG, ResolutionPolicy(max_work_factor=2.0))
    assert full_budget.time_substeps == 3
    assert full_budget.estimated_native_steps == 3 * (960 + 334)
    assert 4 * (960 + 250) > 2 * plan.baseline_native_steps


def test_default_budget_selects_three_substeps_for_two_cycle_coarser_sampling():
    case = _case(scan=0.01, chemical=True, k=100.0, cycles=2)
    case = replace(case, experiment=replace(case.experiment, points_per_segment=120))
    plan = plan_cv_resolution([case], CONFIG)
    assert plan.time_substeps == 3
    assert plan.estimated_native_steps == 2442
    assert plan.baseline_native_steps == 1480
    assert plan.estimated_work_ratio <= 1.8


def test_default_budget_can_still_allow_four_substeps_when_rest_dominates():
    case = _case(scan=0.01, chemical=True, k=100.0)
    case = replace(case, experiment=replace(case.experiment, points_per_segment=120))
    plan = plan_cv_resolution([case], CONFIG)
    assert plan.time_substeps == 4
    assert plan.estimated_work_ratio == pytest.approx(1960 / 1240)
    assert plan.estimated_work_ratio <= 1.8


@pytest.mark.parametrize("work_factor, expected", [(1.0, 1), (1.5, 2), (1.75, 3), (1.8, 3), (2.0, 4)])
def test_fractional_total_work_budgets_include_rounded_rest(work_factor, expected):
    case = _case(scan=0.01, chemical=True, k=100.0)
    plan = plan_cv_resolution([case], CONFIG, ResolutionPolicy(max_work_factor=work_factor))
    assert plan.time_substeps == expected
    assert plan.estimated_work_ratio <= work_factor
    assert plan.estimated_native_steps == expected * (480 + math.ceil(1000 / expected))


def test_fractional_work_budget_with_nonunit_original_substeps():
    case = _case(scan=0.01, chemical=True, k=100.0)
    case = replace(case, experiment=replace(case.experiment, rest_time_s=0.0))
    config = SimpleNamespace(**{**vars(CONFIG), "time_substeps": 2})
    plan = plan_cv_resolution([case], config, ResolutionPolicy(max_work_factor=1.5))
    assert plan.time_substeps == 3
    assert plan.estimated_work_ratio == 1.5


def test_explicit_substep_factor_can_limit_available_rest_budget():
    case = _case(scan=0.01, chemical=True, k=100.0)
    plan = plan_cv_resolution([case], CONFIG, ResolutionPolicy(max_time_substeps_factor=3,
                                                              max_work_factor=2.0))
    assert plan.time_substeps == 3


@pytest.mark.parametrize("chunk_field", ["chunk_size", "max_cases_per_solve"])
def test_heterogeneous_rest_budget_counts_actual_native_chunks(chunk_field):
    case = _case(scan=0.01, chemical=True, k=100.0)
    resting = replace(case, experiment=replace(case.experiment, rest_time_s=10.0))
    no_rest = replace(case, experiment=replace(case.experiment, rest_time_s=0.0))
    cases = [resting, *([no_rest] * 19)]
    unchunked = plan_cv_resolution(cases, CONFIG)
    config = SimpleNamespace(**{**vars(CONFIG), chunk_field: 1})
    chunked = plan_cv_resolution(cases, config)
    assert unchunked.time_substeps == 4
    assert chunked.time_substeps == 2
    assert chunked.baseline_native_steps == 20 * 480 + 10000
    assert chunked.estimated_native_steps == 2 * (20 * 480 + 5000)
    assert chunked.estimated_work_ratio <= ResolutionPolicy().max_work_factor
    assert 3 * (20 * 480 + 3334) > ResolutionPolicy().max_work_factor * chunked.baseline_native_steps
    full_budget = plan_cv_resolution(cases, config, ResolutionPolicy(max_work_factor=2.0))
    assert full_budget.time_substeps == 3
    assert full_budget.estimated_native_steps == 3 * (20 * 480 + 3334)
    assert 4 * (20 * 480 + 2500) > 2 * chunked.baseline_native_steps


def test_kinetics_scale_uses_concentration_order_and_stoichiometry():
    plan = plan_cv_resolution([_case(chemical=True, k=3.0, concentration=7.0)], CONFIG)
    # d[-2*(k*R**2-kb*P)]/d(R,P): absolute row sum = 4*k*C + 2*kb.
    assert plan.cases[0].chemical_rate_scale_per_s == pytest.approx(4 * 3 * 7 + 2 * 0.1)
    assert "nonlinear_scale_assumes_each_concentration_below_initial_total" in plan.cases[0].notes
    assert plan.time_substeps == CONFIG.time_substeps  # regular scans retain their schedule


def test_additional_species_do_not_change_the_generic_graph_estimate():
    case = _case(chemical=True)
    extra = replace(case.graph.states[0], id="spectator", initial=0.0)
    wider = replace(case, graph=replace(case.graph, states=(*case.graph.states, extra)))
    a, b = plan_cv_resolution([case], CONFIG), plan_cv_resolution([wider], CONFIG)
    assert a == b


def test_shared_mesh_satisfies_the_tightest_case_and_rounded_rest_caps():
    a = _case(scan=0.01, chemical=True)
    b = _case(scan=100.0)
    b = replace(b, experiment=replace(b.experiment, rest_time_s=0.731, rest_dt_s=0.0013))
    plan = plan_cv_resolution([a, b], CONFIG)
    rest_steps = math.ceil(max(c.experiment.rest_time_s / dt
                              for c, dt in zip((a, b), plan.rest_dt_s)))
    for case in (a, b):
        effective = case.experiment.rest_time_s / (rest_steps * plan.time_substeps)
        assert effective <= case.experiment.rest_dt_s / CONFIG.time_substeps
    assert plan.estimated_work_ratio <= ResolutionPolicy().max_work_factor
    assert all(d.local_spacing_ratio <= 0.20 * (1 + 1e-12) for d in plan.cases)


def test_extreme_stiffness_reports_unmet_spatial_target():
    plan = plan_cv_resolution([_case(chemical=True, k=1e100)], CONFIG)
    assert CONFIG.grid_growth_factor <= plan.grid_growth_factor <= 1.12
    assert "spatial_resolution_target_unmet" in plan.cases[0].limiting_reasons
    assert plan.cases[0].mesh_time_factor == 1.0
    assert plan.cases[0].effective_voltage_step_limit == ResolutionPolicy().voltage_step_limit
    assert plan.resolution_limited


def test_mesh_time_adjustment_stays_defined_when_stretch_exceeds_spacing_target():
    config = SimpleNamespace(**{**vars(CONFIG), "grid_growth_factor": 1.12})
    policy = ResolutionPolicy(near_surface_spacing_fraction=0.01)
    plan = plan_cv_resolution([_case(scan=100.0)], config, policy)
    diagnostic = plan.cases[0]
    assert diagnostic.mesh_time_factor == 1.0
    assert diagnostic.effective_voltage_step_limit == policy.voltage_step_limit
    assert "spatial_resolution_target_unmet" in diagnostic.limiting_reasons


def test_fractional_order_at_zero_does_not_produce_a_finite_bound():
    plan = plan_cv_resolution([_case(chemical=True, order=0.5)], CONFIG)
    diagnostic = plan.cases[0]
    assert diagnostic.chemical_rate_scale_per_s == math.inf
    assert diagnostic.required_time_substeps is None
    assert plan.grid_growth_factor == CONFIG.grid_growth_factor
    assert diagnostic.mesh_time_factor == 1.0
    assert diagnostic.effective_voltage_step_limit == ResolutionPolicy().voltage_step_limit
    assert "fractional_reaction_order_outside_calibration" in diagnostic.limiting_reasons
    assert plan.resolution_limited


@pytest.mark.parametrize("rate", [-1.0, math.nan, math.inf])
def test_invalid_kinetics_are_rejected(rate):
    with pytest.raises(ValueError, match="k_forward_per_s"):
        plan_cv_resolution([_case(chemical=True, k=rate)], CONFIG)


def test_candidate_range_is_explicit_and_never_certifies_a_solution():
    plan = plan_cv_resolution([_case(scan=1000.0)], CONFIG)
    assert "scan_rate_outside_candidate_calibration_range" in plan.cases[0].limiting_reasons


def test_coarse_voltage_schedule_reports_unmet_temporal_target():
    case = _case()
    case = replace(case, experiment=replace(case.experiment, points_per_segment=1))
    plan = plan_cv_resolution([case], CONFIG)
    diagnostic = plan.cases[0]
    assert plan.time_substeps == 4 * CONFIG.time_substeps
    assert diagnostic.voltage_step_number > 9.0
    assert diagnostic.required_time_substeps > plan.time_substeps
    assert "voltage_timestep_target_unmet" in diagnostic.limiting_reasons
    assert plan.resolution_limited


@pytest.mark.parametrize("rate", [0.01, 0.1, 1.0, 10.0, 100.0])
def test_voltage_resolution_adds_substeps_independently_of_scan_rate(rate):
    case = _case(scan=rate)
    case = replace(case, experiment=replace(case.experiment, points_per_segment=100))
    plan = plan_cv_resolution([case], CONFIG)
    assert plan.policy_version == "graph-scales-v5"
    assert plan.time_substeps == 2
    assert plan.cases[0].voltage_step_number <= ResolutionPolicy().voltage_step_limit
    assert plan.estimated_work_ratio <= ResolutionPolicy().max_work_factor
    assert plan.rest_dt_s == (0.002,)


def test_unresolved_rest_chemistry_is_visible_even_when_scan_is_resolved():
    case = _case(scan=100.0, chemical=True, k=100.0)
    case = replace(case, experiment=replace(case.experiment, rest_dt_s=0.1))
    plan = plan_cv_resolution([case], CONFIG)
    diagnostic = plan.cases[0]
    assert diagnostic.chemical_step_number < 1.0
    assert diagnostic.rest_step_cap_s == 0.1
    assert diagnostic.rest_chemical_step_number > 40.0
    assert "rest_chemical_timestep_target_unmet" in diagnostic.limiting_reasons
    assert plan.rest_dt_s == (0.1,)  # diagnostics do not change the calibrated candidate


def test_no_rest_has_zero_rest_step_number_even_with_singular_kinetics():
    case = _case(chemical=True, order=0.5)
    case = replace(case, experiment=replace(case.experiment, rest_time_s=0.0))
    plan = plan_cv_resolution([case], CONFIG)
    assert plan.cases[0].rest_step_cap_s == 0.0
    assert plan.cases[0].rest_chemical_step_number == 0.0


def test_rest_bound_stays_valid_when_chunking_removes_a_longer_rest_case():
    case = _case(scan=100.0, chemical=True, k=100.0)
    case = replace(case, experiment=replace(case.experiment, rest_dt_s=0.1))
    long_rest = replace(case, experiment=replace(case.experiment, rest_time_s=100.0,
                                                rest_dt_s=0.001))
    single = plan_cv_resolution([case], CONFIG)
    shared = plan_cv_resolution([case, long_rest], CONFIG)
    assert shared.cases[0].rest_step_cap_s == pytest.approx(single.cases[0].rest_step_cap_s, rel=1e-14)
    assert shared.cases[0].rest_chemical_step_number == pytest.approx(
        single.cases[0].rest_chemical_step_number, rel=1e-14)
    assert "rest_chemical_timestep_target_unmet" in shared.cases[0].limiting_reasons


def test_custom_policy_preview_matches_public_wrapper_settings():
    from cuEChem.sim.simulate import CudaCVRuntimeConfig, _apply_resolution_policy

    case = _case(scan=100.0)
    policy = ResolutionPolicy(near_surface_spacing_fraction=0.10)
    config = CudaCVRuntimeConfig(resolution_policy=policy)
    preview = plan_cv_resolution([case], config)
    _, selected_config, applied = _apply_resolution_policy([case], config)
    assert preview == applied
    assert selected_config.grid_growth_factor == preview.grid_growth_factor
    assert selected_config.time_substeps == preview.time_substeps
    assert preview.grid_growth_factor > plan_cv_resolution([case], CONFIG).grid_growth_factor


def test_nonuniform_output_schedule_is_rejected():
    a = _case()
    b = replace(a, experiment=replace(a.experiment, points_per_segment=120))
    with pytest.raises(ValueError, match="uniform"):
        plan_cv_resolution([a, b], CONFIG)


@pytest.mark.parametrize("kwargs", [{"max_work_factor": 3.0},
                                    {"max_time_substeps_factor": 2.0},
                                    {"max_time_substeps_factor": 0},
                                    {"max_time_substeps_factor": 5},
                                    {"max_time_substeps_factor": True},
                                    {"max_grid_growth_factor": 1.2}])
def test_policy_cannot_exceed_the_declared_cost_and_stretch_limits(kwargs):
    with pytest.raises(ValueError):
        ResolutionPolicy(**kwargs)
