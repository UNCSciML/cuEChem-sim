"""Pre-CV chemistry: analytic kinetics, health checks, and public simulation routes."""

from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import builtins
import math

import numpy as np
import pytest
import torch

from cuEChem import sim
from cuEChem.sim import cpu, native, simulate


chem_step = import_module("cuEChem.sim.chem_step_bef_CV")


def graph(*, nu=1, order=None, kf=2.0, kb=1.0, initial=(1.0, 0.0)):
    return sim.MechanismGraph(
        states=tuple(sim.StateNode(sid, initial=c, diffusion_m2_per_s=1e-9)
                     for sid, c in zip(("A", "B"), initial)),
        events=(sim.ReactionEvent(
            "C1", "chemical", "bulk", "mass_action",
            (sim.EventParticipant("A", nu=nu, order=order),),
            (sim.EventParticipant("B"),),
            {"k_forward_per_s": kf, "k_backward_per_s": kb},
        ),),
    )


def concentrations(model):
    if isinstance(model, sim.CVGraphCase):
        model = model.graph
    return np.array([state.initial for state in model.states])


@pytest.mark.parametrize("time", [0, .01, .5, 10])
@pytest.mark.parametrize("initial", [(1., 0.), (0., 1.)])
def test_reversible_first_order_and_reverse_initiation(time, initial):
    result = sim.chem_step_bef_CV(graph(initial=initial), time)
    a = 1 / 3 + (initial[0] - 1 / 3) * math.exp(-3 * time)
    np.testing.assert_allclose(concentrations(result), [a, 1 - a], atol=2e-10)


def test_second_order_and_stoichiometric_conservation():
    time = .7
    result = sim.chem_step_bef_CV(graph(nu=2), time)
    root = math.sqrt(17)
    positive, negative = (-1 + root) / 8, (-1 - root) / 8
    ratio = (1 - positive) / (1 - negative) * math.exp(-root * time)
    a = (positive - ratio * negative) / (1 - ratio)
    np.testing.assert_allclose(concentrations(result), [a, (1 - a) / 2], atol=2e-10)


@pytest.mark.parametrize("order", [1.0, .5])
def test_order_is_independent_of_stoichiometry(order):
    # 2 A -> B with r = .2 A**order, so dA/dt = -.4 A**order.
    result = sim.chem_step_bef_CV(graph(nu=2, order=order, kf=.2, kb=0), .5)
    a = math.exp(-.2) if order == 1 else (1 - .1) ** 2
    np.testing.assert_allclose(concentrations(result), [a, (1 - a) / 2], atol=2e-10)


def test_missing_backward_rate_is_zero():
    model = graph()
    model.events[0].parameters.pop("k_backward_per_s")
    a = math.exp(-2)
    np.testing.assert_allclose(concentrations(sim.chem_step_bef_CV(model, 1)),
                               [a, 1 - a], atol=2e-10)


@pytest.mark.parametrize("split", [False, True])
def test_general_orders_follow_native_concentration_floor(split):
    model = graph(order=.5, kf=1., kb=0., initial=(1e-14, 0.))
    time = 1e-10
    if split:
        # Two fractional edges still use the native floor, even though their
        # summed exponent is an integer. Net stoichiometry remains one A.
        model = replace(model, events=(replace(model.events[0], inputs=(
            sim.EventParticipant("A", nu=.5, order=.5),
            sim.EventParticipant("A", nu=.5, order=.5),
        )),))
        time = 1e-4
    result = sim.chem_step_bef_CV(model, time)
    # The concentration stays below the 1e-12 floor throughout the interval.
    np.testing.assert_allclose(concentrations(result), [9.9e-15, 1e-16], rtol=1e-8, atol=1e-25)


def test_chain_inaccessible_reactions_and_electrode_exclusion():
    model = graph(kf=1, kb=0)
    model = replace(model, states=(*model.states,
        sim.StateNode("C", initial=0., diffusion_m2_per_s=1e-9),
        sim.StateNode("D", initial=0., diffusion_m2_per_s=1e-9)), events=(
        sim.ReactionEvent("C2", "chemical", "bulk", "mass_action",
                         (sim.EventParticipant("B"),), (sim.EventParticipant("C"),),
                         {"k_forward_per_s": 1.}),
        *model.events,
        sim.ReactionEvent("E1", "electron_transfer", "electrode", "butler_volmer",
                         (sim.EventParticipant("C"),), (sim.EventParticipant("D"),),
                         {"n_electrons": 1, "e0_volt": 0, "k0_m_per_s": 1, "alpha": .5}),
    ))
    values = concentrations(sim.chem_step_bef_CV(model, 1))
    np.testing.assert_allclose(values, [math.exp(-1), math.exp(-1), 1 - 2 * math.exp(-1), 0],
                               atol=2e-10)
    # Both reactants are required for A + B -> C.
    unavailable = replace(model.events[0], inputs=(sim.EventParticipant("A"), sim.EventParticipant("B")))
    model = replace(model, events=(unavailable,))
    assert sim.chem_step_bef_CV(model, 1) == model


def test_stiff_small_scale_and_continuation():
    model = graph(kf=1e6, initial=(1e-20, 0.))
    values = concentrations(sim.chem_step_bef_CV(model, 1)) / 1e-20
    np.testing.assert_allclose(values, [1 / 1000001, 1000000 / 1000001], rtol=1e-7)
    first = sim.chem_step_bef_CV(graph(), .5)
    continued = sim.chem_step_bef_CV(first, .5)
    np.testing.assert_allclose(concentrations(continued), concentrations(sim.chem_step_bef_CV(graph(), 1)),
                               atol=2e-10)


def test_identity_copy_and_zero_wait():
    model = sim.CVGraphCase(graph(), sim.CVExperiment(.5, -.5, 1, rest_time_s=.3))
    before = deepcopy(model)
    result = sim.chem_step_bef_CV(model, 1)
    assert model == before and result.experiment == model.experiment
    result.graph.events[0].parameters["k_forward_per_s"] = 77
    assert model == before
    assert sim.chem_step_bef_CV(graph(initial=(0., 0.)), 1) == graph(initial=(0., 0.))
    assert sim.chem_step_bef_CV(model) == model
    no_chem = replace(model.graph, events=())
    assert sim.chem_step_bef_CV(no_chem, 1) == no_chem


def test_nonzero_wait_does_not_import_scipy(monkeypatch):
    original_import = builtins.__import__

    def without_scipy(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise AssertionError("chemical waiting must not require SciPy")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_scipy)
    result = sim.chem_step_bef_CV(graph(), .5)
    a = 1 / 3 + 2 / 3 * math.exp(-1.5)
    np.testing.assert_allclose(concentrations(result), [a, 1 - a], atol=2e-10)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_wait(value):
    with pytest.raises(ValueError, match="waiting_time_s"):
        sim.chem_step_bef_CV(graph(), value)


@pytest.mark.parametrize("field,value", [("initial", -1), ("nu", -1), ("order", -1),
                                          ("kf", -1), ("kb", float("nan"))])
def test_invalid_chemistry(field, value):
    model = graph(**({"initial": (value, 0)} if field == "initial" else {field: value}))
    with pytest.raises(ValueError):
        sim.chem_step_bef_CV(model, 1)


@pytest.mark.parametrize("options", [{"atol": 0}, {"rtol": float("inf")}, {"rtol": 0}])
def test_invalid_tolerances(options):
    with pytest.raises(ValueError):
        sim.chem_step_bef_CV(graph(), 1, **options)


def test_step_budget_bounds_failure():
    with pytest.raises(sim.ChemicalIntegrationError):
        sim.chem_step_bef_CV(graph(kf=1e6), 10, max_steps=1)


def test_overflowing_scaled_rates_fail_explicitly():
    with pytest.raises(sim.ChemicalIntegrationError):
        sim.chem_step_bef_CV(graph(nu=2, kf=1e308, initial=(1e308, 0.)), 1)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_public_routes_wait_before_planning_and_compilation(monkeypatch, backend):
    model = sim.CVGraphCase(graph(), sim.CVExperiment(.5, -.5, 1, rest_time_s=.3))
    captured = []
    requested_devices = []

    def prepare_wait(cases, waiting_time_s, *, device=None, cache=None):
        # Exercise real chemistry on CPU while inspecting routing. This test's
        # mocked native CUDA backend must also work in CPU-only CI.
        requested_devices.append(str(device))
        return chem_step._prepare_chemical_wait(cases, waiting_time_s, device="cpu", cache=cache)

    def planning(cases, config):
        captured.extend(cases)
        return cases, config, None
    if backend == "cuda":
        monkeypatch.setattr(simulate, "_prepare_chemical_wait", prepare_wait)
        monkeypatch.setattr(simulate, "_apply_resolution_policy", planning)
        monkeypatch.setattr(simulate, "_simulate_cv_sparse_cuda_batch", lambda batch, **kwargs: {})
        runner = sim.simulate_cv_graph_batch
    else:
        monkeypatch.setattr(cpu, "_prepare_chemical_wait", prepare_wait)
        monkeypatch.setattr(cpu, "_apply_resolution_policy", planning)
        monkeypatch.setattr(native, "cpu_backend_available", lambda: True)
        monkeypatch.setattr(cpu, "_run_bounded_process_chunks", lambda *args, **kwargs: [
            {"simulation_loop_backend": "native_cpu_full", "rest_steps": 1}])
        monkeypatch.setattr(cpu, "_combine_sparse_waveform_group_results", lambda groups, *a, **k: groups[0][1])
        runner = sim.simulate_cv_graph_batch_processes
    runner([model], waiting_time_s=.5)
    assert requested_devices == [backend]
    expected_a = 1 / 3 + 2 / 3 * math.exp(-1.5)
    np.testing.assert_allclose(concentrations(captured[0]), [expected_a, 1 - expected_a], atol=2e-10)
    assert captured[0].experiment == model.experiment
    assert concentrations(model).tolist() == [1, 0]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_native_cv_matches_analytically_prepared_case(backend):
    model = graph()
    electrode = sim.ReactionEvent("E1", "electron_transfer", "electrode", "butler_volmer",
        (sim.EventParticipant("A"),), (sim.EventParticipant("B"),),
        {"n_electrons": 1, "e0_volt": 0, "k0_m_per_s": 1e-4, "alpha": .5})
    model = replace(model, events=(*model.events, electrode))
    case = sim.CVGraphCase(model, sim.CVExperiment(.3, -.3, 2, cycles=1,
                                                 points_per_segment=30, rest_time_s=.02))
    a = 1 / 3 + 2 / 3 * math.exp(-1.5)
    expected = replace(case, graph=replace(model, states=(
        replace(model.states[0], initial=a), replace(model.states[1], initial=1-a))))
    if backend == "cpu":
        runner, config = sim.simulate_cv_graph_batch_processes, sim.CpuCVProcessConfig(grid_points=32)
    else:
        runner, config = sim.simulate_cv_graph_batch, sim.CudaCVRuntimeConfig(grid_points=32)
    result = runner([case], config=config, waiting_time_s=.5)
    reference = runner([expected], config=config)
    torch.testing.assert_close(result["current_density_a_per_m2"], reference["current_density_a_per_m2"],
                               atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(result["final_state_mol_per_m3"], reference["final_state_mol_per_m3"],
                               atol=1e-9, rtol=1e-8)
