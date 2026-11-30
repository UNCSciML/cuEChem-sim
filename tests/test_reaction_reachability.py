"""Inactive reaction support stays exactly zero without removing reachable products."""

from copy import deepcopy
from dataclasses import fields, replace

import pytest
import torch

from cuEChem.sim import cv_graph_case_from_dict, native
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import _fused_edge_ranges, _reaction_tables, build_native_inputs
from cuEChem.sim.mechanism import EDGE_ROLE_CODES, KINETICS_CODES


def _chemical(name, reactants, products, *, kf=0.7, kb=0.3):
    def participants(side):
        if isinstance(side, dict):
            return [{"state": state, "nu": coefficient, "order": coefficient}
                    for state, coefficient in side.items()]
        return deepcopy(side)

    return {
        "id": name, "class": "chemical", "context": "bulk", "kinetics": "mass_action",
        "inputs": participants(reactants), "outputs": participants(products),
        "parameters": {"k_forward_per_s": kf, "k_backward_per_s": kb},
    }


def _electrode(name, oxidized, reduced, *, k0=1e-4):
    return {
        "id": name, "class": "electron_transfer", "context": "electrode",
        "kinetics": "butler_volmer", "inputs": [{"state": oxidized}],
        "outputs": [{"state": reduced}],
        "parameters": {"n_electrons": 1.0, "e0_volt": 0.0,
                       "k0_m_per_s": k0, "alpha": 0.5},
    }


def _payload(initial, events, *, name="reachability", diffusion=None):
    if diffusion is None:
        diffusion = [1e-9 * (1 + 0.2 * index) for index in range(len(initial))]
    return {
        "name": name,
        "graph": {
            "name": name,
            "states": [{"id": f"S{index + 1}", "initial": value,
                        "diffusion_m2_per_s": diffusion[index]}
                       for index, value in enumerate(initial)],
            "events": events,
        },
        "experiment": {"e_start_volt": 0.04, "e_vertex_volt": -0.04,
                       "scan_rate_v_per_s": 2.0, "points_per_segment": 4,
                       "cycles": 1, "rest_time_s": 0.0},
    }


def _blocked(*, seed=0.0):
    # Historical 22920 topology: S2 alone cannot initiate any reaction.
    return _payload(
        [seed, 10.0, 0.0, 0.0],
        [_chemical("C1", {"S3": 2}, {"S1": 1, "S2": 1}, kf=6.6396e-10, kb=0.018388),
         _chemical("C2", {"S3": 1, "S4": 1}, {"S1": 1, "S2": 1},
                   kf=0.00062723, kb=2417.0),
         _electrode("E1", "S3", "S1"), _electrode("E2", "S4", "S1")],
        name="blocked_autocatalysis",
    )


def _partial():
    # S2/S3 react, but neither can supply the absent S1/S4 autocatalytic pair.
    return _payload(
        [0.0, 0.5, 1.0, 0.0],
        [_chemical("C_blocked", {"S1": 2}, {"S4": 1, "S2": 1}, kf=0.1, kb=3401.9),
         _electrode("E_blocked", "S1", "S4"),
         _chemical("C_active", {"S3": 1}, {"S2": 1}),
         _electrode("E_active", "S3", "S2")],
        name="partial_activity", diffusion=[1e-9, 1.2e-9, 1.4e-9, 9e-9],
    )


def _sparse(payloads):
    return CVGraphBatchBuilder().build(
        [cv_graph_case_from_dict(payload) for payload in payloads]
    ).to_sparse_reaction_batch()


def _inputs(sparse, device):
    return build_native_inputs(
        sparse, device=torch.device(device), grid_points=8, domain_factor=8.0,
        grid_growth_factor=1.03, time_substeps=1, domain_length_override=None,
        startup_ramps=1, startup_grading_depth=0, cn_retry_depth=0,
    )


def _run(inputs):
    run = native.simulate_sparse_cv_cuda if inputs.state0.is_cuda else native.simulate_sparse_cv_cpu
    return run(inputs)


def _event_names(sparse, event_indices):
    names = [name for case in sparse.event_ids for name in case]
    return [names[index] for index in event_indices.cpu().tolist()]


def _without_reachability_pruning(inputs, sparse):
    """Legacy inclusion lists form an independent numerical reference for active graphs."""
    device = inputs.state0.device
    chemical = sparse.event_rate_law_code.to(device) == KINETICS_CODES["mass_action"]
    interface = sparse.event_rate_law_code.to(device) == KINETICS_CODES["butler_volmer"]
    chemical_edges = chemical[inputs.edge_event]
    source = sparse.jac_source_edge.to(device)
    derivative = sparse.jac_deriv_edge.to(device)
    chemical_pairs = chemical[inputs.edge_event[source]]
    restored = {
        "all_ma_events": torch.where(chemical)[0],
        "active_interface_events": torch.where(interface)[0],
        "bv_interface_events": torch.where(interface)[0],
        "all_ma_edges": torch.where(chemical_edges)[0],
        "all_reactant_edges": torch.where(
            chemical_edges & (inputs.edge_role == EDGE_ROLE_CODES["reactant"]))[0],
        "all_product_edges": torch.where(
            chemical_edges & (inputs.edge_role == EDGE_ROLE_CODES["product"]))[0],
        "all_jac_source_edges": source[chemical_pairs],
        "all_jac_deriv_edges": derivative[chemical_pairs],
    }
    ranges = _fused_edge_ranges(
        {**restored, "event_case": inputs.event_case, "edge_event": inputs.edge_event}, device)
    return replace(inputs, **restored, **ranges)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_blocked_autocatalysis_has_exact_zero_current_and_absent_species(device):
    sparse = _sparse([_blocked()])
    inputs, _ = _inputs(sparse, device)
    for name in ("all_ma_events", "all_ma_edges", "all_reactant_edges", "all_product_edges",
                 "all_jac_source_edges", "all_jac_deriv_edges", "active_interface_events",
                 "bv_interface_events", "fused_reactant_edges", "fused_product_edges"):
        assert getattr(inputs, name).numel() == 0
    current, state, _ = _run(inputs)
    assert torch.isfinite(state).all()
    assert torch.count_nonzero(current).item() == 0
    assert torch.count_nonzero(state[:, :, [0, 2, 3]]).item() == 0
    torch.testing.assert_close(state[:, :, 1], torch.full_like(state[:, :, 1], 10.0),
                               rtol=0, atol=5e-12)


def test_partially_active_graph_matches_manual_reaction_removal(device):
    payload = _partial()
    reduced = deepcopy(payload)
    reduced["graph"]["events"] = [event for event in reduced["graph"]["events"]
                                  if event["id"].endswith("_active")]
    sparse = _sparse([payload])
    inputs, mesh = _inputs(sparse, device)
    reference, reference_mesh = _inputs(_sparse([reduced]), device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C_active"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E_active"]
    torch.testing.assert_close(mesh.domain_length, reference_mesh.domain_length, rtol=0, atol=0)
    # The fastest-diffusing, absent S4 still participates in domain sizing.
    expected_domain = 8 * torch.sqrt(9e-9 * mesh.times[:, -1])
    torch.testing.assert_close(mesh.domain_length, expected_domain, rtol=0, atol=0)
    actual = _run(inputs)
    expected = _run(reference)
    for measured, wanted in zip(actual[:2], expected[:2]):
        torch.testing.assert_close(measured, wanted, rtol=1e-12, atol=1e-13)
    assert torch.count_nonzero(actual[0]).item() > 0
    assert torch.count_nonzero(actual[1][:, :, [0, 3]]).item() == 0


def test_absent_products_and_reversed_event_order_reach_fixed_point(device):
    # Two chemical steps, one BV step, and another chemical step must propagate
    # through initially absent products despite reverse storage order.
    payload = _payload([1.0, 0.0, 0.0, 0.0, 0.0], [
        _chemical("C3", {"S4": 1}, {"S5": 1}, kf=1.0, kb=0.0),
        _electrode("E", "S3", "S4"),
        _chemical("C2", {"S2": 1}, {"S3": 1}, kf=1.0, kb=0.0),
        _chemical("C1", {"S1": 1}, {"S2": 1}, kf=1.0, kb=0.0),
    ])
    sparse = _sparse([payload])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C3", "C2", "C1"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E"]
    current, state, _ = _run(inputs)
    assert torch.isfinite(state).all()
    assert torch.count_nonzero(current).item() > 0
    assert (state[0].amax(dim=0) > 0).all()


def test_tiny_positive_seed_is_kept_without_a_concentration_threshold(device):
    sparse = _sparse([_blocked(seed=1e-30)])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C1", "C2"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E1", "E2"]
    assert inputs.state0[0, 0, 0].item() == 1e-30
    # A nonzero initial Faradaic response must not be silently converted to blank.
    current, _, _ = _run(replace(inputs, voltages=inputs.voltages[:, :1]))
    assert torch.count_nonzero(current).item() > 0


@pytest.mark.parametrize("kf,kb,kept", [(1.0, 0.0, False), (0.0, 1.0, True), (0.0, 0.0, False)])
def test_direction_specific_zero_rates_do_not_create_reachability(device, kf, kb, kept):
    sparse = _sparse([_payload([0.0, 1.0, 0.0], [
        _chemical("C", {"S1": 1}, {"S2": 1}, kf=kf, kb=kb),
        _electrode("E", "S1", "S3"),
    ])])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == (["C"] if kept else [])
    assert _event_names(sparse, inputs.active_interface_events) == (["E"] if kept else [])


def test_zero_bv_rate_cannot_unlock_downstream_reactions(device):
    sparse = _sparse([_payload([1.0, 0.0, 0.0], [
        _electrode("E_zero", "S1", "S2", k0=0.0),
        _chemical("C", {"S2": 1}, {"S3": 1}, kb=0.0),
    ])])
    inputs, _ = _inputs(sparse, device)
    assert inputs.active_interface_events.numel() == 0
    assert inputs.bv_interface_events.numel() == 0
    assert inputs.all_ma_events.numel() == 0


def test_bv_zero_edge_orders_still_require_a_present_endpoint(device):
    event = _electrode("E", "S1", "S2")
    event["inputs"][0]["order"] = 0.0
    event["outputs"][0]["order"] = 0.0
    sparse = _sparse([_payload([0.0, 0.0, 1.0], [event])])
    inputs, _ = _inputs(sparse, device)
    assert inputs.active_interface_events.numel() == 0


def test_nonfinite_bv_parameter_preserves_event_and_downstream_paths(device):
    event = _electrode("E_invalid", "S1", "S2")
    event["parameters"]["e0_volt"] = float("nan")
    sparse = _sparse([_payload([0.0, 0.0, 1.0, 0.0], [
        _chemical("C_downstream", {"S2": 1}, {"S4": 1}, kb=0.0), event,
    ])])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.active_interface_events) == ["E_invalid"]
    assert _event_names(sparse, inputs.bv_interface_events) == ["E_invalid"]
    assert _event_names(sparse, inputs.all_ma_events) == ["C_downstream"]
    assert torch.isnan(inputs.bv_params[0, 1])


@pytest.mark.parametrize("invalid_field", ["rate", "stoichiometry", "order"])
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_nonfinite_chemical_tables_are_retained_for_native_checks(device, invalid_field, invalid_value):
    # Even a zero-rate event must not disappear when its malformed table can
    # affect native numerical-health checks (for example, NaN stoichiometry * 0).
    event = _chemical("C_invalid", {"S1": 1}, {"S2": 1}, kf=0.0, kb=0.0)
    if invalid_field == "rate":
        event["parameters"]["k_forward_per_s"] = invalid_value
    else:
        event["inputs"][0]["nu" if invalid_field == "stoichiometry" else "order"] = invalid_value
    sparse = _sparse([_payload([0.0, 0.0, 0.0], [
        _electrode("E_downstream", "S2", "S3"), event,
    ])])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C_invalid"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E_downstream"]
    table = {"rate": inputs.mass_action_params, "stoichiometry": inputs.edge_stoich,
             "order": inputs.edge_order}[invalid_field]
    assert (~torch.isfinite(table)).any()
    for indices in (inputs.all_ma_edges, inputs.all_jac_source_edges, inputs.all_jac_deriv_edges):
        assert set(_event_names(sparse, inputs.edge_event[indices])) == {"C_invalid"}


def test_nonfinite_bulk_preserves_only_its_own_cases_reaction_paths(device):
    events = [_chemical("C", {"S1": 1}, {"S2": 1}, kb=0.0)]
    sparse = _sparse([
        _payload([0.0, 0.0, float("nan")], events, name="invalid_bulk"),
        _payload([0.0, 0.0, 1.0], events, name="finite_blocked_bulk"),
    ])
    inputs, _ = _inputs(sparse, device)
    assert inputs.all_ma_events.cpu().tolist() == [0]
    assert torch.isnan(inputs.bulk[0, 2])


@pytest.mark.parametrize("forward", [
    [{"state": "S1", "order": 0.5}],
    [{"state": "S1", "nu": 0.5, "order": 0.5},
     {"state": "S1", "nu": 0.5, "order": 0.5}],
    [{"state": "S1", "nu": 3.0, "order": 3.0}],
])
def test_non_elementary_floor_semantics_are_conservatively_retained(device, forward):
    sparse = _sparse([_payload([0.0, 0.0, 0.0], [
        _chemical("C_floor", forward, {"S2": 1}, kf=1.0, kb=0.0),
        _electrode("E_unlocked", "S2", "S3"),
    ])])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C_floor"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E_unlocked"]


def test_disabled_fractional_side_does_not_enable_blocked_elementary_reverse(device):
    sparse = _sparse([_payload([0.0, 0.0], [
        _chemical("C", [{"state": "S1", "order": 0.5}], {"S2": 1}, kf=0.0, kb=1.0),
    ])])
    inputs, _ = _inputs(sparse, device)
    assert inputs.all_ma_events.numel() == 0


def test_zero_order_participants_do_not_block_constant_rate_or_propagation(device):
    sparse = _sparse([_payload([0.0, 0.0, 0.0], [
        _chemical("C_zero_order", [{"state": "S1", "order": 0.0}],
                  {"S2": 1}, kf=1.0, kb=0.0),
        _electrode("E", "S1", "S3"),
    ])])
    inputs, _ = _inputs(sparse, device)
    assert _event_names(sparse, inputs.all_ma_events) == ["C_zero_order"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E"]


def test_fully_reachable_graph_is_bitwise_unchanged_from_unpruned_native_inputs(device):
    payload = _partial()
    for state in payload["graph"]["states"]:
        state["initial"] = 0.5
    # Modest chemistry keeps the short numerical comparison well conditioned.
    payload["graph"]["events"][0]["parameters"]["k_backward_per_s"] = 0.2
    sparse = _sparse([payload])
    inputs, _ = _inputs(sparse, device)
    legacy = _without_reachability_pruning(inputs, sparse)
    for field in fields(inputs):
        measured, reference = getattr(inputs, field.name), getattr(legacy, field.name)
        if isinstance(measured, torch.Tensor):
            assert torch.equal(measured, reference), field.name
        else:
            assert measured == reference, field.name
    actual, expected = _run(inputs), _run(legacy)
    for measured, reference in zip(actual, expected):
        assert torch.equal(measured, reference)


def test_mixed_batch_preserves_metadata_full_dimensions_and_each_case_mesh(device):
    small = _payload([1.0, 0.0], [_electrode("E_small", "S1", "S2")], name="small_active")
    payloads = [_blocked(), _partial(), small]
    sparse = _sparse(payloads)
    snapshot = {field.name: (getattr(sparse, field.name).clone()
                            if isinstance(getattr(sparse, field.name), torch.Tensor)
                            else getattr(sparse, field.name))
                for field in fields(sparse)}
    inputs, mesh = _inputs(sparse, device)
    assert sparse.num_cases == 3 and sparse.max_states == 4
    assert inputs.state0.shape == (3, 8, 4)
    assert _event_names(sparse, inputs.all_ma_events) == ["C_active"]
    assert _event_names(sparse, inputs.active_interface_events) == ["E_active", "E_small"]
    for name, original in snapshot.items():
        actual = getattr(sparse, name)
        if isinstance(original, torch.Tensor):
            assert torch.equal(actual, original), name
        else:
            assert actual == original, name
    for name in ("event_case", "event_param_row", "edge_event", "edge_state", "edge_role",
                 "edge_stoich", "edge_order", "bv_params", "mass_action_params"):
        assert torch.equal(getattr(inputs, name).cpu(), snapshot[name]), name
    together = _run(inputs)
    assert torch.count_nonzero(together[0][0]).item() == 0
    assert torch.count_nonzero(together[1][0, :, [0, 2, 3]]).item() == 0
    for lane, payload in enumerate(payloads):
        alone, alone_mesh = _inputs(_sparse([payload]), device)
        count = len(payload["graph"]["states"])
        torch.testing.assert_close(inputs.state0[lane, :, :count], alone.state0[0], rtol=0, atol=0)
        for name in ("voltages", "dt", "lower_coeff", "diag_coeff", "upper_coeff",
                     "boundary_a0", "boundary_a1", "boundary_a2"):
            torch.testing.assert_close(getattr(inputs, name)[lane], getattr(alone, name)[0],
                                       rtol=0, atol=0)
        torch.testing.assert_close(mesh.domain_length[lane], alone_mesh.domain_length[0],
                                   rtol=0, atol=0)
        individual = _run(alone)
        torch.testing.assert_close(together[0][lane], individual[0][0], rtol=2e-11, atol=2e-12)
        torch.testing.assert_close(together[1][lane, :, :count], individual[1][0],
                                   rtol=2e-11, atol=2e-12)
    for edge_list in (inputs.all_ma_edges, inputs.all_reactant_edges, inputs.all_product_edges,
                      inputs.all_jac_source_edges, inputs.all_jac_deriv_edges):
        assert set(_event_names(sparse, inputs.edge_event[edge_list])) == {"C_active"}
    for side in ("reactant", "product"):
        start = getattr(inputs, f"fused_{side}_edge_start")
        assert start.shape == (sparse.event_case.numel() + 1,)
        for event, name in enumerate([name for case in sparse.event_ids for name in case]):
            assert bool(start[event + 1] > start[event]) == (name == "C_active")


@pytest.mark.parametrize('field', ['temperature_kelvin', 'e_start_volt', 'e_vertex_volt'])
def test_nonfinite_experiment_keeps_native_error_path(device, field):
    sparse = _sparse([_blocked()])
    inputs, _ = _inputs(sparse, device)
    invalid = replace(sparse, **{field: torch.full_like(getattr(sparse, field), float('nan'))})
    tables = _reaction_tables(invalid, torch.device(device), inputs.bulk)
    assert tables['all_ma_events'].numel() == 2
    assert tables['bv_interface_events'].numel() == 2
