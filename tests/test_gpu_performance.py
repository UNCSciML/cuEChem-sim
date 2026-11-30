"""Numerical coverage for fused CUDA rate/Crank-Nicolson assembly and state reuse."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import cuEChem.sim as ce
from cuEChem.sim import native
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import build_native_inputs


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('species,nodes', [(1, 1), (2, 1), (2, 17), (3, 33), (5, 33), (8, 33), (16, 17)])
def test_electrode_only_matches_cpu_across_solver_shapes(species, nodes):
    cases = []
    for lane in range(3):
        payload = {
            'graph': {
                'states': [
                    {'id': f'S{i}', 'initial': 1.0 + lane if i == 0 else 0.0,
                     'diffusion_m2_per_s': (1.0 + 0.1 * i) * 1e-9}
                    for i in range(species)
                ],
                'events': [
                    {'id': f'E{i}', 'class': 'electron_transfer', 'context': 'electrode',
                     'kinetics': 'butler_volmer', 'inputs': [{'state': f'S{i}'}],
                     'outputs': [{'state': f'S{i+1}'}],
                     'parameters': {'n_electrons': 1.0, 'e0_volt': 0.3 * (i + 1) / species - 0.15,
                                    'k0_m_per_s': 1e-4 * (lane + 1), 'alpha': 0.3 + 0.1 * lane}}
                    for i in range(species - 1)
                ],
            },
            'experiment': {'e_start_volt': 0.5, 'e_vertex_volt': -0.3,
                           'scan_rate_v_per_s': 0.1 * 10**lane, 'points_per_segment': 12,
                           'temperature_kelvin': 280.0 + 20.0 * lane,
                           'rest_time_s': 0.01 * lane, 'rest_dt_s': 0.005},
        }
        cases.append(ce.cv_graph_case_from_dict(payload))
    config = dict(grid_points=nodes, grid_growth_factor=1.03, time_substeps=2)
    cpu = ce.simulate_cv_graph_batch_processes(cases, config=ce.CpuCVProcessConfig(**config))
    gpu = ce.simulate_cv_graph_batch(cases, config=ce.CudaCVRuntimeConfig(**config))
    for key in ('current_density_a_per_m2', 'final_state_mol_per_m3'):
        expected = cpu[key]
        actual = gpu[key].cpu()
        scale = expected.abs().reshape(3, -1).amax(1).clamp_min(1e-12)
        error = (actual-expected).abs().reshape(3, -1).amax(1) / scale
        assert bool(torch.isfinite(actual).all())
        assert float(error.max()) < 1e-9, (key, error)
    assert int(gpu['native_full_loop_steps']) == int(cpu['native_full_loop_steps'])
    assert int(gpu['native_block_solve_calls']) == int(cpu['native_block_solve_calls'])
    assert int(gpu['linear_solve_total_systems']) == int(cpu['linear_solve_total_systems'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('coupled', [False, True])
def test_mixed_rest_schedules_match_cpu_with_three_substeps(coupled):
    cases = []
    for lane, (rate, rest_time, rest_cap) in enumerate([
        (0.03, 0.0, 0.002), (1.0, 0.004, 0.002), (30.0, 0.009, 0.004),
    ]):
        events = [{
            'id': 'E', 'class': 'electron_transfer', 'context': 'electrode',
            'kinetics': 'butler_volmer', 'inputs': [{'state': 'A'}],
            'outputs': [{'state': 'B'}],
            'parameters': {'n_electrons': 1.0, 'e0_volt': 0.0,
                           'k0_m_per_s': 1e-4, 'alpha': 0.5},
        }]
        if coupled:
            events.append({
                'id': 'C', 'class': 'chemical', 'context': 'bulk',
                'kinetics': 'mass_action', 'inputs': [{'state': 'B'}],
                'outputs': [{'state': 'A'}],
                'parameters': {'k_forward_per_s': 0.2, 'k_backward_per_s': 0.05},
            })
        cases.append(ce.cv_graph_case_from_dict({
            'graph': {
                'states': [
                    {'id': 'A', 'initial': 1.0 + 0.5 * lane, 'diffusion_m2_per_s': 1e-9},
                    {'id': 'B', 'initial': 0.0, 'diffusion_m2_per_s': 1.2e-9},
                ],
                'events': events,
            },
            'experiment': {
                'e_start_volt': 0.1, 'e_vertex_volt': -0.1,
                'scan_rate_v_per_s': rate, 'points_per_segment': 3,
                'rest_time_s': rest_time, 'rest_dt_s': rest_cap,
            },
        }))
    config = dict(grid_points=5, grid_growth_factor=1.03, time_substeps=3,
                  startup_ramps=2, startup_grading_depth=2)
    cpu = ce.simulate_cv_graph_batch_processes(cases, config=ce.CpuCVProcessConfig(**config))
    gpu = ce.simulate_cv_graph_batch(cases, config=ce.CudaCVRuntimeConfig(**config))
    for key in ('current_density_a_per_m2', 'final_state_mol_per_m3'):
        torch.testing.assert_close(gpu[key].cpu(), cpu[key], rtol=1e-9, atol=1e-11)
        assert bool(torch.isfinite(gpu[key]).all())
    for key in ('rest_dt_s', 'times_s'):
        torch.testing.assert_close(gpu[key].cpu(), cpu[key], rtol=0, atol=0)
    assert int(gpu['rest_steps']) == int(cpu['rest_steps']) == 3
    assert int(gpu['native_full_loop_steps']) == int(cpu['native_full_loop_steps'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('rest_time', [0.0, 0.01])
def test_boundary_solve_reports_singular_case_during_scan_or_rest(rest_time):
    case = ce.cv_graph_case_from_dict({
        'graph': {
            'states': [{'id': 'A', 'initial': 1.0, 'diffusion_m2_per_s': 1e-9}],
            'events': [],
        },
        'experiment': {
            'e_start_volt': 0.1, 'e_vertex_volt': -0.1,
            'scan_rate_v_per_s': 1.0, 'points_per_segment': 1,
            'rest_time_s': rest_time, 'rest_dt_s': 0.01,
        },
    })
    batch = CVGraphBatchBuilder().build([case, case]).to_sparse_reaction_batch()
    inputs, _ = build_native_inputs(
        batch, device=torch.device('cuda'), grid_points=3,
        domain_factor=8.0, grid_growth_factor=1.0, time_substeps=1,
        domain_length_override=None, startup_ramps=1, startup_grading_depth=0,
    )
    # The native API must preserve the linalg error and its batch index when
    # the boundary matrix is singular, including after deferred error checks.
    boundary_a0 = inputs.boundary_a0.clone()
    boundary_a0[1] = 0.0
    inputs = replace(inputs, boundary_a0=boundary_a0)
    with pytest.raises(torch.linalg.LinAlgError, match=r'Batch element 1.*singular'):
        native.simulate_sparse_cv_cuda(inputs)
