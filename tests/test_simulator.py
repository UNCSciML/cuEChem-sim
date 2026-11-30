"""Essential simulator tests: regression against stored currents, PDE physics, input validation."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import pytest
import torch

import cuEChem.sim as ce

FIXTURE = json.loads((Path(__file__).parent / "data" / "simulator_regression.json").read_text())
CALLS = {call["name"]: call for call in FIXTURE["calls"]}
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="requires CUDA")
REGRESSION_RTOL = 1.0e-12  # max |d| / peak |i| per lane; CPU-vendor noise is ~5e-14
CPU_CUDA_RTOL = 1.0e-10  # every fixture call has <= 8 lanes, so both routes solve the same Newton batch


@functools.cache
def _currents(name: str, device: str) -> torch.Tensor:
    call = CALLS[name]
    cases = [ce.cv_graph_case_from_dict(payload) for payload in call["payloads"]]
    if device == "cuda":
        result = ce.simulate_cv_graph_batch(cases, config=ce.CudaCVRuntimeConfig(**call["config"]))
    else:
        result = ce.simulate_cv_graph_batch_processes(cases, config=ce.CpuCVProcessConfig(**call["config"]))
    return result["current_density_a_per_m2"].detach().cpu()


def _assert_close(actual: torch.Tensor, expected, rtol: float) -> None:
    expected = torch.as_tensor(expected, dtype=torch.float64)
    assert actual.dtype == torch.float64 and actual.shape == expected.shape
    peak = expected.abs().amax(dim=1, keepdim=True)
    error = float(((actual - expected).abs() / peak).max())
    assert error <= rtol, f"max |d| / peak = {error:.3e} > {rtol:.0e}"


@pytest.mark.parametrize("name", CALLS)
def test_cpu_matches_reference(name):
    _assert_close(_currents(name, "cpu"), CALLS[name]["cpu_current"], REGRESSION_RTOL)


@needs_cuda
@pytest.mark.parametrize("name", CALLS)
def test_cuda_matches_reference(name):
    _assert_close(_currents(name, "cuda"), CALLS[name]["cuda_current"], REGRESSION_RTOL)


@needs_cuda
@pytest.mark.parametrize("name", CALLS)
def test_cpu_and_cuda_agree(name):
    _assert_close(_currents(name, "cuda"), _currents(name, "cpu"), CPU_CUDA_RTOL)


# PDE physics on CPU.  Lane 0: O + e- <-> R (k0 = 1 m/s); lane 1: k0 = 1e-3 m/s plus 2 R <-> P.  Equal D,
# c_bulk(O) = 1 mol/m^3, 1 s rest at 0.5 V, 0.5 -> -0.5 -> 0.5 V at 0.1 V/s.  Tolerances ~10x measured errors.
F, D, C_BULK, SCAN_RATE, TEMPERATURE = ce.FARADAY_CONSTANT, 1.0e-9, 1.0, 0.1, 298.15
PHYSICS_CONFIG = dict(grid_points=96, grid_growth_factor=1.02, time_substeps=2)
PPS = 200


def _payload(k0, chemistry=()):
    species = ["O", "R"] + (["P"] if chemistry else [])
    return {
        "graph": {
            "states": [{"id": s, "initial": C_BULK if s == "O" else 0.0, "diffusion_m2_per_s": D} for s in species],
            "events": [{"id": "E1", "class": "electron_transfer", "context": "electrode",
                        "kinetics": "butler_volmer", "inputs": [{"state": "O"}], "outputs": [{"state": "R"}],
                        "parameters": {"n_electrons": 1.0, "e0_volt": 0.0, "k0_m_per_s": k0, "alpha": 0.5}},
                       *chemistry],
        },
        "experiment": {"e_start_volt": 0.5, "e_vertex_volt": -0.5, "scan_rate_v_per_s": SCAN_RATE,
                       "points_per_segment": PPS, "temperature_kelvin": TEMPERATURE, "cycles": 1},
    }


DIMERIZATION = {"id": "C1", "class": "chemical", "context": "bulk", "kinetics": "mass_action",
                "inputs": [{"state": "R", "nu": 2.0}], "outputs": [{"state": "P"}],
                "parameters": {"k_forward_per_s": 10.0, "k_backward_per_s": 0.1}, "reversible": True}


@pytest.fixture(scope="module")
def physics():
    cases = [ce.cv_graph_case_from_dict(p) for p in (_payload(1.0), _payload(1.0e-3, [DIMERIZATION]))]
    return ce.simulate_cv_graph_batch_processes(cases, config=ce.CpuCVProcessConfig(**PHYSICS_CONFIG))


def test_redox_pair_is_conserved(physics):
    # Equal D: c_O + c_R diffuses with zero electrode flux, so it stays c_bulk.  Measured 5.0e-13.
    c = physics["final_state_mol_per_m3"][0]
    assert float((c[:, 0] + c[:, 1] - C_BULK).abs().max()) <= 5.0e-12 * C_BULK


def test_dimerization_conserves_electron_equivalents(physics):
    # 2 R <-> P conserves c_R + 2 c_P pointwise, so c_O + c_R + 2 c_P == c_bulk.  Measured 4.2e-14.
    c = physics["final_state_mol_per_m3"][1]
    assert float((c[:, 0] + c[:, 1] + 2.0 * c[:, 2] - C_BULK).abs().max()) <= 5.0e-13 * C_BULK


@pytest.mark.parametrize("lane, rtol", [(0, 2.0e-5), (1, 1.5e-3)])
def test_charge_balance(physics, lane, rtol):
    # Reduction-positive integral(i dt) == F * integral((c_R + 2 c_P) dx) at the end (rest adds ~exp(-19.5));
    # surface value = first node, zero R at the bulk boundary.  Measured 1.8e-6 (lane 0), 1.3e-4 (lane 1).
    c = physics["final_state_mol_per_m3"][lane]
    reduced = c[:, 1] + (2.0 * c[:, 2] if c.shape[1] > 2 else 0.0)
    x = physics["grid_x_m"][lane]
    xs = torch.cat([x.new_zeros(1), x, physics["domain_length_m"][lane].view(1)])
    profile = torch.cat([reduced[:1], reduced, reduced.new_zeros(1)])
    stored = F * float(torch.trapezoid(profile, xs))
    passed = float(torch.trapezoid(physics["current_density_a_per_m2"][lane], physics["times_s"][lane]))
    assert abs(stored - passed) <= rtol * abs(passed)


def test_randles_sevcik_peak(physics):
    # Reversible i_p = 0.4463 F c sqrt(F v D / (R T)); measured -0.18% at this mesh, so 2% is a 10x margin.
    expected = 0.4463 * F * C_BULK * math.sqrt(F * SCAN_RATE * D / (ce.GAS_CONSTANT * TEMPERATURE))
    peak = float(physics["current_density_a_per_m2"][0, : PPS + 1].max())
    assert abs(peak / expected - 1.0) <= 0.02


def test_invalid_mechanism_is_rejected():
    payload = _payload(1.0)
    payload["graph"]["events"][0]["outputs"] = [{"state": "missing"}]
    with pytest.raises(ce.GraphValidationError, match="undeclared output state"):
        ce.simulate_cv_graph_batch([ce.cv_graph_case_from_dict(payload)])


@pytest.mark.skipif(CUDA, reason="CUDA is available")
def test_production_entry_requires_cuda():
    with pytest.raises(ce.CudaCVUnavailableError):
        ce.simulate_cv_graph_batch([ce.cv_graph_case_from_dict(_payload(1.0))])
