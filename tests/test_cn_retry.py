"""CN refinement and terminal BE recovery keep each lane's state and time intact."""

from dataclasses import replace

import pytest
import torch

import cuEChem.sim as ce
from cuEChem.sim import cpu, native, simulate
from cuEChem.sim.batch import CVGraphBatchBuilder
from cuEChem.sim.driver import _NATIVE_STATS, build_native_inputs, simulate_cv_sparse


def _case(rate, *, quadratic=False):
    return ce.cv_graph_case_from_dict({
        "graph": {
            "states": [
                {"id": "A", "initial": 1.0, "diffusion_m2_per_s": 1e-9},
                {"id": "B", "initial": 0.0, "diffusion_m2_per_s": 1e-9},
            ],
            "events": [{
                "id": "C", "class": "chemical", "context": "bulk",
                "kinetics": "mass_action",
                "inputs": [{"state": "A", "nu": 2 if quadratic else 1,
                            "order": 2 if quadratic else 1}],
                "outputs": [{"state": "B"}],
                "parameters": {"k_forward_per_s": rate, "k_backward_per_s": 0.0},
            }],
        },
        "experiment": {"e_start_volt": 0.1, "e_vertex_volt": -0.1,
                       "scan_rate_v_per_s": 1.0, "points_per_segment": 1,
                       "cycles": 1, "rest_time_s": 0.0},
    })


def _batch(cases):
    return CVGraphBatchBuilder().build(cases).to_sparse_reaction_batch()


def _inputs(device, rates=(16.0,), *, depth=None, quadratic=False, dt=1.0):
    controls = {} if depth is None else {"cn_retry_depth": depth}
    inputs, _ = build_native_inputs(
        _batch([_case(rate, quadratic=quadratic) for rate in rates]),
        device=torch.device(device), grid_points=3, domain_factor=8.0,
        grid_growth_factor=1.0, time_substeps=1,
        domain_length_override=torch.full((len(rates),), 1e-4, dtype=torch.float64),
        startup_ramps=1, startup_grading_depth=0, **controls,
    )
    # Isolate the reaction ODE exactly. Positive physical diffusivities keep the
    # surface-map solves nonsingular; zero stencil coefficients remove diffusion
    # and the far-boundary source. A constant one-interval waveform fixes h=dt.
    return replace(
        inputs, voltages=inputs.voltages[:, :2].clone().fill_(0.1),
        dt=torch.full_like(inputs.dt, dt),
        lower_coeff=torch.zeros_like(inputs.lower_coeff),
        diag_coeff=torch.zeros_like(inputs.diag_coeff),
        upper_coeff=torch.zeros_like(inputs.upper_coeff),
    )


def _run(inputs):
    run = (native.simulate_sparse_cv_cuda if inputs.state0.is_cuda
           else native.simulate_sparse_cv_cpu)
    current, state, stats = run(inputs)
    counters = {name: int(stats[i]) for i, (_, name, _) in enumerate(_NATIVE_STATS)}
    # Count rejected CN attempts even when their BE recovery succeeds.
    assert counters["coupled_step_attempted_case_steps"] == (
        counters["coupled_step_accepted_case_steps"]
        + counters["coupled_step_rejected_case_steps"])
    assert counters["coupled_subdivision_max_depth_observed"] <= inputs.cn_retry_depth
    return current, state, counters


def _assert_linear_state(state, expected_a):
    expected = torch.tensor([[a, 1.0 - a] for a in expected_a],
                            dtype=state.dtype, device=state.device)
    torch.testing.assert_close(state, expected[:, None, :].expand_as(state),
                               rtol=2e-10, atol=2e-12)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_default_terminal_be_restarts_original_state_and_preserves_healthy_lane(device):
    inputs = _inputs(device, (16.0, 1.0))
    assert inputs.cn_retry_depth == 0
    current, state, counters = _run(inputs)
    # CN for z=16 has a negative A root and a clipped failed iterate. BE must
    # restart from A=1, giving 1/17; the successful z=1 lane keeps CN's 1/3.
    _assert_linear_state(state, [1.0 / 17.0, 1.0 / 3.0])
    assert torch.isfinite(current).all()
    assert counters["coupled_be_fallback_attempted_case_steps"] == 1
    assert counters["coupled_be_fallback_accepted_case_steps"] == 1
    assert counters["coupled_step_attempted_case_steps"] == 3
    assert counters["coupled_step_rejected_case_steps"] == 1
    assert counters["coupled_subdivision_retries"] == 0
    assert counters["coupled_subdivision_exhausted_case_steps"] == 0


def test_depth_two_refines_cn_then_uses_four_terminal_be_steps(device):
    current, state, counters = _run(_inputs(device, depth=2))
    # z=16, 8 and 4 all have negative CN roots. Four BE leaves of h/4
    # therefore give A=(1+4)^-4, without changing the elapsed interval.
    _assert_linear_state(state, [1.0 / 625.0])
    assert torch.isfinite(current).all()
    assert counters["coupled_subdivision_max_depth_observed"] == 2
    assert counters["coupled_subdivision_retries"] == 3
    assert counters["coupled_be_fallback_attempted_case_steps"] == 4
    assert counters["coupled_be_fallback_accepted_case_steps"] == 4
    assert counters["coupled_step_attempted_case_steps"] == 11
    assert counters["coupled_step_rejected_case_steps"] == 7


def test_cn_resumes_after_recovered_rest_interval(device):
    inputs = _inputs(device, (16.0,), dt=1.0 / 16.0)
    inputs = replace(inputs, rest_time_s=torch.ones_like(inputs.rest_time_s),
                     rest_dt_s=torch.ones_like(inputs.rest_dt_s))
    _, state, counters = _run(inputs)
    # Rest z=16 needs BE, then scan z=1 must return to CN: (1/17)*(1/3).
    # Accidentally retaining the recovery method would instead produce 1/34.
    _assert_linear_state(state, [1.0 / 51.0])
    assert counters["coupled_be_fallback_attempted_case_steps"] == 1
    assert counters["coupled_be_fallback_accepted_case_steps"] == 1
    assert counters["coupled_subdivision_retries"] == 0


def test_nonlinear_terminal_be_failure_respects_cap_and_refinement_recovers(device):
    def inputs(depth):
        # 2A -> B, q_A=-16 A^2. Four Newton iterations cannot resolve the
        # coarse BE step at the requested tolerance; smaller leaves can.
        return replace(_inputs(device, (8.0,), depth=depth, quadratic=True),
                       coupled_newton_max_iters=4, coupled_newton_min_iters=2,
                       coupled_newton_atol=1e-3, coupled_newton_rtol=0.0)

    current, state, counters = _run(inputs(0))
    assert torch.isnan(current).all() and torch.isnan(state).all()
    assert counters["coupled_be_fallback_attempted_case_steps"] == 1
    assert counters["coupled_be_fallback_accepted_case_steps"] == 0
    assert counters["coupled_subdivision_retries"] == 0
    assert counters["coupled_subdivision_exhausted_case_steps"] == 1

    current, state, counters = _run(inputs(2))
    assert torch.isfinite(current).all() and torch.isfinite(state).all()
    assert bool((state >= 0).all())
    assert counters["coupled_subdivision_retries"] > 0
    assert counters["coupled_be_fallback_accepted_case_steps"] > 0
    assert counters["coupled_subdivision_exhausted_case_steps"] == 0
    torch.testing.assert_close(state[:, :, 0] + 2 * state[:, :, 1],
                               torch.ones_like(state[:, :, 0]), rtol=0, atol=2e-10)


def test_startup_be_can_subdivide_below_the_same_cap_without_counting_fallback(device):
    # q_A=-A^2. Each of the two existing startup BE steps has h=1;
    # a two-iteration solve needs smaller children at this tolerance.
    inputs = replace(_inputs(device, (0.5,), depth=4, quadratic=True, dt=2.0),
                     startup_grading_depth=1, coupled_newton_max_iters=2,
                     coupled_newton_min_iters=2, coupled_newton_atol=1e-3,
                     coupled_newton_rtol=0.0)
    current, state, counters = _run(inputs)
    assert torch.isfinite(current).all() and torch.isfinite(state).all()
    assert counters["coupled_subdivision_retries"] > 0
    assert 0 < counters["coupled_subdivision_max_depth_observed"] <= 4
    assert counters["coupled_be_fallback_attempted_case_steps"] == 0
    assert counters["coupled_be_fallback_accepted_case_steps"] == 0
    assert counters["coupled_subdivision_exhausted_case_steps"] == 0
    # The exact ODE value is 1/3. Resolved BE approaches it from above.
    assert bool(((state[:, :, 0] > 1.0 / 3.0)
                 & (state[:, :, 0] < 0.5)).all())
    torch.testing.assert_close(state[:, :, 0] + 2 * state[:, :, 1],
                               torch.ones_like(state[:, :, 0]), rtol=0, atol=2e-10)


def test_exhausted_lane_does_not_quarantine_or_advance_healthy_lane(device):
    # With only one Newton iteration, no positive h here meets this tolerance.
    # The zero-rate lane is already an exact root and must remain untouched.
    inputs = replace(_inputs(device, (1.0, 0.0), depth=2),
                     coupled_newton_max_iters=1, coupled_newton_min_iters=1,
                     coupled_newton_atol=1e-12, coupled_newton_rtol=0.0)
    current, state, counters = _run(inputs)
    assert torch.isnan(current[0]).all() and torch.isnan(state[0]).all()
    assert torch.isfinite(current[1]).all()
    _assert_linear_state(state[1:], [1.0])
    assert counters["coupled_subdivision_max_depth_observed"] == 2
    assert counters["coupled_subdivision_exhausted_case_steps"] == 1
    assert counters["coupled_be_fallback_attempted_case_steps"] == 1
    assert counters["coupled_be_fallback_accepted_case_steps"] == 0
    if device == "cpu":
        *_, surface = native.simulate_sparse_cv_cpu_with_surface(inputs)
        assert torch.isnan(surface[0]).all()
        assert torch.isfinite(surface[1]).all()



@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("depth", [0, 2])
def test_cpu_cuda_terminal_recovery_agree(depth):
    reference = _run(_inputs("cpu", (16.0, 1.0), depth=depth))
    actual = _run(_inputs("cuda", (16.0, 1.0), depth=depth))
    for expected, measured in zip(reference[:2], actual[:2]):
        torch.testing.assert_close(measured.cpu(), expected, rtol=2e-10, atol=2e-12)
    for key in ("coupled_be_fallback_attempted_case_steps",
                "coupled_be_fallback_accepted_case_steps",
                "coupled_step_attempted_case_steps", "coupled_subdivision_retries",
                "coupled_subdivision_exhausted_case_steps"):
        assert actual[2][key] == reference[2][key]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_varying_electrode_retries_match_cpu_on_default_and_side_streams():
    cases = []
    for lane, rate in enumerate((8.0, 0.0)):
        cases.append(ce.cv_graph_case_from_dict({
            "graph": {
                "states": [{"id": name, "initial": float(name == "A"),
                            "diffusion_m2_per_s": 1e-9} for name in ("A", "R", "P")],
                "events": [
                    {"id": "E", "class": "electron_transfer", "context": "electrode",
                     "kinetics": "butler_volmer", "inputs": [{"state": "A"}],
                     "outputs": [{"state": "R"}],
                     "parameters": {"n_electrons": 1.0, "e0_volt": 0.0,
                                    "k0_m_per_s": 1e-7, "alpha": 0.5}},
                    {"id": "C", "class": "chemical", "context": "bulk",
                     "kinetics": "mass_action", "inputs": [{"state": "A", "nu": 2, "order": 2}],
                     "outputs": [{"state": "P"}],
                     "parameters": {"k_forward_per_s": rate, "k_backward_per_s": 0.0}},
                ],
            },
            "experiment": {"e_start_volt": 0.03 + 0.01 * lane,
                           "e_vertex_volt": -0.03 + 0.01 * lane,
                           "scan_rate_v_per_s": 0.01, "points_per_segment": 2,
                           "cycles": 1, "rest_time_s": 0.0},
        }))
    # h=1 s and q_A=-16 A^2 force depth-two CN retries before BE recovery.
    # Three substeps reuse voltage scratch after each recursive solve; real
    # diffusion and varying electrode potentials keep those endpoints observable.
    inputs, _ = build_native_inputs(
        _batch(cases), device=torch.device("cpu"), grid_points=9, domain_factor=8.0,
        grid_growth_factor=1.03, time_substeps=3,
        domain_length_override=torch.tensor([1e-3, 0.8e-3], dtype=torch.float64),
        startup_ramps=1, startup_grading_depth=0, cn_retry_depth=2,
    )
    reference = _run(inputs)
    assert reference[2]["coupled_subdivision_retries"] > 0
    assert reference[2]["coupled_subdivision_max_depth_observed"] == 2
    assert reference[2]["coupled_be_fallback_accepted_case_steps"] > 0
    assert reference[2]["coupled_subdivision_exhausted_case_steps"] == 0
    assert float(reference[0].abs().max()) > 1e-6
    cuda_inputs = replace(inputs, **{name: value.cuda() for name, value in vars(inputs).items()
                                    if isinstance(value, torch.Tensor)})
    default = _run(cuda_inputs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        streamed = _run(cuda_inputs)
    stream.synchronize()
    assert streamed[2] == default[2]
    for expected, actual, side in zip(reference[:2], default[:2], streamed[:2]):
        assert bool(torch.isfinite(actual).all())
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-10, atol=2e-12)
        torch.testing.assert_close(side, actual, rtol=0, atol=0)
    for key in ("coupled_subdivision_retries", "coupled_subdivision_max_depth_observed",
                "coupled_be_fallback_accepted_case_steps", "coupled_subdivision_exhausted_case_steps"):
        assert default[2][key] == reference[2][key]


@pytest.mark.parametrize("config_type", [ce.CpuCVProcessConfig, ce.CudaCVRuntimeConfig])
def test_retry_config_default_and_bounds(config_type):
    assert config_type().cn_retry_depth == 0
    for depth in (0, 2, 12):
        assert config_type(cn_retry_depth=depth).cn_retry_depth == depth


@pytest.mark.parametrize("config_type", [ce.CpuCVProcessConfig, ce.CudaCVRuntimeConfig])
@pytest.mark.parametrize("depth", [-1, 13, True, False, 2.0, "2"])
def test_retry_config_rejects_invalid_depth(config_type, depth):
    with pytest.raises(ValueError, match="cn_retry_depth"):
        config_type(cn_retry_depth=depth)


@pytest.mark.parametrize("entry", [build_native_inputs, simulate_cv_sparse])
@pytest.mark.parametrize("depth", [-1, 13, True])
def test_direct_python_entry_validates_retry_depth(entry, depth):
    with pytest.raises(ValueError, match="cn_retry_depth"):
        entry(_batch([_case(1.0)]), grid_points=3, domain_factor=8.0,
              grid_growth_factor=1.0, time_substeps=1, device=torch.device("cpu"),
              domain_length_override=None, cn_retry_depth=depth)


@pytest.mark.parametrize("depth", [-1, 13])
def test_native_entry_validates_retry_depth(device, depth):
    inputs = replace(_inputs(device), cn_retry_depth=depth)
    run = (native.simulate_sparse_cv_cuda if device == "cuda"
           else native.simulate_sparse_cv_cpu)
    with pytest.raises(RuntimeError, match="cn_retry_depth"):
        run(inputs)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_public_config_forwards_retry_depth_to_native_chunk(monkeypatch, backend):
    calls = []

    def capture(batch, **kwargs):
        calls.append(kwargs)
        return {"simulation_loop_backend": f"native_{backend}_full"}

    module = cpu if backend == "cpu" else simulate
    monkeypatch.setattr(module, "simulate_cv_sparse", capture)
    config_type = ce.CpuCVProcessConfig if backend == "cpu" else ce.CudaCVRuntimeConfig
    config = config_type(cn_retry_depth=2)
    batch = _batch([_case(1.0)])
    if backend == "cpu":
        cpu._run_native_cpu_chunk(batch, torch.ones(1), config)
    else:
        simulate._run_cv_sparse_cuda_native(
            batch, config=config, domain_length_override=torch.ones(1))
    assert len(calls) == 1
    assert calls[0]["cn_retry_depth"] == 2
