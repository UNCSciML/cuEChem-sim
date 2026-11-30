"""Public entry points apply one plan before their normal single solve."""
from dataclasses import replace

import pytest
import torch

import cuEChem.sim
from cuEChem.sim import cpu, simulate
from cuEChem.sim.mechanism import cv_graph_case_from_dict

def _case(scan=1.,chemical=False,k=10.):
    import json
    from pathlib import Path
    calls=json.loads((Path(__file__).parent/"data/simulator_regression.json").read_text())["calls"]
    payload=calls[1 if chemical else 0]["payloads"][0]
    payload["experiment"]["scan_rate_v_per_s"]=scan
    if chemical:
        payload["graph"]["events"][1]["parameters"]["k_forward_per_s"]=k
    return cv_graph_case_from_dict(payload)


def test_cuda_auto_plans_once_without_production_trial_runs(monkeypatch):
    calls=[]
    def native(batch, *, config):
        calls.append((batch,config))
        return {'sentinel':True}
    monkeypatch.setattr(simulate,'_simulate_cv_sparse_cuda_batch',native)
    case=_case(scan=100.)
    result=cuEChem.sim.simulate_cv_graph_batch([case],config=cuEChem.sim.CudaCVRuntimeConfig(
        resolution_policy=cuEChem.sim.ResolutionPolicy()))
    assert len(calls)==1
    assert result['resolution_plan'].grid_growth_factor>1.03
    assert calls[0][1].resolution_policy is None
    assert case.experiment.rest_dt_s==.001


@pytest.mark.parametrize('work_factor,substeps,rest_steps',[(None,3,334),(2.0,4,250)])
def test_cpu_auto_preserves_user_inputs_and_returns_limitations(monkeypatch,work_factor,substeps,rest_steps):
    import cuEChem.sim.native
    monkeypatch.setattr(cuEChem.sim.native,'cpu_backend_available',lambda:True)
    calls=[]
    def chunks(jobs,**kwargs):
        calls.extend(jobs)
        return [{'rest_steps':torch.tensor(rest_steps),'simulation_loop_backend':'native_cpu_full'}]
    monkeypatch.setattr(cpu,'_run_bounded_process_chunks',chunks)
    monkeypatch.setattr(cpu,'_combine_sparse_waveform_group_results',lambda groups,*a,**k:groups[0][1])
    case=_case(scan=.01,chemical=True,k=100.)
    case=replace(case,experiment=replace(case.experiment,cycles=2))
    policy=cuEChem.sim.ResolutionPolicy() if work_factor is None else cuEChem.sim.ResolutionPolicy(max_work_factor=work_factor)
    with pytest.warns(cuEChem.sim.ResolutionWarning,match='chemical_timestep_target_unmet'):
        result=cuEChem.sim.simulate_cv_graph_batch_processes([case],config=cuEChem.sim.CpuCVProcessConfig(
            resolution_policy=policy))
    assert len(calls)==1
    assert calls[0][2].time_substeps==substeps
    assert calls[0][0].rest_dt_s.tolist()==[.001*substeps]
    assert result['resolution_plan'].estimated_work_ratio<=policy.max_work_factor
    assert result['resolution_plan'].resolution_limited
    assert case.experiment.rest_dt_s==.001


def test_manual_mode_does_no_planning(monkeypatch):
    def forbidden(*a,**k):
        raise AssertionError('manual mode must not invoke planner')
    monkeypatch.setattr(simulate,'plan_cv_resolution',forbidden)
    monkeypatch.setattr(simulate,'_simulate_cv_sparse_cuda_batch',lambda *a,**k:{})
    assert cuEChem.sim.simulate_cv_graph_batch([_case()])=={}


@pytest.mark.parametrize('config_type',[cuEChem.sim.CudaCVRuntimeConfig,cuEChem.sim.CpuCVProcessConfig])
def test_resolution_policy_type_is_checked(config_type):
    with pytest.raises(TypeError,match='resolution_policy'):
        config_type(resolution_policy=True)


def test_production_protocol_defaults_and_explicit_one_cycle():
    case=_case()
    payload={"graph":{"states":[{"id":"A","initial":1.,"diffusion_m2_per_s":1e-9}],"events":[]},
        "experiment":{"e_start_volt":.5,"e_vertex_volt":-.5,"scan_rate_v_per_s":1.}}
    default=cuEChem.sim.cv_graph_case_from_dict(payload).experiment
    assert default.cycles==2 and default.rest_time_s==1.
    assert cuEChem.sim.CVExperiment(.5,-.5,1.).cycles==2
    payload["experiment"]["cycles"]=1
    assert cuEChem.sim.cv_graph_case_from_dict(payload).experiment.cycles==1
