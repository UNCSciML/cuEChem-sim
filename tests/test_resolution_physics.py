"""Analytic CV physics for a mixed batch at the proposed scan-rate extremes."""
import math

import torch

import cuEChem.sim


def test_auto_reversible_cv_at_slow_regular_and_fast_rates():
    rates=(.01,1.,100.)
    cases=[]
    for rate in rates:
        cases.append(cuEChem.sim.cv_graph_case_from_dict({
            'graph':{'states':[
                {'id':'O','initial':1.,'diffusion_m2_per_s':1e-9},
                {'id':'R','initial':0.,'diffusion_m2_per_s':1e-9}],
                'events':[{'id':'E','class':'electron_transfer','context':'electrode',
                    'kinetics':'butler_volmer','inputs':[{'state':'O'}],
                    'outputs':[{'state':'R'}],'parameters':{'n_electrons':1.,
                        'e0_volt':0.,'k0_m_per_s':1.,'alpha':.5}}]},
            'experiment':{'e_start_volt':.5,'e_vertex_volt':-.5,
                'scan_rate_v_per_s':rate,'points_per_segment':240}}))
    result=cuEChem.sim.simulate_cv_graph_batch_processes(cases,config=cuEChem.sim.CpuCVProcessConfig(
        resolution_policy=cuEChem.sim.ResolutionPolicy()))
    current=result['current_density_a_per_m2']
    assert current.shape==(3,4*240+1)
    assert result['rest_time_s'].tolist()==[1.,1.,1.]
    assert torch.isfinite(current).all()
    assert int(result['coupled_subdivision_exhausted_case_steps'])==0
    for row,rate in enumerate(rates):
        expected=.4463*cuEChem.sim.FARADAY_CONSTANT*math.sqrt(
            cuEChem.sim.FARADAY_CONSTANT*rate*1e-9/(cuEChem.sim.GAS_CONSTANT*298.15))
        peak=float(current[row,:241].max())
        assert abs(peak/expected-1)<.02
    # Offline refinement checks cover the full two-cycle trajectory;
    # the first peak has an analytic oracle.
    assert torch.isfinite(current[:,480:721]).all()
    state=result['final_state_mol_per_m3']
    assert float((state.sum(-1)-1).abs().max())<1e-10
    assert float(state.min())>-1e-10
