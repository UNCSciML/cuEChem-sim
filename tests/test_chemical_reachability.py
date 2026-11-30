"""Chemical waiting preserves exact dormant species without suppressing real sources."""

from dataclasses import replace
from importlib import import_module
import math

import pytest
import torch

from cuEChem import sim


chem_step = import_module("cuEChem.sim.chem_step_bef_CV")


def chemical(name, inputs, outputs, *, kf=1., kb=0.):
    def participants(values):
        return tuple(sim.EventParticipant(value) if isinstance(value, str) else value
                     for value in values)

    return sim.ReactionEvent(
        name, "chemical", "bulk", "mass_action", participants(inputs), participants(outputs),
        {"k_forward_per_s": kf, "k_backward_per_s": kb},
    )


def graph(initial, events):
    return sim.MechanismGraph(
        tuple(sim.StateNode(name, initial=value, diffusion_m2_per_s=1e-9)
              for name, value in initial.items()), tuple(events),
    )


def partially_active_graph():
    return graph({"X": 0., "R": 10., "P": 1., "Y": 0., "Q": 0.}, (
        chemical("dormant", ("X", "R"), (sim.EventParticipant("Y", nu=2),), kb=3.),
        chemical("live", ("P",), ("Q",)),
        # Electrode reactions cannot supply X during homogeneous chemical waiting.
        sim.ReactionEvent(
            "E", "electron_transfer", "electrode", "butler_volmer",
            (sim.EventParticipant("R"),), (sim.EventParticipant("X"),),
            {"n_electrons": 1, "e0_volt": 0., "k0_m_per_s": 1., "alpha": .5},
        ),
    ))


def test_partly_active_preparation_removes_dormant_jacobian_columns():
    prepared = chem_step._prepare_graph(partially_active_graph(), 0, .3)
    assert prepared is not None
    assert len(prepared.directions) == 1
    assert all(direction[i] == 0 and order[i] == 0
               for direction, order in zip(prepared.directions, prepared.orders)
               for i in (0, 3))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_chemical_wait_keeps_dormant_species_exact_with_live_chemistry(device):
    model = partially_active_graph()
    result = sim.chem_step_bef_CV(model, .3, device=device)
    values = {state.id: state.initial for state in result.states}
    assert values["X"] == values["Y"] == 0.
    assert values["R"] == 10.
    assert values["P"] == pytest.approx(math.exp(-.3), abs=2e-10)
    assert values["Q"] == pytest.approx(1 - math.exp(-.3), abs=2e-10)
    assert result.events == model.events
    assert [state.initial for state in model.states] == [0., 10., 1., 0., 0.]


def test_fully_blocked_chemical_wait_preserves_input_without_integration(monkeypatch):
    model = partially_active_graph()
    model = replace(model, events=(model.events[0], model.events[2]))

    def unexpected_integration(*args, **kwargs):
        raise AssertionError("blocked chemical directions must not enter the implicit solve")

    monkeypatch.setattr(chem_step, "_integrate_chunk", unexpected_integration)
    assert sim.chem_step_bef_CV(model, 10.) == model


@pytest.mark.parametrize("seed", [1e-26, math.ulp(0.)])
def test_any_nonzero_seed_retains_autocatalytic_chemistry(seed):
    model = partially_active_graph()
    model = replace(model, states=(replace(model.states[0], initial=seed), *model.states[1:]))
    prepared = chem_step._prepare_graph(model, 0, 1.)
    assert prepared is not None
    assert len(prepared.directions) == 3


@pytest.mark.parametrize("source_rate, expected_sides", [(0., 0), (math.ulp(0.), 2)])
def test_exact_zero_rate_blocks_chain_but_any_positive_rate_keeps_it(source_rate, expected_sides):
    model = graph({"A": 1., "B": 0., "C": 0.}, (
        chemical("downstream", ("B",), ("C",)),
        chemical("source", ("A",), ("B",), kf=source_rate),
    ))
    prepared = chem_step._prepare_graph(model, 0, 1.)
    assert (0 if prepared is None else len(prepared.directions)) == expected_sides


@pytest.mark.parametrize("inputs", [
    (sim.EventParticipant("X", order=.5),),
    (sim.EventParticipant("X", order=3.),),
    (sim.EventParticipant("X", nu=.5, order=.5),
     sim.EventParticipant("X", nu=.5, order=.5)),
])
def test_general_order_floor_sources_and_their_downstream_reactions_are_retained(inputs):
    model = graph({"X": 0., "Y": 0., "Z": 0.}, (
        chemical("downstream", ("Y",), ("Z",)),
        chemical("floor_source", inputs, ("Y",)),
    ))
    prepared = chem_step._prepare_graph(model, 0, 1.)
    assert prepared is not None
    assert len(prepared.directions) == 2
    assert prepared.elementary == [True, False]


def test_zero_order_source_and_equilibrium_cancellation_are_not_pruned():
    source = graph({"X": 0., "Y": 0.}, (
        chemical("source", (sim.EventParticipant("X", order=0.),), ("Y",)),
    ))
    prepared_source = chem_step._prepare_graph(source, 0, 1.)
    assert prepared_source is not None and len(prepared_source.directions) == 1
    equilibrium = graph({"X": 1., "Y": 1.}, (
        chemical("equilibrium", ("X",), ("Y",), kb=1.),
    ))
    prepared_equilibrium = chem_step._prepare_graph(equilibrium, 0, 1.)
    assert prepared_equilibrium is not None and len(prepared_equilibrium.directions) == 2
