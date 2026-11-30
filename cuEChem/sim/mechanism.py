"""Mechanism graph data model, payload parsing, and graph validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .constants import DEFAULT_REST_DT_S, DEFAULT_REST_TIME_S


PHASE_CODES = {"bulk": 0, "surface": 1}
EVENT_CLASS_CODES = {"electron_transfer": 0, "chemical": 1}
CONTEXT_CODES = {"electrode": 0, "interface": 0, "bulk": 1, "surface": 2}
KINETICS_CODES = {"butler_volmer": 0, "mass_action": 1}
EDGE_ROLE_CODES = {"reactant": 0, "product": 1}


@dataclass(frozen=True)
class EventParticipant:
    """One species of an event's inputs or outputs: stoichiometry ``nu`` and reaction order (default ``nu``)."""

    state: str
    nu: float = 1.0
    order: float | None = None


@dataclass(frozen=True)
class StateNode:
    """A bulk species: initial concentration (mol/m^3) and diffusion coefficient (m^2/s)."""

    id: str
    phase: str = "bulk"
    initial: object = 0.0
    diffusion_m2_per_s: object | None = None
    initial_profile: Mapping[str, object] | None = None


@dataclass(frozen=True)
class ReactionEvent:
    """A Butler-Volmer electron transfer at the electrode or a mass-action chemical step, with its parameters."""

    id: str
    event_class: str
    context: str
    kinetics: str
    inputs: Sequence[EventParticipant]
    outputs: Sequence[EventParticipant]
    parameters: Mapping[str, object]
    reversible: bool | None = None


@dataclass(frozen=True)
class MechanismGraph:
    """The species and events of one reaction mechanism."""

    states: Sequence[StateNode]
    events: Sequence[ReactionEvent]
    name: str = "mechanism_graph"


@dataclass(frozen=True)
class CVExperiment:
    """A triangular potential program: window, scan rate, cycles, output points per segment, temperature, rest."""

    e_start_volt: object
    e_vertex_volt: object
    scan_rate_v_per_s: object
    cycles: int = 2
    points_per_segment: int = 240
    temperature_kelvin: object = 298.15
    rest_time_s: object = DEFAULT_REST_TIME_S
    rest_dt_s: object = DEFAULT_REST_DT_S


@dataclass(frozen=True)
class CVGraphCase:
    """A mechanism graph together with the CV experiment it is simulated in."""

    graph: MechanismGraph
    experiment: CVExperiment
    name: str = "cv_graph_case"


def _normalize_participant(value: EventParticipant | Mapping[str, Any]) -> EventParticipant:
    if isinstance(value, EventParticipant):
        return value
    return EventParticipant(
        state=str(value["state"]),
        nu=float(value.get("nu", 1.0)),
        order=None if value.get("order") is None else float(value["order"]),
    )


def mechanism_graph_from_dict(data: Mapping[str, Any]) -> MechanismGraph:
    """Build a :class:`MechanismGraph` from a mapping with ``states`` and ``events`` (see the user guide)."""

    states = tuple(
        StateNode(
            id=str(entry["id"]),
            phase=str(entry.get("phase", "bulk")),
            initial=entry.get("initial", 0.0),
            diffusion_m2_per_s=entry.get("diffusion_m2_per_s"),
            initial_profile=entry.get("initial_profile"),
        )
        for entry in data["states"]
    )
    events = []
    for entry in data["events"]:
        events.append(
            ReactionEvent(
                id=str(entry["id"]),
                event_class=str(entry["class"]),
                context=str(entry["context"]),
                kinetics=str(entry["kinetics"]),
                inputs=tuple(_normalize_participant(item) for item in entry.get("inputs", [])),
                outputs=tuple(_normalize_participant(item) for item in entry.get("outputs", [])),
                parameters=dict(entry.get("parameters", {})),
                reversible=entry.get("reversible"),
            )
        )
    return MechanismGraph(
        states=states,
        events=tuple(events),
        name=str(data.get("name", "mechanism_graph")),
    )


def cv_graph_case_from_dict(data: Mapping[str, Any]) -> CVGraphCase:
    """Build a :class:`CVGraphCase` from a payload mapping with ``graph`` and ``experiment``."""

    experiment_data = data["experiment"]
    rest_time_s = experiment_data.get(
        "rest_time_s",
        experiment_data.get("rest_time", DEFAULT_REST_TIME_S),
    )
    rest_dt_s = experiment_data.get("rest_dt_s", DEFAULT_REST_DT_S)
    experiment = CVExperiment(
        e_start_volt=experiment_data["e_start_volt"],
        e_vertex_volt=experiment_data["e_vertex_volt"],
        scan_rate_v_per_s=experiment_data["scan_rate_v_per_s"],
        cycles=int(experiment_data.get("cycles", 2)),
        points_per_segment=int(experiment_data.get("points_per_segment", 240)),
        temperature_kelvin=experiment_data.get("temperature_kelvin", 298.15),
        rest_time_s=rest_time_s,
        rest_dt_s=rest_dt_s,
    )
    graph = mechanism_graph_from_dict(data["graph"])
    return CVGraphCase(
        graph=graph,
        experiment=experiment,
        name=str(data.get("name", graph.name)),
    )


class GraphValidationError(ValueError):
    """Raised when a :class:`MechanismGraph` fails validation (a :class:`ValueError` subclass)."""


class MechanismGraphValidator:
    """Check the structural invariants that the batch compiler and native solver rely on."""

    REQUIRED_PARAMETERS: Mapping[tuple[str, str], tuple[str, ...]] = {
        ("electron_transfer", "butler_volmer"): (
            "n_electrons",
            "e0_volt",
            "k0_m_per_s",
            "alpha",
        ),
        ("chemical", "mass_action"): ("k_forward_per_s",),
    }

    allowed_phases = frozenset(PHASE_CODES)
    allowed_event_classes = frozenset(EVENT_CLASS_CODES)
    allowed_contexts = frozenset(CONTEXT_CODES)
    allowed_kinetics = frozenset(KINETICS_CODES)

    def validate(self, graph: MechanismGraph) -> None:
        self._validate_state_ids(graph)
        self._validate_event_ids(graph)
        self._validate_states(graph)
        known_states = frozenset(state.id for state in graph.states)
        self._validate_events(graph, known_states)

    def _validate_state_ids(self, graph: MechanismGraph) -> None:
        ids = [state.id for state in graph.states]
        duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
        if duplicates:
            raise GraphValidationError(
                f"MechanismGraph {graph.name!r}: duplicate state id(s): {duplicates}"
            )

    def _validate_event_ids(self, graph: MechanismGraph) -> None:
        ids = [event.id for event in graph.events]
        duplicates = sorted({eid for eid in ids if ids.count(eid) > 1})
        if duplicates:
            raise GraphValidationError(
                f"MechanismGraph {graph.name!r}: duplicate event id(s): {duplicates}"
            )

    def _validate_states(self, graph: MechanismGraph) -> None:
        for state in graph.states:
            if state.phase not in self.allowed_phases:
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: state {state.id!r} has "
                    f"unknown phase {state.phase!r}; expected one of "
                    f"{sorted(self.allowed_phases)}."
                )
            if state.phase != "bulk":
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: state {state.id!r} uses "
                    f"phase {state.phase!r}, but the active CV graph scope "
                    "supports only bulk species."
                )
            if state.diffusion_m2_per_s is None:
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: bulk state {state.id!r} "
                    "must define diffusion_m2_per_s."
                )
            if state.initial_profile is not None and str(
                state.initial_profile.get("kind", "uniform")
            ) != "uniform":
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: state {state.id!r} uses a "
                    "non-uniform initial_profile; only uniform initial "
                    "concentrations are supported."
                )

    def _validate_events(
        self,
        graph: MechanismGraph,
        known_states: frozenset[str],
    ) -> None:
        for event in graph.events:
            if event.event_class not in self.allowed_event_classes:
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: event {event.id!r} has "
                    f"unknown event_class {event.event_class!r}; expected one of "
                    f"{sorted(self.allowed_event_classes)}."
                )
            if event.context not in self.allowed_contexts:
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: event {event.id!r} has "
                    f"unknown context {event.context!r}; expected one of "
                    f"{sorted(self.allowed_contexts)}."
                )
            if event.context == "surface":
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: event {event.id!r} uses "
                    "surface context, which is outside the active CV graph scope."
                )
            if event.kinetics not in self.allowed_kinetics:
                raise GraphValidationError(
                    f"MechanismGraph {graph.name!r}: event {event.id!r} has "
                    f"unknown kinetics {event.kinetics!r}; expected one of "
                    f"{sorted(self.allowed_kinetics)}."
                )

            for role, participants in (("input", event.inputs), ("output", event.outputs)):
                for part in participants:
                    if part.state not in known_states:
                        raise GraphValidationError(
                            f"MechanismGraph {graph.name!r}: event {event.id!r} "
                            f"references undeclared {role} state {part.state!r}."
                        )

            if event.event_class == "electron_transfer":
                if event.context not in {"electrode", "interface"}:
                    raise GraphValidationError(
                        f"MechanismGraph {graph.name!r}: electron-transfer event "
                        f"{event.id!r} must use electrode/interface context; "
                        f"got {event.context!r}."
                    )
                if event.kinetics != "butler_volmer":
                    raise GraphValidationError(
                        f"MechanismGraph {graph.name!r}: electron-transfer event "
                        f"{event.id!r} must use butler_volmer kinetics; "
                        f"got {event.kinetics!r}."
                    )
                if len(event.inputs) != 1 or len(event.outputs) != 1:
                    raise GraphValidationError(
                        f"MechanismGraph {graph.name!r}: electron-transfer event "
                        f"{event.id!r} must have exactly one input and one output; "
                        f"got {len(event.inputs)} inputs and {len(event.outputs)} outputs."
                    )
            elif event.event_class == "chemical":
                if event.context != "bulk" or event.kinetics != "mass_action":
                    raise GraphValidationError(
                        f"MechanismGraph {graph.name!r}: chemical event "
                        f"{event.id!r} must use bulk/mass_action; got "
                        f"context={event.context!r}, kinetics={event.kinetics!r}."
                    )

            required = self.REQUIRED_PARAMETERS.get(
                (event.event_class, event.kinetics)
            )
            if required is not None:
                missing = [key for key in required if key not in event.parameters]
                if missing:
                    raise GraphValidationError(
                        f"MechanismGraph {graph.name!r}: event {event.id!r} "
                        f"({event.event_class}/{event.kinetics}) missing required "
                        f"parameter(s): {missing}. Expected keys: {list(required)}."
                    )
