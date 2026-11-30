import type { CVGraphCase, GraphState, ReactionEvent } from "./types";

export type Selection =
  | { kind: "state"; id: string }
  | { kind: "event"; id: string }
  | { kind: "experiment"; id: "cv" };

export type NewEventKind = "butler_volmer" | "mass_action";
export type LayoutPosition = { x: number; y: number };
export type LayoutPositions = Record<string, LayoutPosition>;

export function nextId(existing: string[], prefix: string): string {
  const used = new Set(existing);
  let index = 1;
  while (used.has(`${prefix}${index}`)) index += 1;
  return `${prefix}${index}`;
}

export function firstState(caseData: CVGraphCase): string {
  return caseData.graph.states[0]?.id ?? "Ox";
}

export function secondState(caseData: CVGraphCase): string {
  return caseData.graph.states[1]?.id ?? firstState(caseData);
}

export function makeNewSpecies(caseData: CVGraphCase): GraphState {
  return {
    id: nextId(caseData.graph.states.map((state) => state.id), "S"),
    phase: "bulk",
    initial: 0,
    diffusion_m2_per_s: 1.0e-9
  };
}

export function makeNewEvent(caseData: CVGraphCase, kind: NewEventKind): ReactionEvent {
  const reactant = firstState(caseData);
  const product = secondState(caseData);
  const common = {
    inputs: [{ state: reactant, nu: 1, order: 1 }],
    outputs: [{ state: product, nu: 1, order: 1 }]
  };
  if (kind === "mass_action") {
    return {
      id: nextId(caseData.graph.events.map((event) => event.id), "C"),
      class: "chemical",
      context: "bulk",
      kinetics: "mass_action",
      ...common,
      parameters: { k_forward_per_s: 1, k_backward_per_s: 0 }
    };
  }
  return {
    id: nextId(caseData.graph.events.map((event) => event.id), "E"),
    class: "electron_transfer",
    context: "electrode",
    kinetics: "butler_volmer",
    ...common,
    parameters: { n_electrons: 1, e0_volt: 0, k0_m_per_s: 1.0e-2, alpha: 0.5 }
  };
}

export function normalizeEventForKinetics(event: ReactionEvent, kinetics: NewEventKind): ReactionEvent {
  if (kinetics === "mass_action") {
    return {
      ...event,
      class: "chemical",
      context: "bulk",
      kinetics: "mass_action",
      parameters: {
        k_forward_per_s: Number(event.parameters.k_forward_per_s ?? 1),
        k_backward_per_s: Number(event.parameters.k_backward_per_s ?? 0)
      }
    };
  }
  return {
    ...event,
    class: "electron_transfer",
    context: "electrode",
    kinetics: "butler_volmer",
    parameters: {
      n_electrons: Number(event.parameters.n_electrons ?? 1),
      e0_volt: Number(event.parameters.e0_volt ?? 0),
      k0_m_per_s: Number(event.parameters.k0_m_per_s ?? 1.0e-2),
      alpha: Number(event.parameters.alpha ?? 0.5)
    }
  };
}
