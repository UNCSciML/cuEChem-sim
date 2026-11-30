import { stringify } from "yaml";
import type { CVExperiment, CVGraphCase, MechanismGraph, Participant, ReactionEvent } from "./types";

const diffusion = 1.0e-9;
const concentration = 5.0;

const defaultExperiment: CVExperiment = {
  e_start_volt: 0.45,
  e_vertex_volt: -0.1,
  scan_rate_v_per_s: [0.1],
  cycles: 1,
  points_per_segment: 180,
  temperature_kelvin: 298.15,
  rest_time_s: 1.0,
  rest_dt_s: 1.0e-3
};

const bulk = (id: string, initial = 0) => ({
  id,
  phase: "bulk",
  initial,
  diffusion_m2_per_s: diffusion
});

const p = (state: string, nu = 1, order = nu): Participant => ({ state, nu, order });

const bv = (id: string, reactant: string, product: string, e0_volt = 0): ReactionEvent => ({
  id,
  class: "electron_transfer",
  context: "electrode",
  kinetics: "butler_volmer",
  inputs: [p(reactant, 1, 1)],
  outputs: [p(product, 1, 1)],
  parameters: {
    n_electrons: 1.0,
    e0_volt,
    k0_m_per_s: 1.0e-2,
    alpha: 0.5
  }
});

const massAction = (
  id: string,
  inputs: Participant[],
  outputs: Participant[],
  k_forward_per_s: number,
  k_backward_per_s = 0
): ReactionEvent => ({
  id,
  class: "chemical",
  context: "bulk",
  kinetics: "mass_action",
  inputs,
  outputs,
  parameters: { k_forward_per_s, k_backward_per_s }
});

const caseFor = (name: string, graph: MechanismGraph, experiment: Partial<CVExperiment> = {}): CVGraphCase => ({
  name: `${name}_case`,
  graph,
  experiment: { ...defaultExperiment, ...experiment },
  config: { waiting_time_s: 0, resolution_policy: {} }
});

export const presets: Record<string, CVGraphCase> = {
  E: caseFor("E", {
    name: "E",
    states: [bulk("Ox", concentration), bulk("Red")],
    events: [bv("E1", "Ox", "Red")]
  }),
  EC: caseFor("EC", {
    name: "EC",
    states: [bulk("Ox", concentration), bulk("Red"), bulk("P")],
    events: [bv("E1", "Ox", "Red"), massAction("C1", [p("Red", 1, 1)], [p("P", 1, 1)], 0.2)]
  }, { e_start_volt: 0.25, e_vertex_volt: -0.25 }),
  CE: caseFor("CE", {
    name: "CE",
    states: [bulk("Pre", concentration), bulk("Ox"), bulk("Red")],
    events: [massAction("C1", [p("Pre", 1, 1)], [p("Ox", 1, 1)], 4.0, 0.2), bv("E1", "Ox", "Red")]
  }),
  ECE: caseFor("ECE", {
    name: "ECE",
    states: [bulk("A", concentration), bulk("B"), bulk("C"), bulk("D")],
    events: [
      bv("E1", "A", "B", 0.05),
      massAction("C1", [p("B", 1, 1)], [p("C", 1, 1)], 3.0),
      bv("E2", "C", "D", -0.12)
    ]
  }),
  DISP1: caseFor("DISP1", {
    name: "DISP1",
    states: [bulk("Ox", concentration), bulk("Red"), bulk("P")],
    events: [
      bv("E1", "Ox", "Red"),
      massAction("DISP1", [p("Red", 2, 2)], [p("Ox", 1, 1), p("P", 1, 1)], 2.0)
    ]
  })
};

export const presetNames = Object.keys(presets);

export function cloneCase(caseData: CVGraphCase): CVGraphCase {
  return JSON.parse(JSON.stringify(caseData)) as CVGraphCase;
}

export function caseToYaml(caseData: CVGraphCase): string {
  return stringify(caseData, {
    aliasDuplicateObjects: false,
    lineWidth: 96
  });
}
