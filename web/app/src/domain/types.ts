export type Participant = {
  state: string;
  nu?: number;
  order?: number;
};

export type GraphState = {
  id: string;
  phase?: "bulk" | "surface" | string;
  initial?: number | string;
  diffusion_m2_per_s?: number | string | null;
};

export type ReactionEvent = {
  id: string;
  class: "electron_transfer" | "chemical" | string;
  context: "electrode" | "interface" | "bulk" | "surface" | string;
  kinetics: "butler_volmer" | "mass_action" | string;
  inputs: Participant[];
  outputs: Participant[];
  parameters: Record<string, number | string | boolean | null>;
  reversible?: boolean;
};

export type MechanismGraph = {
  name: string;
  states: GraphState[];
  events: ReactionEvent[];
};

export type CVExperiment = {
  e_start_volt: number;
  e_vertex_volt: number;
  scan_rate_v_per_s: number | number[];
  cycles: number;
  points_per_segment: number;
  temperature_kelvin: number;
  rest_time_s?: number;
  rest_dt_s?: number;
};

export type ManualSettings = {
  grid_points: number;
  domain_factor: number;
  grid_growth_factor: number;
  time_substeps: number;
  startup_ramps: number;
  startup_grading_depth: number;
  cn_retry_depth: number;
};

export type SolverConfig = Partial<ManualSettings> & {
  waiting_time_s?: number;
  resolution_policy?: Record<string, number> | null;
};

export type CVGraphCase = {
  name: string;
  graph: MechanismGraph;
  experiment: CVExperiment;
  config?: SolverConfig;
};

export type ValidationResult = {
  ok: boolean;
  messages: string[];
};

export type CVTrace = {
  scan_rate_v_per_s: number;
  voltage_v: Float64Array;
  times_s: Float64Array;
  // The worker returns reduction-positive currents. BrowserSolver converts them at the UI boundary.
  current_density_a_per_m2: Float64Array;
  state_ids: string[];
  surface_concentration_mol_per_m3: number[][];
  bulk_before_wait_mol_per_m3: number[];
  bulk_after_wait_mol_per_m3: number[];
  waiting_time_s: number;
  resolution: { points_per_segment: number; time_substeps: number; grid_growth_factor: number };
};
