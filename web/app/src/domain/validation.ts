import { parse } from "yaml";
import { validateConfig, withSolverDefaults } from "./protocol";
import type { CVGraphCase, ValidationResult } from "./types";

const supportedPhases = new Set(["bulk"]);
const supportedEventClasses = new Set(["electron_transfer", "chemical"]);
const supportedContexts = new Set(["electrode", "interface", "bulk"]);
const supportedKinetics = new Set(["butler_volmer", "mass_action"]);
const DEFAULT_REST_TIME_S = 1.0;
const DEFAULT_REST_DT_S = 1.0e-3;
const requiredExperimentFields = [
  "e_start_volt",
  "e_vertex_volt",
  "scan_rate_v_per_s",
  "cycles",
  "points_per_segment",
  "temperature_kelvin"
];

const positiveStateFields = ["diffusion_m2_per_s"];
const requiredPositiveExperimentFields = ["cycles", "points_per_segment", "temperature_kelvin"];

function numericValue(value: unknown): number {
  return typeof value === "number" ? value : Number.NaN;
}

function requireFinite(messages: string[], label: string, value: unknown) {
  if (!Number.isFinite(numericValue(value))) messages.push(`${label} must be numeric.`);
}

function requirePositive(messages: string[], label: string, value: unknown) {
  const numberValue = numericValue(value);
  if (!Number.isFinite(numberValue) || numberValue <= 0) messages.push(`${label} must be positive.`);
}

function requireNonnegative(messages: string[], label: string, value: unknown) {
  const numberValue = numericValue(value);
  if (!Number.isFinite(numberValue) || numberValue < 0) messages.push(`${label} must be non-negative.`);
}

function requireScanRates(messages: string[], value: unknown) {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      messages.push("experiment.scan_rate_v_per_s must contain at least one scan rate.");
      return;
    }
    value.forEach((scanRate, index) => {
      requirePositive(messages, `experiment.scan_rate_v_per_s[${index}]`, scanRate);
    });
    return;
  }
  requirePositive(messages, "experiment.scan_rate_v_per_s", value);
}

export function parseGraphYaml(yamlText: string): { caseData?: CVGraphCase; validation: ValidationResult } {
  try {
    const input = parse(yamlText);
    if (!input?.graph || !input?.experiment) return { validation: validateGraphCase(input) };
    const parsed: CVGraphCase = {
      ...input, name: input.name ?? input.graph.name ?? "Imported case",
      graph: { ...input.graph, name: input.graph.name ?? input.name ?? "Imported mechanism" },
      experiment: { cycles: 2, points_per_segment: 240, temperature_kelvin: 298.15, ...input.experiment }
    };
    const validation = validateGraphCase(parsed);
    return validation.ok ? { caseData: normalizeGraphCase(parsed), validation } : { validation };
  } catch (error) {
    return {
      validation: {
        ok: false,
        messages: [`YAML parse failed: ${error instanceof Error ? error.message : String(error)}`]
      }
    };
  }
}

export function validateGraphCase(caseData: Partial<CVGraphCase> | null | undefined): ValidationResult {
  const messages: string[] = [];

  if (!caseData || typeof caseData !== "object") {
    return { ok: false, messages: ["YAML must define a graph case object."] };
  }
  if (!caseData.name) messages.push("Missing case name.");
  if (!caseData.graph) messages.push("Missing graph block.");
  if (!caseData.experiment) messages.push("Missing experiment block.");
  if (!caseData.graph || !caseData.experiment) return { ok: false, messages };

  if (!Array.isArray(caseData.graph.states) || caseData.graph.states.length === 0) {
    messages.push("graph.states must contain at least one state.");
  }
  if (!Array.isArray(caseData.graph.events)) {
    messages.push("graph.events must be a list.");
  }

  messages.push(...validateConfig(caseData.config));
  const stateIds = new Set<string>();
  for (const state of caseData.graph.states ?? []) {
    if (!state.id) {
      messages.push("Every graph state needs an id.");
      continue;
    }
    if (stateIds.has(state.id)) messages.push(`Duplicate state id '${state.id}'.`);
    stateIds.add(state.id);
    const phase = state.phase ?? "bulk";
    if (!supportedPhases.has(phase)) {
      messages.push(`Unsupported phase '${phase}' on state '${state.id}'. Active graph scope supports bulk states.`);
    }
    requireNonnegative(messages, `state '${state.id}' initial`, state.initial ?? 0);
    for (const field of positiveStateFields) {
      requirePositive(messages, `state '${state.id}' ${field}`, state[field as keyof typeof state]);
    }
  }

  const eventIds = new Set<string>();
  for (const event of caseData.graph.events ?? []) {
    if (eventIds.has(event.id)) messages.push(`Duplicate event id '${event.id}'.`);
    eventIds.add(event.id);
    if (!Array.isArray(event.inputs) || !Array.isArray(event.outputs) || !event.parameters) {
      messages.push(`Event '${event.id}' requires inputs, outputs and parameters.`);
      continue;
    }
    if (!event.id) messages.push("Every graph event needs an id.");
    if (!supportedEventClasses.has(event.class)) {
      messages.push(`Unsupported event class '${event.class}' on event '${event.id}'.`);
    }
    if (!supportedContexts.has(event.context)) {
      messages.push(`Unsupported context '${event.context}' on event '${event.id}'.`);
    }
    if (!supportedKinetics.has(event.kinetics)) {
      messages.push(`Unsupported kinetics '${event.kinetics}' on event '${event.id}'.`);
    }
    for (const participant of [...(event.inputs ?? []), ...(event.outputs ?? [])]) {
      if (!stateIds.has(participant.state)) {
        messages.push(`Event '${event.id}' references unknown participant state '${participant.state}'.`);
      }
      requirePositive(messages, `event '${event.id}' participant '${participant.state}' nu`, participant.nu ?? 1);
      if (participant.order !== undefined) {
        requireNonnegative(messages, `event '${event.id}' participant '${participant.state}' order`, participant.order);
      }
    }
    const params = event.parameters;
    if (event.class === "electron_transfer") {
      if (event.kinetics !== "butler_volmer" || !["electrode", "interface"].includes(event.context) ||
          event.inputs.length !== 1 || event.outputs.length !== 1) {
        messages.push(`Electron transfer '${event.id}' requires one reactant, one product and Butler–Volmer electrode kinetics.`);
      }
      requirePositive(messages, `${event.id} electron count`, params.n_electrons);
      requireFinite(messages, `${event.id} formal potential`, params.e0_volt);
      requireNonnegative(messages, `${event.id} rate constant`, params.k0_m_per_s);
      requireFinite(messages, `${event.id} transfer coefficient`, params.alpha);
    } else if (event.class === "chemical") {
      if (event.context !== "bulk" || event.kinetics !== "mass_action")
        messages.push(`Chemical event '${event.id}' requires bulk mass-action kinetics.`);
      requireNonnegative(messages, `${event.id} forward rate`, params.k_forward_per_s);
      requireNonnegative(messages, `${event.id} backward rate`, params.k_backward_per_s ?? 0);
    }
  }

  for (const field of requiredExperimentFields) {
    if (!(field in caseData.experiment)) messages.push(`Missing experiment.${field}.`);
  }
  for (const field of ["e_start_volt", "e_vertex_volt"]) {
    requireFinite(messages, `experiment.${field}`, caseData.experiment[field as keyof typeof caseData.experiment]);
  }
  requireScanRates(messages, caseData.experiment.scan_rate_v_per_s);
  for (const field of requiredPositiveExperimentFields) {
    requirePositive(messages, `experiment.${field}`, caseData.experiment[field as keyof typeof caseData.experiment]);
  }
  if (!Number.isInteger(caseData.experiment.cycles) || !Number.isInteger(caseData.experiment.points_per_segment))
    messages.push("Cycles and points per segment must be whole numbers.");
  if (caseData.experiment.e_start_volt === caseData.experiment.e_vertex_volt)
    messages.push("Start and vertex potentials must differ.");
  const experiment = caseData.experiment as Record<string, unknown>;
  const restTime = experiment.rest_time_s ?? experiment.rest_time;
  if (restTime !== undefined) requireNonnegative(messages, "experiment.rest_time_s", restTime);
  if (experiment.rest_dt_s !== undefined) requirePositive(messages, "experiment.rest_dt_s", experiment.rest_dt_s);

  return {
    ok: messages.length === 0,
    messages: messages.length === 0 ? ["Graph case is valid for the active CV interface."] : messages
  };
}

function normalizeGraphCase(caseData: CVGraphCase): CVGraphCase {
  const experiment = caseData.experiment as CVGraphCase["experiment"] & { rest_time?: unknown };
  const restTime = experiment.rest_time_s ?? experiment.rest_time ?? DEFAULT_REST_TIME_S;
  const restDt = experiment.rest_dt_s ?? DEFAULT_REST_DT_S;
  return {
    ...caseData,
    config: withSolverDefaults(caseData.config),
    experiment: {
      ...caseData.experiment,
      rest_time_s: numericValue(restTime),
      rest_dt_s: numericValue(restDt)
    }
  };
}
