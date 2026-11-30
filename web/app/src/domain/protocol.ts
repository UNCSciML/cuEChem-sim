import type { ManualSettings, SolverConfig } from "./types";

type ManualField = {
  key: keyof ManualSettings;
  label: string;
  initial: number;
  minimum: number;
  integer?: boolean;
  maximum?: number;
};

export const manualFields: ManualField[] = [
  {key: "time_substeps", label: "Time substeps", initial: 1, minimum: 1, integer: true},
  {key: "grid_points", label: "Grid points", initial: 96, minimum: 1, integer: true},
  {key: "grid_growth_factor", label: "Grid growth factor", initial: 1.03, minimum: 1},
  {key: "domain_factor", label: "Domain factor", initial: 8, minimum: Number.MIN_VALUE},
  {key: "startup_ramps", label: "Startup ramps", initial: 4, minimum: 1, integer: true},
  {key: "startup_grading_depth", label: "Startup grading depth", initial: 16, minimum: 0, maximum: 30, integer: true},
  {key: "cn_retry_depth", label: "CN retry depth", initial: 0, minimum: 0, maximum: 12, integer: true}
];

// The standalone Python API defaults to explicit settings. The workbench
// enables the native planner for new cases and imported legacy cases.
export function withSolverDefaults(config: SolverConfig = {}): SolverConfig {
  return {resolution_policy: {}, waiting_time_s: 0, ...config};
}

export function validateConfig(config: SolverConfig | undefined): string[] {
  if (config === undefined) return [];
  if (!config || typeof config !== "object" || Array.isArray(config)) return ["config must be a mapping."];
  const errors: string[] = [];
  const keys = new Set<string>(["waiting_time_s", "resolution_policy", ...manualFields.map(f => f.key)]);
  for (const key of Object.keys(config)) {
    if (!keys.has(key)) errors.push(`Unknown solver setting '${key}'.`);
  }
  if (config.waiting_time_s !== undefined && (!Number.isFinite(config.waiting_time_s) || config.waiting_time_s < 0)) {
    errors.push("Chemical waiting time must be finite and non-negative.");
  }
  if (config.resolution_policy !== undefined && config.resolution_policy !== null &&
      (typeof config.resolution_policy !== "object" || Array.isArray(config.resolution_policy) ||
       Object.values(config.resolution_policy).some(value => !Number.isFinite(value)))) {
    errors.push("resolution_policy must be a mapping of numerical settings, or null for manual settings.");
  }
  for (const {key, label, integer, minimum, maximum} of manualFields) {
    const value = config[key];
    if (value === undefined) continue;
    if (!Number.isFinite(value) || (integer && !Number.isSafeInteger(value)) || value < minimum ||
        (maximum !== undefined && value > maximum)) {
      const range = maximum !== undefined ? `between ${minimum} and ${maximum}` :
        minimum === Number.MIN_VALUE ? "greater than zero" : `at least ${minimum}`;
      errors.push(`${label} must be ${integer ? "a whole number" : "a finite number"} ${range}.`);
    }
  }
  return errors;
}
