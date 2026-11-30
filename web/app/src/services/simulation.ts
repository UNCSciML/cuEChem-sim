import type { CVGraphCase, CVTrace } from "../domain/types";
import { withSolverDefaults } from "../domain/protocol";

type OutputArray = Float64Array | number[];
type Result = {
  id: number;
  type: "result";
  voltage_v: OutputArray;
  times_s: OutputArray;
  current_density_a_per_m2: OutputArray;
  state_ids: string[];
  surface_concentration_mol_per_m3: number[][];
  bulk_before_wait_mol_per_m3: number[];
  bulk_after_wait_mol_per_m3: number[];
  resolution: CVTrace["resolution"];
};
type Reply = { id: number; type: "progress" | "error"; message: string } | Result;

function readTrace(data: Result, rate: number, waiting: number): CVTrace {
  const voltage = Float64Array.from(data.voltage_v);
  const time = Float64Array.from(data.times_s);
  const current = Float64Array.from(data.current_density_a_per_m2, reductionPositive => -reductionPositive);
  if (!voltage.length || voltage.length !== time.length || time.length !== current.length ||
      !voltage.every(Number.isFinite) || !time.every(Number.isFinite) || !current.every(Number.isFinite)) {
    throw new Error("The solver did not return a complete finite current trace. Check the protocol and rate constants.");
  }
  const species = data.state_ids;
  const concentrations = data.surface_concentration_mol_per_m3;
  if (!Array.isArray(species) || !species.length || !Array.isArray(concentrations) || concentrations.length !== time.length ||
      ![data.bulk_before_wait_mol_per_m3, data.bulk_after_wait_mol_per_m3, ...concentrations].every(row =>
        Array.isArray(row) && row.length === species.length && row.every(Number.isFinite))) {
    throw new Error("The solver returned an incomplete concentration profile.");
  }
  if (!data.resolution || !Number.isInteger(data.resolution.points_per_segment) ||
      !Number.isInteger(data.resolution.time_substeps) || !Number.isFinite(data.resolution.grid_growth_factor)) {
    throw new Error("The solver did not report the numerical settings for this scan.");
  }
  return {
    scan_rate_v_per_s: rate, voltage_v: voltage, times_s: time, current_density_a_per_m2: current,
    state_ids: species, surface_concentration_mol_per_m3: concentrations,
    bulk_before_wait_mol_per_m3: data.bulk_before_wait_mol_per_m3,
    bulk_after_wait_mol_per_m3: data.bulk_after_wait_mol_per_m3,
    waiting_time_s: waiting, resolution: data.resolution
  };
}

export class BrowserSolver {
  private worker: Worker | null = null;
  private id = 0;
  private rejectPending: ((error: Error) => void) | null = null;

  async run(caseData: CVGraphCase, rate: number, progress: (message: string) => void): Promise<CVTrace> {
    if (this.rejectPending) throw new Error("A scan is already running.");
    this.worker ??= new Worker(new URL("runtime/worker.js", document.baseURI), { type: "module" });
    const worker = this.worker;
    const id = ++this.id;
    const config = withSolverDefaults(caseData.config);
    return new Promise((resolve, reject) => {
      this.rejectPending = reject;
      worker.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.id !== id || this.worker !== worker) return;
        if (data.type === "progress") { progress(data.message); return; }
        this.rejectPending = null;
        if (data.type !== "result") { reject(new Error(data.message)); return; }
        try { resolve(readTrace(data, rate, config.waiting_time_s ?? 0)); }
        catch (error) { reject(error); }
      };
      worker.onerror = (event) => this.stop(new Error(event.message || "The browser could not load the solver."));
      worker.onmessageerror = () => this.stop(new Error("The browser could not read the solver response."));
      worker.postMessage({ id, type: "simulate", config, payload: { graph: caseData.graph, experiment: { ...caseData.experiment, scan_rate_v_per_s: rate } } });
    });
  }

  stop(error = new Error("Simulation cancelled.")) {
    this.worker?.terminate();
    this.worker = null;
    this.rejectPending?.(error);
    this.rejectPending = null;
  }
}
