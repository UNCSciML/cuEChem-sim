import type { CVGraphCase, CVTrace } from "../domain/types";

type OutputArray = Float64Array | number[];
type Reply =
  | { id: number; type: "progress" | "error"; message: string }
  | { id: number; type: "result"; voltage_v: OutputArray; times_s: OutputArray; current_density_a_per_m2: OutputArray };

export class BrowserSolver {
  private worker: Worker | null = null;
  private id = 0;
  private rejectPending: ((error: Error) => void) | null = null;

  async run(caseData: CVGraphCase, rate: number, progress: (message: string) => void): Promise<CVTrace> {
    if (this.rejectPending) throw new Error("A scan is already running.");
    this.worker ??= new Worker(new URL("runtime/worker.js", document.baseURI), { type: "module" });
    const worker = this.worker;
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.rejectPending = reject;
      worker.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.id !== id || this.worker !== worker) return;
        if (data.type === "progress") { progress(data.message); return; }
        this.rejectPending = null;
        if (data.type !== "result") { reject(new Error(data.message)); return; }
        const voltage = Float64Array.from(data.voltage_v);
        const time = Float64Array.from(data.times_s);
        const current = Float64Array.from(data.current_density_a_per_m2);
        if (!voltage.length || voltage.length !== time.length || time.length !== current.length || !current.every(Number.isFinite)) {
          reject(new Error("The solver did not return a complete finite current trace. Check the protocol and rate constants."));
          return;
        }
        resolve({ scan_rate_v_per_s: rate, voltage_v: voltage, times_s: time, current_density_a_per_m2: current });
      };
      worker.onerror = (event) => this.stop(new Error(event.message || "The browser could not load the solver."));
      worker.onmessageerror = () => this.stop(new Error("The browser could not read the solver response."));
      worker.postMessage({ id, type: "simulate", payload: { graph: caseData.graph, experiment: { ...caseData.experiment, scan_rate_v_per_s: rate } } });
    });
  }

  stop(error = new Error("Simulation cancelled.")) {
    this.worker?.terminate();
    this.worker = null;
    this.rejectPending?.(error);
    this.rejectPending = null;
  }
}
