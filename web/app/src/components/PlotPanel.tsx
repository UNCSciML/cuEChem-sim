import { Download } from "lucide-react";
import { lazy, Suspense } from "react";
import type { CVTrace } from "../domain/types";

const TraceChart = lazy(() => import("./TraceChart"));

export const colors = ["#136f63", "#9a5b24", "#2f6d9b", "#74619b", "#ad4670"];

export function simulationCsv(traces: CVTrace[]): string {
  const rows = ["trace_index,scan_rate_v_per_s,point_index,time_s,voltage_v,current_density_a_per_m2"];
  traces.forEach((trace, index) => {
    trace.voltage_v.forEach((voltage, point) => {
      rows.push([index, trace.scan_rate_v_per_s, point, trace.times_s[point], voltage,
        trace.current_density_a_per_m2[point]].join(","));
    });
  });
  return rows.join("\n");
}

function downloadCsv(name: string, traces: CVTrace[]) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([simulationCsv(traces)], {type: "text/csv;charset=utf-8"}));
  link.href = url;
  link.download = `${name || "mechanism"}_cv.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

type PlotProps = {
  name: string;
  traces: CVTrace[];
  running: boolean;
  message: string;
  error: string;
};

export function PlotPanel({name, traces, running, message, error}: PlotProps) {
  return <section className="result-panel" aria-label="Simulation result panel">
    <div className="panel-title-row">
      <div><h2>Cyclic voltammogram</h2><p>Current density · reduction positive</p></div>
      <button onClick={() => downloadCsv(name, traces)} disabled={!traces.length} aria-label="Download CSV"><Download size={15}/> CSV</button>
    </div>
    <div className="plot-frame">
      {traces.length > 0 ? <Suspense fallback={<p>Drawing traces…</p>}><TraceChart traces={traces}/></Suspense> : <div className="plot-placeholder">
        <div className="plot-placeholder-grid"/><div className="plot-placeholder-axis x"/><div className="plot-placeholder-axis y"/>
        <span className="plot-placeholder-label">{running ? "Computing current density…" : "Run a simulation to plot current density against potential."}</span>
      </div>}
    </div>
    {traces.length > 0 && <div className="trace-legend" aria-label="CV traces">
      {traces.map((trace, i) => <span key={i}><i style={{background:colors[i % colors.length]}}/>{trace.scan_rate_v_per_s} V/s</span>)}
    </div>}
    <p role="status" aria-live="polite" className="run-status">{message}</p>
    {error && <p className="error-text" role="alert">{error}</p>}
  </section>;
}
