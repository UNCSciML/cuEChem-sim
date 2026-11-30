import { Download } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import type { CVTrace } from "../domain/types";
import "./results.css";

const TraceChart = lazy(() => import("./TraceChart"));
const ConcentrationChart = lazy(() => import("./ConcentrationChart"));

export const colors = ["#136f63", "#9a5b24", "#2f6d9b", "#74619b", "#ad4670"];

export function simulationCsv(traces: CVTrace[]): string {
  const species = [...new Set(traces.flatMap(trace => trace.state_ids))];
  const columns = species.map(id => {
    const name = `surface_concentration_mol_per_m3[${id}]`;
    return /[",\r\n]/.test(name) ? '"' + name.replace(/"/g, '""') + '"' : name;
  });
  const rows = [["trace_index","scan_rate_v_per_s","point_index","time_s","voltage_v",
    "current_density_anodic_positive_a_per_m2", ...columns].join(",")];
  traces.forEach((trace, index) => {
    const indices = species.map(id => trace.state_ids.indexOf(id));
    trace.voltage_v.forEach((voltage, point) => {
      const surface = trace.surface_concentration_mol_per_m3[point];
      rows.push([index, trace.scan_rate_v_per_s, point, trace.times_s[point], voltage,
        trace.current_density_a_per_m2[point], ...indices.map(i => surface[i] ?? "")].join(","));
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

function ConcentrationPanel({traces}: {traces: CVTrace[]}) {
  const [index, setIndex] = useState(0);
  const trace = traces[index] ?? traces[0];
  return <section className="result-panel" aria-label="Concentration results">
    <div className="panel-title-row">
      <div><h2>Concentrations at the electrode</h2><p>Dissolved species at the electrode surface throughout the scan.</p></div>
      {traces.length > 1 && <label className="concentration-rate">Scan rate
        <select aria-label="Concentration scan rate" value={traces.indexOf(trace)} onChange={e => setIndex(Number(e.target.value))}>
          {traces.map((item, i) => <option key={i} value={i}>{item.scan_rate_v_per_s} V/s</option>)}
        </select>
      </label>}
    </div>
    <div className="plot-frame">
      <Suspense fallback={<p>Drawing concentrations…</p>}><ConcentrationChart trace={trace}/></Suspense>
    </div>
    <div className="trace-legend" aria-label="Concentration species">{trace.state_ids.map((id, i) =>
      <span key={id}><i style={{background:colors[i % colors.length]}}/>{id}</span>)}</div>
    {trace.waiting_time_s > 0 && <details className="wait-concentrations" open>
      <summary>Bulk concentrations during the {trace.waiting_time_s} s chemical wait</summary>
      <table><caption>Concentration in mol/m³, before the electrode rest and scan</caption>
        <thead><tr><th scope="col">Species</th><th scope="col">Before wait</th><th scope="col">After wait</th></tr></thead>
        <tbody>{trace.state_ids.map((id, i) => <tr key={id}><th scope="row">{id}</th>
          <td>{Number(trace.bulk_before_wait_mol_per_m3[i].toPrecision(5))}</td>
          <td>{Number(trace.bulk_after_wait_mol_per_m3[i].toPrecision(5))}</td></tr>)}</tbody>
      </table>
    </details>}
  </section>;
}

type PlotProps = {
  name: string;
  traces: CVTrace[];
  running: boolean;
  message: string;
  error: string;
};

export function PlotPanel({name, traces, running, message, error}: PlotProps) {
  return <><section className="result-panel" aria-label="Simulation result panel">
    <div className="panel-title-row">
      <div><h2>Cyclic voltammogram</h2><p>Anodic current positive · cathodic current negative</p></div>
      <button onClick={() => downloadCsv(name, traces)} disabled={!traces.length} aria-label="Download CSV"><Download size={15}/> CSV</button>
    </div>
    <div className="plot-frame">
      {traces.length > 0 ? <Suspense fallback={<p>Drawing traces…</p>}><TraceChart traces={traces}/></Suspense> : <div className="plot-placeholder">
        <div className="plot-placeholder-grid"/><div className="plot-placeholder-axis x"/><div className="plot-placeholder-axis y"/>
        <span className="plot-placeholder-label">{running ? "Computing the scan…" : "Run a simulation to plot current and concentrations."}</span>
      </div>}
    </div>
    {traces.length > 0 && <div className="trace-legend" aria-label="CV traces">
      {traces.map((trace, i) => <span key={i}><i style={{background:colors[i % colors.length]}}/>{trace.scan_rate_v_per_s} V/s</span>)}
    </div>}
    <p role="status" aria-live="polite" className="run-status">{message}</p>
    {error && <p className="error-text" role="alert">{error}</p>}
    {traces.length > 0 && <details className="scan-resolution">
      <summary>Solver resolution</summary>
      <ul>{traces.map((trace, i) => <li key={i}>{trace.scan_rate_v_per_s} V/s · {trace.resolution.points_per_segment} points per segment · {trace.resolution.time_substeps} substeps per interval · grid growth factor {Number(trace.resolution.grid_growth_factor.toPrecision(5))}</li>)}</ul>
    </details>}
  </section>
    {traces.length > 0 && <ConcentrationPanel traces={traces}/>}
  </>;
}
