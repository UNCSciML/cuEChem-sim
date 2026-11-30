import { useMemo, useState } from "react";
import { Grid2X2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { CVTrace } from "../domain/types";
import { colors } from "./PlotPanel";

export default function TraceChart({traces}: {traces: CVTrace[]}) {
  const lines = useMemo(() => traces.map(trace => ({
    label: `${trace.scan_rate_v_per_s} V/s`,
    points: Array.from(trace.voltage_v, (voltage_v, index) => ({
      voltage_v, current_density: trace.current_density_a_per_m2[index]
    }))
  })), [traces]);
  const [zoom, setZoom] = useState(1);
  const [grid, setGrid] = useState(true);
  const extent = useMemo(() => {
    let low = Infinity, high = -Infinity;
    for (const trace of traces) {
      for (const value of trace.voltage_v) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }
    return [low, high];
  }, [traces]);
  const midpoint = (extent[0] + extent[1]) / 2;
  const span = (extent[1] - extent[0]) / (2 * zoom);
  return <>
    <div className="chart-tools" aria-label="CV plot controls">
      <button title="Zoom in" aria-label="Zoom in on potential" onClick={() => setZoom(value => Math.min(value * 2, 64))}><ZoomIn size={14}/></button>
      <button title="Zoom out" aria-label="Zoom out on potential" onClick={() => setZoom(value => Math.max(value / 2, 0.25))}><ZoomOut size={14}/></button>
      <button title="Reset voltage axis" aria-label="Reset voltage axis" onClick={() => setZoom(1)}><RotateCcw size={14}/></button>
      <button title="Toggle grid" aria-label="Toggle chart grid" aria-pressed={grid} onClick={() => setGrid(!grid)}><Grid2X2 size={14}/></button>
    </div>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart margin={{top: 35, right: 20, bottom: 22, left: 11}}>
        {grid && <CartesianGrid strokeDasharray="3 3" stroke="#dce4df"/>}
        <XAxis dataKey="voltage_v" type="number" domain={[midpoint-span,midpoint+span]} allowDataOverflow
          tickFormatter={v => Number(v).toPrecision(3)} label={{value:"Potential (V)", position:"insideBottom", offset:-12}}/>
        <YAxis type="number" domain={["auto","auto"]} tickFormatter={v => Number(Number(v).toPrecision(3)).toString()}
          label={{value:"Current density (A/m²)", angle:-90, position:"insideLeft", style:{textAnchor:"middle"}}}/>
        <ReferenceLine y={0} stroke="#82948d"/>
        <Tooltip labelFormatter={v => `${Number(v).toPrecision(4)} V`} formatter={(v, label) => [`${Number(v).toPrecision(4)} A/m²`, label]}/>
        {lines.map((trace,i) => <Line key={i} type="linear" data={trace.points} dataKey="current_density" name={trace.label}
          dot={false} stroke={colors[i % colors.length]} strokeWidth={2} isAnimationActive={false}/>)}
      </LineChart>
    </ResponsiveContainer>
  </>;
}
