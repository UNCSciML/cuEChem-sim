import { useMemo } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { CVTrace } from "../domain/types";
import { colors } from "./PlotPanel";

export default function ConcentrationChart({trace}: {trace: CVTrace}) {
  const points = useMemo(() => Array.from(trace.times_s, (time, index) => ({
    time, species: trace.surface_concentration_mol_per_m3[index]
  })), [trace]);
  return <ResponsiveContainer width="100%" height="100%">
    <LineChart data={points} margin={{top: 18, right: 22, bottom: 22, left: 11}}>
      <CartesianGrid strokeDasharray="3 3" stroke="#dce4df"/>
      <XAxis dataKey="time" type="number" domain={["dataMin", "dataMax"]}
        tickFormatter={v => String(Number(Number(v).toPrecision(3)))}
        label={{value:"Scan time (s)", position:"insideBottom", offset:-12}}/>
      <YAxis domain={["auto", "auto"]} tickFormatter={v => String(Number(Number(v).toPrecision(3)))}
        label={{value:"Concentration (mol/m³)", angle:-90, position:"insideLeft", style:{textAnchor:"middle"}}}/>
      <Tooltip labelFormatter={v => `${Number(v).toPrecision(4)} s`}
        formatter={(value, name) => [`${Number(value).toPrecision(4)} mol/m³`, name]}/>
      {trace.state_ids.map((id, index) => <Line key={id} name={id}
        dataKey={point => point.species[index]} type="linear"
        stroke={colors[index % colors.length]} strokeWidth={2} dot={false} isAnimationActive={false}/>)}
    </LineChart>
  </ResponsiveContainer>;
}
