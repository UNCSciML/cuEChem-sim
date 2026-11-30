import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import App from "../App";
import { parseGraphYaml, validateGraphCase } from "../domain/validation";
import { caseToYaml, cloneCase, presets } from "../domain/presets";
import { simulationCsv } from "../components/PlotPanel";

import { BrowserSolver } from "../services/simulation";
import type { SolverConfig } from "../domain/types";

type Request = {id: number; config: SolverConfig; payload: {experiment: {scan_rate_v_per_s: number; points_per_segment: number}}};

const result = {
  type: "result", times_s: [0, 0.5], voltage_v: [0.45, 0.4], current_density_a_per_m2: [0.15, -0.1],
  state_ids: ["Ox", "Red"], surface_concentration_mol_per_m3: [[1, 0], [0.8, 0.2]],
  bulk_before_wait_mol_per_m3: [1, 0], bulk_after_wait_mol_per_m3: [0.9, 0.1],
  resolution: {points_per_segment: 180, time_substeps: 2, grid_growth_factor: 1.03}
};

class WorkerStub {
  static instances: WorkerStub[] = [];
  requests: Request[] = [];
  onmessage?: (event: {data: object}) => void;
  terminate = vi.fn();
  constructor() { WorkerStub.instances.push(this); }
  postMessage(request: Request) { this.requests.push(request); }
}

afterEach(() => {
  vi.unstubAllGlobals();
  WorkerStub.instances = [];
});

it("uses scalar rates in sequence, shows a partial trace and cancels the outstanding scan on edit", async () => {
  vi.stubGlobal("Worker", WorkerStub);
  render(<App/>);
  const automatic = screen.getByRole("checkbox", {name:"Automatic timestep configuration"});
  expect(automatic).toBeChecked();
  expect(screen.queryByLabelText("Time substeps")).not.toBeInTheDocument();
  const rates = screen.getByRole("textbox", {name:"Scan rates (V/s)"});
  fireEvent.change(rates, {target:{value:"0.1,"}});
  expect(screen.getByRole("button", {name:"Run CV simulation"})).toBeDisabled();
  fireEvent.change(rates, {target:{value:"0.1, 3e-1"}});
  fireEvent.change(screen.getByLabelText("Chemical waiting time (s)"), {target:{value:"3"}});
  expect(rates).toHaveValue("0.1, 3e-1");
  fireEvent.click(screen.getByRole("button", {name:"Run CV simulation"}));
  const worker = WorkerStub.instances[0];
  expect(worker.requests[0].payload.experiment.scan_rate_v_per_s).toBe(0.1);
  expect(worker.requests[0].config).toEqual({resolution_policy:{}, waiting_time_s:3});
  await act(async () => worker.onmessage?.({data:{...result, id:worker.requests[0].id}}));
  expect(screen.getByLabelText("CV traces")).toHaveTextContent("0.1 V/s");
  expect(worker.requests[1].payload.experiment.scan_rate_v_per_s).toBe(0.3);
  fireEvent.change(screen.getByLabelText("Cycles"), {target:{value:"2"}});
  expect(worker.terminate).toHaveBeenCalledOnce();
  expect(screen.getByRole("button", {name:"Run CV simulation"})).toBeEnabled();
  expect(screen.getByRole("button", {name:"Download CSV"})).toBeDisabled();
  await act(async () => worker.onmessage?.({data:{id:worker.requests[1].id, type:"error", message:"stale"}}));
  expect(screen.queryByText("stale")).toBeNull();
  fireEvent.click(automatic);
  fireEvent.change(screen.getByLabelText("Time substeps"), {target:{value:"2.5"}});
  expect(screen.getByRole("button", {name:"Run CV simulation"})).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Time substeps"), {target:{value:"4"}});
  fireEvent.change(screen.getByLabelText("Points per segment"), {target:{value:"80"}});
  fireEvent.click(screen.getByRole("button", {name:"Run CV simulation"}));
  const manual = WorkerStub.instances[1].requests[0];
  expect(manual.config).toMatchObject({resolution_policy:null, waiting_time_s:3, time_substeps:4});
  expect(manual.payload.experiment.points_per_segment).toBe(80);
  fireEvent.click(screen.getByRole("button", {name:"Cancel"}));
});

it("imports a native case with optional fields omitted and rejects unsupported kinetics", () => {
  const {graph,experiment} = presets.E;
  const parsed = parseGraphYaml(JSON.stringify({graph,experiment:{e_start_volt:0.5,e_vertex_volt:-0.5,scan_rate_v_per_s:0.1}}));
  expect(parsed.validation.ok).toBe(true);
  expect(parsed.caseData?.experiment).toMatchObject({cycles:2,points_per_segment:240,rest_dt_s:0.001});
  expect(parsed.caseData?.config).toEqual({waiting_time_s:0, resolution_policy:{}});
  const manual = {...presets.E, config:{waiting_time_s:0.5, resolution_policy:null, time_substeps:3, grid_points:128}};
  expect(parseGraphYaml(caseToYaml(manual)).caseData).toEqual(manual);
  const customPolicy = {...presets.E, config:{waiting_time_s:0.5, resolution_policy:{max_work_factor:1.5}}};
  expect(parseGraphYaml(caseToYaml(customPolicy)).caseData).toEqual(customPolicy);
  expect(parseGraphYaml(caseToYaml({...manual, config:{waiting_time_s:-1}})).validation.ok).toBe(false);
  const unsupported = cloneCase({name:"example",graph,experiment});
  unsupported.graph.events[0].kinetics = "tafel";
  expect(validateGraphCase(unsupported).ok).toBe(false);
});

it("converts native reduction current once and exports anodic current and species in scan order", async () => {
  vi.stubGlobal("Worker", WorkerStub);
  const solver = new BrowserSolver();
  const testCase = {...presets.E, config:{waiting_time_s:0.5, resolution_policy:null}};
  const pending = solver.run(testCase, 0.1, () => {});
  const worker = WorkerStub.instances[0];
  worker.onmessage?.({data:{...result, state_ids:['Ox,"a"', 'Red'], id:worker.requests[0].id}});
  const trace = await pending;
  expect(Array.from(trace.current_density_a_per_m2)).toEqual([-0.15, 0.1]);
  expect(trace.waiting_time_s).toBe(0.5);
  expect(trace.bulk_before_wait_mol_per_m3).toEqual(result.bulk_before_wait_mol_per_m3);
  expect(trace.bulk_after_wait_mol_per_m3).toEqual(result.bulk_after_wait_mol_per_m3);
  expect(trace.resolution).toEqual(result.resolution);
  expect(simulationCsv([trace]).split("\n")).toEqual([
    'trace_index,scan_rate_v_per_s,point_index,time_s,voltage_v,current_density_anodic_positive_a_per_m2,"surface_concentration_mol_per_m3[Ox,""a""]",surface_concentration_mol_per_m3[Red]',
    "0,0.1,0,0,0.45,-0.15,1,0", "0,0.1,1,0.5,0.4,0.1,0.8,0.2"
  ]);
  solver.stop();
});
