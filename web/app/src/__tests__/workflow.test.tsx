import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import App from "../App";
import { parseGraphYaml, validateGraphCase } from "../domain/validation";
import { cloneCase, presets } from "../domain/presets";
import { simulationCsv } from "../components/PlotPanel";

type Request = {id:number; payload:{experiment:{scan_rate_v_per_s:number}}};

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
  fireEvent.click(screen.getByRole("button", {name:"Add scan rate"}));
  fireEvent.change(screen.getByLabelText("Scan rate 2 V/s"), {target:{value:"0.3"}});
  fireEvent.click(screen.getByRole("button", {name:"Run CV simulation"}));
  const worker = WorkerStub.instances[0];
  expect(worker.requests[0].payload.experiment.scan_rate_v_per_s).toBe(0.1);
  await act(async () => worker.onmessage?.({data:{id:worker.requests[0].id, type:"result",
    voltage_v:[0.45,0.4], times_s:[0,0.5], current_density_a_per_m2:[0,0.15]}}));
  expect(screen.getByLabelText("CV traces")).toHaveTextContent("0.1 V/s");
  expect(worker.requests[1].payload.experiment.scan_rate_v_per_s).toBe(0.3);
  fireEvent.change(screen.getByLabelText("Cycles"), {target:{value:"2"}});
  expect(worker.terminate).toHaveBeenCalledOnce();
  expect(screen.getByRole("button", {name:"Run CV simulation"})).toBeEnabled();
  expect(screen.getByRole("button", {name:"Download CSV"})).toBeDisabled();
  await act(async () => worker.onmessage?.({data:{id:worker.requests[1].id, type:"error", message:"stale"}}));
  expect(screen.queryByText("stale")).toBeNull();
});

it("imports a native case with optional fields omitted and rejects unsupported kinetics", () => {
  const {graph,experiment} = presets.E;
  const parsed = parseGraphYaml(JSON.stringify({graph,experiment:{e_start_volt:0.5,e_vertex_volt:-0.5,scan_rate_v_per_s:0.1}}));
  expect(parsed.validation.ok).toBe(true);
  expect(parsed.caseData?.experiment).toMatchObject({cycles:2,points_per_segment:240,rest_dt_s:0.001});
  const unsupported = cloneCase({name:"example",graph,experiment});
  unsupported.graph.events[0].kinetics = "tafel";
  expect(validateGraphCase(unsupported).ok).toBe(false);
});

it("exports every voltage, current and time sample in the original order", () => {
  const csv = simulationCsv([{scan_rate_v_per_s:0.1,voltage_v:Float64Array.of(0.1,0,0.1),
    times_s:Float64Array.of(0,1,2),current_density_a_per_m2:Float64Array.of(0,1,-2)}]);
  expect(csv.split("\n").slice(1)).toEqual(["0,0.1,0,0,0.1,0", "0,0.1,1,1,0,1", "0,0.1,2,2,0.1,-2"]);
});
