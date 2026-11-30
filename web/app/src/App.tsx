import { useEffect, useRef, useState } from "react";
import { BookOpen, Download, FileUp, Play, RotateCcw, Square } from "lucide-react";
import { GraphCanvas } from "./components/GraphCanvas";
import { PlotPanel } from "./components/PlotPanel";
import { StructuredEditor } from "./components/StructuredEditor";
import { makeNewEvent, makeNewSpecies, type LayoutPositions, type NewEventKind, type Selection } from "./domain/editing";
import { caseToYaml, cloneCase, presetNames, presets } from "./domain/presets";
import type { CVGraphCase, CVTrace } from "./domain/types";
import { parseGraphYaml, validateGraphCase } from "./domain/validation";
import { BrowserSolver } from "./services/simulation";

export default function App() {
  const [caseData, setCaseData] = useState<CVGraphCase>(() => cloneCase(presets.EC));
  const [preset, setPreset] = useState("EC");
  const [selection, setSelection] = useState<Selection>({kind: "experiment", id: "cv"});
  const [layout, setLayout] = useState<LayoutPositions>({});
  const [traces, setTraces] = useState<CVTrace[]>([]);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const solver = useRef(new BrowserSolver());
  const generation = useRef(0);
  const validation = validateGraphCase(caseData);

  useEffect(() => () => {
    generation.current++;
    solver.current.stop();
  }, []);

  function cancel() {
    generation.current++;
    solver.current.stop();
    setRunning(false);
    setMessage("Simulation cancelled.");
  }

  function changeCase(next: CVGraphCase, presetName = "Custom") {
    if (running) cancel();
    setTraces([]);
    setMessage("");
    setError("");
    setNotice("");
    setCaseData(next);
    setPreset(presetName);
  }

  function loadCase(next: CVGraphCase, presetName = "Custom") {
    changeCase(next, presetName);
    setSelection({kind: "experiment", id: "cv"});
    setLayout({});
  }

  function loadPreset(name: string) {
    if (presets[name]) loadCase(cloneCase(presets[name]), name);
  }

  async function importCase(file?: File) {
    if (!file) return;
    try {
      const parsed = parseGraphYaml(await file.text());
      if (parsed.caseData) loadCase(parsed.caseData);
      else setNotice(parsed.validation.messages.join(" "));
    } catch (problem) { setNotice(problem instanceof Error ? problem.message : "Could not read the file."); }
  }

  function exportCase() {
    const url = URL.createObjectURL(new Blob([caseToYaml(caseData)], {type: "text/yaml"}));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${caseData.graph.name || "mechanism"}.yaml`;
    anchor.click();
    URL.revokeObjectURL(url);
  }

  function addSpecies() {
    const species = makeNewSpecies(caseData);
    changeCase({...caseData, graph: {...caseData.graph, states: [...caseData.graph.states, species]}});
    setSelection({kind: "state", id: species.id});
  }

  function addEvent(kind: NewEventKind) {
    if (caseData.graph.states.length < 2) { setNotice("Add two species before creating a reaction step."); return; }
    const event = makeNewEvent(caseData, kind);
    changeCase({...caseData, graph: {...caseData.graph, events: [...caseData.graph.events, event]}});
    setSelection({kind: "event", id: event.id});
  }

  function deleteSpecies(id: string) {
    if (caseData.graph.events.some(event => [...event.inputs, ...event.outputs].some(part => part.state === id))) {
      setNotice(`Remove references to species '${id}' from the reactions before deleting it.`);
      return;
    }
    changeCase({...caseData, graph: {...caseData.graph, states: caseData.graph.states.filter(state => state.id !== id)}});
    setSelection({kind: "experiment", id: "cv"});
  }

  function deleteEvent(id: string) {
    changeCase({...caseData, graph: {...caseData.graph, events: caseData.graph.events.filter(event => event.id !== id)}});
    setSelection({kind: "experiment", id: "cv"});
  }

  function toggle(next: Selection) {
    setSelection(selection.kind === next.kind && selection.id === next.id ? {kind: "experiment", id: "cv"} : next);
  }

  async function runSimulation() {
    if (running || !validation.ok) return;
    const version = ++generation.current;
    const scanRate = caseData.experiment.scan_rate_v_per_s;
    const rates = Array.isArray(scanRate) ? scanRate : [scanRate];
    setTraces([]);
    setError("");
    setRunning(true);
    const start = performance.now();
    try {
      for (const [index, rate] of rates.entries()) {
        const label = `Scan ${index + 1} of ${rates.length} · ${rate} V/s`;
        setMessage(label);
        const trace = await solver.current.run(caseData, rate, update => setMessage(`${label} · ${update}`));
        if (generation.current !== version) return;
        setTraces(previous => [...previous, trace]);
      }
      const duration = ((performance.now() - start) / 1000).toFixed(2);
      setMessage(`${rates.length} ${rates.length === 1 ? "scan" : "scans"} completed in ${duration} s`);
    } catch (problem) {
      if (generation.current !== version) return;
      setMessage("");
      setError(problem instanceof Error ? problem.message : "The simulation failed.");
    } finally {
      if (generation.current === version) setRunning(false);
    }
  }

  return <div className="app-shell">
    <header className="topbar">
      <div className="brand-block"><span aria-hidden="true" className="brand-mark">cu</span>
        <h1>cuEChem-sim</h1><span className="product-label">CV simulator</span>
      </div>
      <a className="manual-link" href="../"><BookOpen size={16}/> Simulator manual</a>
    </header>
    <main className="workbench">
      <div className="casebar">
        <div className="case-actions">
          <label htmlFor="preset-select">Preset</label>
          <select id="preset-select" value={preset} onChange={e => loadPreset(e.target.value)}>
            {presetNames.map(name => <option key={name}>{name}</option>)}
            {preset === "Custom" && <option>Custom</option>}
          </select>
          <button onClick={() => fileInput.current?.click()} title="Import YAML"><FileUp size={16}/> Import</button>
          <button onClick={exportCase} title="Export YAML"><Download size={16}/> Export</button>
          <button onClick={() => loadPreset(preset === "Custom" ? "EC" : preset)} title="Reset case"><RotateCcw size={15}/> Reset</button>
          <input ref={fileInput} type="file" className="hidden-input" aria-label="Import graph file" accept=".yaml,.yml,.json" onChange={e => {
            void importCase(e.target.files?.[0]);
            e.target.value = "";
          }}/>
        </div>
        <div className="run-controls">
          <span className="execution-label">Runs on this device</span>
          {running ? <button onClick={cancel}><Square size={15}/> Cancel</button> :
            <button className="run-button" disabled={!validation.ok} onClick={runSimulation}><Play size={16}/> Run CV simulation</button>}
        </div>
      </div>
      <div className="workbench-grid">
        <StructuredEditor caseData={caseData} selection={selection}
          openSpeciesId={selection.kind === "state" ? selection.id : null}
          openEventId={selection.kind === "event" ? selection.id : null}
          onSelect={setSelection} onToggleSpecies={id => toggle({kind:"state", id})} onToggleEvent={id => toggle({kind:"event", id})}
          onChange={changeCase} onAddSpecies={addSpecies} onAddEvent={addEvent} onDeleteSpecies={deleteSpecies} onDeleteEvent={deleteEvent}/>
        <div className="center-panel">
          <GraphCanvas key={caseData.graph.states.map(s => s.id).join("|") + caseData.graph.events.map(e => e.id).join("|")}
            caseData={caseData} selection={selection} layoutPositions={layout} onSelect={setSelection} onLayoutChange={setLayout}/>
          {(notice || !validation.ok) && <div role="alert" className="error-text">{notice && <p>{notice}</p>}
            {!validation.ok && validation.messages.map(msg => <p key={msg}>{msg}</p>)}</div>}
          <PlotPanel name={caseData.graph.name} traces={traces} message={message} error={error} running={running}/>
        </div>
      </div>
    </main>
  </div>;
}
