import { useState } from "react";
import { manualFields, withSolverDefaults } from "../domain/protocol";
import { Plus, Trash2 } from "lucide-react";
import type { CVGraphCase, CVExperiment, GraphState, Participant, ReactionEvent, SolverConfig } from "../domain/types";
import type { NewEventKind, Selection } from "../domain/editing";
import { normalizeEventForKinetics } from "../domain/editing";

type StructuredEditorProps = {
  caseData: CVGraphCase;
  selection: Selection | null;
  openSpeciesId: string | null;
  openEventId: string | null;
  onSelect: (selection: Selection) => void;
  onToggleSpecies: (id: string) => void;
  onToggleEvent: (id: string) => void;
  onChange: (caseData: CVGraphCase) => void;
  onAddSpecies: () => void;
  onAddEvent: (kind: NewEventKind) => void;
  onDeleteSpecies: (id: string) => void;
  onDeleteEvent: (id: string) => void;
};

function numericInputValue(value: unknown): string | number {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  return typeof value === "number" ? value : String(value);
}

function toNumber(value: string): number {
  return value === "" ? Number.NaN : Number(value);
}

function defaultParticipant(stateIds: string[]): Participant {
  return { state: stateIds[0] ?? "", nu: 1, order: 1 };
}

function participantRows(participants: Participant[], stateIds: string[]): Participant[] {
  return participants.length > 0 ? participants : [defaultParticipant(stateIds)];
}

function updateParticipant(participants: Participant[], index: number, patch: Partial<Participant>, stateIds: string[]) {
  return participantRows(participants, stateIds).map((participant, itemIndex) =>
    itemIndex === index ? { ...participant, ...patch } : participant
  );
}

function addParticipant(participants: Participant[], stateIds: string[]) {
  const rows = participantRows(participants, stateIds);
  return [...rows, defaultParticipant(stateIds)];
}

function removeParticipant(participants: Participant[], index: number, stateIds: string[]) {
  const rows = participantRows(participants, stateIds);
  if (rows.length <= 1) return rows;
  return rows.filter((_, itemIndex) => itemIndex !== index);
}

export function StructuredEditor({
  caseData,
  selection,
  openSpeciesId,
  openEventId,
  onSelect,
  onToggleSpecies,
  onToggleEvent,
  onChange,
  onAddSpecies,
  onAddEvent,
  onDeleteSpecies,
  onDeleteEvent,
}: StructuredEditorProps) {
  const stateIds = caseData.graph.states.map((item) => item.id);
  const [speciesMenuOpen, setSpeciesMenuOpen] = useState(false);
  const [eventMenuOpen, setEventMenuOpen] = useState(false);

  function addBulkSpecies() {
    setSpeciesMenuOpen(false);
    onAddSpecies();
  }

  function addReaction(kind: NewEventKind) {
    setEventMenuOpen(false);
    onAddEvent(kind);
  }

  function patchState(id: string, patch: Partial<GraphState>) {
    const nextStates = caseData.graph.states.map((item) => (item.id === id ? { ...item, ...patch } : item));
    const nextEvents =
      patch.id && patch.id !== id
        ? caseData.graph.events.map((item) => ({
            ...item,
            inputs: item.inputs.map((participant) =>
              participant.state === id ? { ...participant, state: String(patch.id) } : participant
            ),
            outputs: item.outputs.map((participant) =>
              participant.state === id ? { ...participant, state: String(patch.id) } : participant
            )
          }))
        : caseData.graph.events;
    onChange({
      ...caseData,
      graph: { ...caseData.graph, states: nextStates, events: nextEvents }
    });
    if (patch.id && patch.id !== id) onSelect({ kind: "state", id: String(patch.id) });
  }

  function patchEvent(id: string, patch: Partial<ReactionEvent>) {
    const nextEvents = caseData.graph.events.map((item) => (item.id === id ? { ...item, ...patch } : item));
    onChange({ ...caseData, graph: { ...caseData.graph, events: nextEvents } });
    if (patch.id && patch.id !== id) onSelect({ kind: "event", id: String(patch.id) });
  }

  const config = withSolverDefaults(caseData.config);
  const automatic = config.resolution_policy !== null;

  function patchConfig(patch: SolverConfig) {
    onChange({ ...caseData, config: { ...config, ...patch } });
  }

  function patchExperiment(patch: Partial<CVExperiment>) {
    onChange({ ...caseData, experiment: { ...caseData.experiment, ...patch } });
  }

  function patchGraphName(name: string) {
    onChange({ ...caseData, graph: { ...caseData.graph, name } });
  }

  return (
    <aside className="right-panel" aria-label="Structured graph editor">
      <section>
        <div className="panel-title-row compact">
          <h2>Graph</h2>
        </div>
        <div className="editor-card">
          <label>
            Graph name
            <input value={caseData.graph.name} onChange={(event) => patchGraphName(event.target.value)} />
          </label>
        </div>
      </section>

      <section>
        <div className="panel-title-row compact">
          <h2>Species</h2>
          <div className="add-menu-wrap">
            <button
              className="icon-command square"
              aria-label="Add species"
              aria-expanded={speciesMenuOpen}
              aria-haspopup="menu"
              onClick={() => {
                setSpeciesMenuOpen((open) => !open);
                setEventMenuOpen(false);
              }}
              title="Add species"
            >
              <Plus size={16} />
            </button>
            {speciesMenuOpen && (
              <div className="add-menu" role="menu" aria-label="Species types">
                <button role="menuitem" onClick={addBulkSpecies}>
                  Bulk species
                </button>
              </div>
            )}
          </div>
        </div>
        <div className="list-table">
          {caseData.graph.states.map((item) => (
            <div key={item.id} className="accordion-item">
              <button
                className={selection?.kind === "state" && selection.id === item.id ? "list-row active" : "list-row"}
                aria-expanded={openSpeciesId === item.id}
                onClick={() => onToggleSpecies(item.id)}
              >
                <strong>{item.id}</strong>
                <span>{item.phase ?? "bulk"}</span>
              </button>
              {openSpeciesId === item.id && (
                <div className="editor-card">
                  <label>
                    Species ID
                    <input
                      defaultValue={item.id}
                      onBlur={(eventValue) => {
                        const next = eventValue.target.value.trim();
                        if (next && !stateIds.includes(next)) patchState(item.id, { id: next });
                        else eventValue.target.value = item.id;
                      }}
                    />
                  </label>
                  <label>
                    Initial concentration (mol/m³)
                    <input
                      type="number" step="any"
                      value={numericInputValue(item.initial)}
                      onChange={(eventValue) => patchState(item.id, { initial: toNumber(eventValue.target.value) })}
                    />
                  </label>
                  <label>
                    Diffusion (m²/s)
                    <input
                      type="number" step="any"
                      value={numericInputValue(item.diffusion_m2_per_s)}
                      onChange={(eventValue) =>
                        patchState(item.id, { diffusion_m2_per_s: toNumber(eventValue.target.value) })
                      }
                    />
                  </label>
                  <div className="editor-card-actions">
                    <button className="danger-button" onClick={() => onDeleteSpecies(item.id)}>
                      <Trash2 size={15} />
                      Delete species
                    </button>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      <section>
        <div className="panel-title-row compact">
          <h2>Reaction Steps</h2>
          <div className="add-menu-wrap">
            <button
              className="icon-command square"
              aria-label="Add reaction step"
              aria-expanded={eventMenuOpen}
              aria-haspopup="menu"
              onClick={() => {
                setEventMenuOpen((open) => !open);
                setSpeciesMenuOpen(false);
              }}
              title="Add reaction step"
            >
              <Plus size={16} />
            </button>
            {eventMenuOpen && (
              <div className="add-menu" role="menu" aria-label="Reaction step types">
                <button role="menuitem" onClick={() => addReaction("butler_volmer")}>
                  Butler-Volmer
                </button>
                <button role="menuitem" onClick={() => addReaction("mass_action")}>
                  Mass action
                </button>
              </div>
            )}
          </div>
        </div>
        <div className="list-table">
          {caseData.graph.events.map((item) => (
            <div key={item.id} className="accordion-item">
              <button
                className={selection?.kind === "event" && selection.id === item.id ? "list-row active" : "list-row"}
                aria-expanded={openEventId === item.id}
                onClick={() => onToggleEvent(item.id)}
              >
                <strong>{item.id}</strong>
                <span>{item.kinetics}</span>
              </button>
              {openEventId === item.id && (
                <div className="editor-card">
                  <label>
                    Step ID
                    <input defaultValue={item.id} onBlur={eventValue => {
                      const next = eventValue.target.value.trim();
                      if (next && !caseData.graph.events.some(event => event.id === next)) patchEvent(item.id, {id: next});
                      else eventValue.target.value = item.id;
                    }} />
                  </label>
                  <label>
                    Rate law
                    <select
                      value={item.kinetics}
                      onChange={(eventValue) =>
                        patchEvent(item.id, normalizeEventForKinetics(item, eventValue.target.value as NewEventKind))
                      }
                    >
                      <option value="butler_volmer">Butler-Volmer</option>
                      <option value="mass_action">Mass action</option>
                    </select>
                  </label>
                  {item.kinetics === "mass_action" ? (
                    <>
                      <ParticipantListEditor
                        label="Reactant"
                        participants={item.inputs}
                        stateIds={stateIds}
                        onChange={(inputs) => patchEvent(item.id, { inputs })}
                      />
                      <ParticipantListEditor
                        label="Product"
                        participants={item.outputs}
                        stateIds={stateIds}
                        onChange={(outputs) => patchEvent(item.id, { outputs })}
                      />
                    </>
                  ) : (
                    <>
                      <ParticipantEditor
                        label="Reactant"
                        participant={item.inputs[0]}
                        stateIds={stateIds}
                        onChange={(patch) => patchEvent(item.id, { inputs: updateParticipant(item.inputs, 0, patch, stateIds) })}
                      />
                      <ParticipantEditor
                        label="Product"
                        participant={item.outputs[0]}
                        stateIds={stateIds}
                        onChange={(patch) => patchEvent(item.id, { outputs: updateParticipant(item.outputs, 0, patch, stateIds) })}
                      />
                    </>
                  )}
                  <ParameterEditor event={item} onChange={(parameters) => patchEvent(item.id, { parameters })} />
                  <div className="editor-card-actions">
                    <button className="danger-button" onClick={() => onDeleteEvent(item.id)}>
                      <Trash2 size={15} />
                      Delete step
                    </button>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      <section>
        <div className="panel-title-row compact">
          <h2>CV Protocol</h2>
        </div>
        <div className="protocol-edit-grid">
          <NumberField label="Start V" value={caseData.experiment.e_start_volt} onChange={(value) => patchExperiment({ e_start_volt: value })} />
          <NumberField label="Vertex V" value={caseData.experiment.e_vertex_volt} onChange={(value) => patchExperiment({ e_vertex_volt: value })} />
          <ScanRatesField
            value={caseData.experiment.scan_rate_v_per_s}
            onChange={(rates) => patchExperiment({ scan_rate_v_per_s: rates })}
          />
          <NumberField label="Cycles" value={caseData.experiment.cycles} onChange={(value) => patchExperiment({ cycles: value })} />
          <NumberField label="Temp K" value={caseData.experiment.temperature_kelvin} onChange={(value) => patchExperiment({ temperature_kelvin: value })} />
          <NumberField label="Chemical waiting time (s)" value={config.waiting_time_s}
            onChange={(value) => patchConfig({ waiting_time_s: value })} />
          <NumberField label="Rest s" value={caseData.experiment.rest_time_s ?? 1}
            onChange={(value) => patchExperiment({ rest_time_s: value })} />
          <p className="protocol-note">During the chemical wait, species react in bulk. Electrode rest then holds the starting potential before the sweep.</p>
          {(caseData.experiment.rest_time_s ?? 1) > 0 &&
            <NumberField label="Rest timestep (s)" value={caseData.experiment.rest_dt_s ?? 0.001}
              onChange={(value) => patchExperiment({ rest_dt_s: value })} />}
          <label className="protocol-checkbox">
            <input type="checkbox" checked={automatic}
              onChange={event => patchConfig({ resolution_policy: event.target.checked ? {} : null })}/>
            Automatic timestep configuration
          </label>
          {automatic ? <p className="protocol-note">The planner chooses the scan substeps and mesh growth for each rate, using {caseData.experiment.points_per_segment} output points per segment.</p> :
            <>
              <NumberField label="Points per segment" value={caseData.experiment.points_per_segment}
                onChange={(value) => patchExperiment({ points_per_segment: value })} />
              {manualFields.map(({key, label, initial}) =>
                <NumberField key={key} label={label} value={config[key] ?? initial}
                  onChange={value => patchConfig({ [key]: value })} />)}
            </>
          }
        </div>
      </section>

    </aside>
  );
}

function ScanRatesField({ value, onChange }: {
  value: CVExperiment["scan_rate_v_per_s"];
  onChange: (rates: number[]) => void;
}) {
  // Preserve unfinished decimals and empty tokens while typing; selecting a
  // different preset or importing a case supplies a new array and resets it.
  const [draft, setDraft] = useState<{text: string; rates: number[]} | null>(null);
  const text = draft && draft.rates === value ? draft.text : Array.isArray(value) ? value.join(", ") : String(value);
  return <div className="scan-rates-field">
    <label htmlFor="scan-rates">Scan rates (V/s)</label>
    <input id="scan-rates" type="text" spellCheck={false} value={text} placeholder="0.01, 0.1, 1"
      aria-describedby="scan-rates-help" onChange={event => {
        const next = event.target.value;
        const rates = next.split(",").map(token => {
          const trimmed = token.trim();
          return /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(trimmed) ? Number(trimmed) : NaN;
        });
        setDraft({text: next, rates});
        onChange(rates);
      }} />
    <small id="scan-rates-help">Separate multiple rates with commas.</small>
  </div>;
}

function ParticipantListEditor({
  label,
  participants,
  stateIds,
  onChange
}: {
  label: "Reactant" | "Product";
  participants: Participant[];
  stateIds: string[];
  onChange: (participants: Participant[]) => void;
}) {
  const rows = participantRows(participants, stateIds);
  const itemLabel = label.toLowerCase();
  return (
    <div className="participant-list-editor">
      <div className="field-label-row">
        <span>{label}s</span>
        <button
          className="icon-command square"
          aria-label={`Add ${itemLabel}`}
          title={`Add ${itemLabel}`}
          onClick={() => onChange(addParticipant(participants, stateIds))}
        >
          <Plus size={15} />
        </button>
      </div>
      <div className="participant-list">
        {rows.map((participant, index) => (
          <div className="participant-row" key={index}>
            <ParticipantEditor
              label={`${label} ${index + 1}`}
              participant={participant}
              stateIds={stateIds}
              onChange={(patch) => onChange(updateParticipant(participants, index, patch, stateIds))}
            />
            <button
              className="icon-command square danger-icon"
              aria-label={`Remove ${itemLabel} ${index + 1}`}
              title={`Remove ${itemLabel}`}
              disabled={rows.length <= 1}
              onClick={() => onChange(removeParticipant(participants, index, stateIds))}
            >
              <Trash2 size={15} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

function ParticipantEditor({
  label,
  participant,
  stateIds,
  onChange
}: {
  label: string;
  participant: Participant | undefined;
  stateIds: string[];
  onChange: (patch: Partial<Participant>) => void;
}) {
  const selected = participant ?? { state: stateIds[0] ?? "", nu: 1, order: 1 };
  return (
    <div className="participant-grid">
      <label>
        {label}
        <select value={selected.state} onChange={(event) => onChange({ state: event.target.value })}>
          {stateIds.map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </label>
      <NumberField label="nu" value={selected.nu ?? 1} onChange={(value) => onChange({ nu: value })} />
      <NumberField label="order" value={selected.order ?? selected.nu ?? 1} onChange={(value) => onChange({ order: value })} />
    </div>
  );
}

function ParameterEditor({
  event,
  onChange
}: {
  event: ReactionEvent;
  onChange: (parameters: ReactionEvent["parameters"]) => void;
}) {
  const keys =
    event.kinetics === "mass_action"
      ? ["k_forward_per_s", "k_backward_per_s"]
      : ["n_electrons", "e0_volt", "k0_m_per_s", "alpha"];
  return (
    <div className="parameter-grid">
      {keys.map((key) => (
        <NumberField
          key={key}
          label={key}
          value={Number(event.parameters[key] ?? 0)}
          onChange={(value) => onChange({ ...event.parameters, [key]: value })}
        />
      ))}
    </div>
  );
}

function NumberField({
  label,
  value,
  onChange
}: {
  label: string;
  value: number | string | undefined | null;
  onChange: (value: number) => void;
}) {
  return (
    <label>
      {label}
      <input type="number" step="any" value={numericInputValue(value)} onChange={(event) => onChange(toNumber(event.target.value))} />
    </label>
  );
}
