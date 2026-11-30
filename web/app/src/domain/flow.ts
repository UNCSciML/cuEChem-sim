import type { Edge, Node } from "@xyflow/react";
import type { CVGraphCase, Participant, ReactionEvent } from "./types";
import type { LayoutPositions, Selection } from "./editing";

const speciesX = 80;
const layerWidth = 190;
const rowHeight = 92;

function participantLabel(participant: Participant): string {
  const stoich = participant.nu && participant.nu !== 1 ? `${participant.nu} ` : "";
  const order = participant.order !== undefined && participant.order !== participant.nu ? `, order ${participant.order}` : "";
  return `${stoich}${participant.state}${order}`;
}

function reactionClass(event: ReactionEvent): string {
  if (event.context === "electrode" || event.context === "interface") return "reaction interface";
  return "reaction bulk-reaction";
}

export function buildFlowElements(
  caseData: CVGraphCase,
  selection: Selection | null = null,
  layoutPositions: LayoutPositions = {}
): { nodes: Node[]; edges: Edge[] } {
  const defaultPositions = layeredDefaultPositions(caseData);
  const stateNodes: Node[] = caseData.graph.states.map((state, index) => ({
    id: `state:${state.id}`,
    type: "default",
    className: `species bulk ${
      selection?.kind === "state" && selection.id === state.id ? "selected-node" : ""
    }`,
    data: { label: state.id },
    position: layoutPositions[`state:${state.id}`] ?? defaultPositions[`state:${state.id}`] ?? { x: speciesX, y: 40 + index * rowHeight }
  }));

  const eventNodes: Node[] = caseData.graph.events.map((event, index) => ({
    id: `event:${event.id}`,
    type: "default",
    className: `${reactionClass(event)} ${selection?.kind === "event" && selection.id === event.id ? "selected-node" : ""}`,
    data: { label: `${event.id}\n${event.kinetics}` },
    position: layoutPositions[`event:${event.id}`] ?? defaultPositions[`event:${event.id}`] ?? { x: speciesX + layerWidth, y: 42 + index * rowHeight }
  }));

  const edges: Edge[] = caseData.graph.events.flatMap((event) => {
    const inputEdges = event.inputs.map((participant, index) => ({
      id: `edge:${participant.state}:${event.id}:in:${index}`,
      source: `state:${participant.state}`,
      target: `event:${event.id}`,
      label: participantLabel(participant),
      type: "smoothstep"
    }));
    const outputEdges = event.outputs.map((participant, index) => ({
      id: `edge:${event.id}:${participant.state}:out:${index}`,
      source: `event:${event.id}`,
      target: `state:${participant.state}`,
      label: participantLabel(participant),
      type: "smoothstep"
    }));
    return [...inputEdges, ...outputEdges];
  });

  return { nodes: [...stateNodes, ...eventNodes], edges };
}

function layeredDefaultPositions(caseData: CVGraphCase): LayoutPositions {
  const depths = new Map<string, number>();
  const lockedStates = new Set<string>();
  caseData.graph.states.forEach((state) => depths.set(`state:${state.id}`, 0));

  caseData.graph.events.forEach((event, eventIndex) => {
    const inputDepth = Math.max(
      0,
      ...event.inputs.map((participant) => depths.get(`state:${participant.state}`) ?? 0)
    );
    const eventDepth = inputDepth + 1;
    depths.set(`event:${event.id}`, eventDepth);
    event.inputs.forEach((participant) => lockedStates.add(participant.state));
    event.outputs.forEach((participant) => {
      if (lockedStates.has(participant.state)) return;
      const key = `state:${participant.state}`;
      depths.set(key, Math.max(depths.get(key) ?? 0, eventDepth + 1));
    });
    if (!depths.has(`event:${event.id}`)) depths.set(`event:${event.id}`, eventIndex * 2 + 1);
  });

  const layerCounts = new Map<number, number>();
  const positions: LayoutPositions = {};
  const orderedKeys = [
    ...caseData.graph.states.map((state) => `state:${state.id}`),
    ...caseData.graph.events.map((event) => `event:${event.id}`)
  ].sort((left, right) => {
    const depthDelta = (depths.get(left) ?? 0) - (depths.get(right) ?? 0);
    if (depthDelta !== 0) return depthDelta;
    return left.localeCompare(right);
  });

  orderedKeys.forEach((key) => {
    const depth = depths.get(key) ?? 0;
    const row = layerCounts.get(depth) ?? 0;
    layerCounts.set(depth, row + 1);
    positions[key] = {
      x: speciesX + depth * layerWidth,
      y: 40 + row * rowHeight + (key.startsWith("event:") ? 2 : 0)
    };
  });

  return positions;
}
