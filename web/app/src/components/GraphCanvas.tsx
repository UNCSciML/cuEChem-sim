import { Background, Controls, ReactFlow, type NodeChange } from "@xyflow/react";
import { Download, Maximize2, X } from "lucide-react";
import { useState } from "react";
import type { CVGraphCase } from "../domain/types";
import { buildFlowElements } from "../domain/flow";
import type { LayoutPositions, Selection } from "../domain/editing";

type GraphCanvasProps = {
  caseData: CVGraphCase;
  selection: Selection | null;
  layoutPositions: LayoutPositions;
  onSelect: (selection: Selection) => void;
  onLayoutChange: (positions: LayoutPositions) => void;
};

type GraphExportFormat = "svg" | "png";

const nodeWidth = 148;
const nodeHeight = 54;
const svgPadding = 64;

function safeFileStem(value: string): string {
  const normalized = value.trim().replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  return normalized || "cuechem_graph";
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, "-");
}

function xmlEscape(value: unknown): string {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function nodePalette(className = "") {
  if (className.includes("interface")) return { fill: "#fff2e2", stroke: "#9a5b24", text: "#7c4313" };
  if (className.includes("bulk-reaction")) return { fill: "#e8f2fa", stroke: "#2f6d9b", text: "#1e5379" };
  return { fill: "#e9f5f1", stroke: "#136f63", text: "#0f5d54" };
}

export function graphToSvg(caseData: CVGraphCase, selection: Selection | null, layoutPositions: LayoutPositions): string {
  const { nodes, edges } = buildFlowElements(caseData, selection, layoutPositions);
  const minX = nodes.length ? Math.min(...nodes.map((node) => node.position.x)) : 0;
  const minY = nodes.length ? Math.min(...nodes.map((node) => node.position.y)) : 0;
  const maxX = Math.max(...nodes.map((node) => node.position.x + nodeWidth));
  const maxY = Math.max(...nodes.map((node) => node.position.y + nodeHeight));
  const width = Math.max(420, maxX - minX + svgPadding * 2);
  const height = Math.max(260, maxY - minY + svgPadding * 2);
  const offsetX = svgPadding - minX;
  const offsetY = svgPadding - minY;
  const nodeById = new Map(nodes.map((node) => [node.id, node]));

  const edgeMarkup = edges
    .map((edge) => {
      const source = nodeById.get(edge.source);
      const target = nodeById.get(edge.target);
      if (!source || !target) return "";
      const forward = source.position.x <= target.position.x;
      const sourceX = source.position.x + offsetX + (forward ? nodeWidth : 0);
      const targetX = target.position.x + offsetX + (forward ? 0 : nodeWidth);
      const sourceY = source.position.y + offsetY + nodeHeight / 2;
      const targetY = target.position.y + offsetY + nodeHeight / 2;
      const control = Math.max(56, Math.abs(targetX - sourceX) * 0.45);
      const c1x = sourceX + (forward ? control : -control);
      const c2x = targetX - (forward ? control : -control);
      const labelX = (sourceX + targetX) / 2;
      const labelY = (sourceY + targetY) / 2 - 8;
      return `
        <path d="M ${sourceX} ${sourceY} C ${c1x} ${sourceY}, ${c2x} ${targetY}, ${targetX} ${targetY}" fill="none" stroke="#87948f" stroke-width="1.6" marker-end="url(#arrow)" />
        <text x="${labelX}" y="${labelY}" text-anchor="middle" font-size="12" fill="#52615d" paint-order="stroke" stroke="#ffffff" stroke-width="4">${xmlEscape(edge.label ?? "")}</text>
      `;
    })
    .join("");

  const nodeMarkup = nodes
    .map((node) => {
      const palette = nodePalette(node.className);
      const x = node.position.x + offsetX;
      const y = node.position.y + offsetY;
      const lines = String(node.data.label ?? "").split("\n");
      const selected = node.className?.includes("selected-node");
      return `
        <g>
          <rect x="${x}" y="${y}" width="${nodeWidth}" height="${nodeHeight}" rx="7" fill="${palette.fill}" stroke="${palette.stroke}" stroke-width="${selected ? 2.5 : 1.4}" />
          ${lines
            .map(
              (line, lineIndex) =>
                `<text x="${x + nodeWidth / 2}" y="${y + 23 + lineIndex * 16}" text-anchor="middle" font-size="${lineIndex === 0 ? 14 : 12}" font-weight="${lineIndex === 0 ? 700 : 600}" fill="${palette.text}">${xmlEscape(line)}</text>`
            )
            .join("")}
        </g>
      `;
    })
    .join("");

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#87948f" />
    </marker>
  </defs>
  <rect width="100%" height="100%" fill="#ffffff" />
  <g opacity="0.55">
    <path d="M 24 24 H ${width - 24} M 24 ${height - 24} H ${width - 24}" stroke="#e4ebe7" />
  </g>
  ${edgeMarkup}
  ${nodeMarkup}
</svg>`;
}

function downloadPngFromSvg(svgText: string, filename: string) {
  const image = new Image();
  const svgUrl = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }));
  image.onload = () => {
    const width = Math.max(1, image.naturalWidth || image.width);
    const height = Math.max(1, image.naturalHeight || image.height);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) {
      URL.revokeObjectURL(svgUrl);
      return;
    }
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);
    canvas.toBlob((blob) => {
      URL.revokeObjectURL(svgUrl);
      if (blob) downloadBlob(blob, filename);
    }, "image/png");
  };
  image.onerror = () => URL.revokeObjectURL(svgUrl);
  image.src = svgUrl;
}

export function GraphCanvas({ caseData, selection, layoutPositions, onSelect, onLayoutChange }: GraphCanvasProps) {
  const [expanded, setExpanded] = useState(false);
  const [exportFormat, setExportFormat] = useState<GraphExportFormat>("svg");
  const { nodes, edges } = buildFlowElements(caseData, selection, layoutPositions);
  function handleNodeChanges(changes: NodeChange[]) {
    const nextPositions: LayoutPositions = {};
    for (const change of changes) {
      if (change.type === "position" && change.position) {
        nextPositions[change.id] = change.position;
      }
    }
    if (Object.keys(nextPositions).length === 0) return;
    onLayoutChange({ ...layoutPositions, ...nextPositions });
  }

  function downloadGraph() {
    const svgText = graphToSvg(caseData, selection, layoutPositions);
    const fileStem = `${safeFileStem(caseData.graph.name || caseData.name)}_graph_${timestamp()}`;
    if (exportFormat === "svg") {
      downloadBlob(new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }), `${fileStem}.svg`);
      return;
    }
    downloadPngFromSvg(svgText, `${fileStem}.png`);
  }

  function flowView(className = "graph-canvas") {
    return (
      <div className={className} data-testid="graph-canvas">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        fitView
        nodesDraggable
        minZoom={0.15}
        onNodesChange={handleNodeChanges}
        onNodeClick={(_, node) => {
          const kind = node.id.slice(0, node.id.indexOf(":"));
          const id = node.id.slice(node.id.indexOf(":") + 1);
          if (kind === "state") onSelect({ kind: "state", id });
          if (kind === "event") onSelect({ kind: "event", id });
        }}
      >
        <Background gap={18} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
    );
  }

  return (
    <section className="graph-workspace" aria-label="Reaction graph visualization">
      <div className="graph-toolbar">
        <div>
          <h2>{caseData.graph.name}</h2>
          <p>
            {caseData.graph.states.length} species, {caseData.graph.events.length} reaction steps
          </p>
        </div>
        <div className="graph-actions" aria-label="Graph view controls">
          <label className="export-format-field">
            Format
            <select value={exportFormat} onChange={(event) => setExportFormat(event.target.value as GraphExportFormat)} aria-label="Graph download format">
              <option value="svg">SVG</option>
              <option value="png">PNG</option>
            </select>
          </label>
          <button className="icon-command square" onClick={downloadGraph} title="Download graph visualization" aria-label="Download graph visualization">
            <Download size={16} />
          </button>
          <button className="icon-command square" onClick={() => setExpanded(true)} title="Expand graph editor" aria-label="Expand graph editor">
            <Maximize2 size={16} />
          </button>
        </div>
      </div>
      {flowView()}
      {expanded && (
        <div className="graph-modal" role="dialog" aria-modal="true" aria-label="Expanded graph editor">
          <div className="graph-modal-header">
            <div>
              <h2>{caseData.graph.name}</h2>
              <p>
                {caseData.graph.states.length} species, {caseData.graph.events.length} reaction steps
              </p>
            </div>
            <div className="graph-actions">
              <label className="export-format-field">
                Format
                <select value={exportFormat} onChange={(event) => setExportFormat(event.target.value as GraphExportFormat)} aria-label="Expanded graph download format">
                  <option value="svg">SVG</option>
                  <option value="png">PNG</option>
                </select>
              </label>
              <button className="icon-command square" onClick={downloadGraph} title="Download graph visualization" aria-label="Download expanded graph visualization">
                <Download size={16} />
              </button>
              <button className="icon-command square" onClick={() => setExpanded(false)} title="Close expanded graph editor" aria-label="Close expanded graph editor">
                <X size={16} />
              </button>
            </div>
          </div>
          {flowView("graph-canvas graph-canvas-expanded")}
        </div>
      )}
    </section>
  );
}
