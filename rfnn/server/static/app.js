// RF-NN Flow Editor (M8) - vanilla JS single-page client.
//
// Architecture:
//   * /api/node_types  -> palette (left)
//   * /api/presets/X   -> initial graph
//   * SVG renderer     -> nodes + edges, click selects
//   * Right sidebar    -> auto-form from NodeSpec.params
//   * /api/.../evaluate -> Plotly PN curve + metrics
//   * /api/.../bom     -> BOM table
//
// Kept dependency-free apart from Plotly (CDN). The entire editor lives
// in this single ESM module so the server only ships index.html/css/js.

const NODE_COLOURS = {
  source:        "#1f6feb",
  loop_filter:   "#6f42c1",
  vco:           "#db61a2",
  divider:       "#2da44e",
  modulator:     "#d29922",
  spurs:         "#bf3989",
  mixer:         "#6e7681",
  composer:      "#58a6ff",
  // M9.x additions
  amplifier:     "#f0883e",
  filter:        "#7ee787",
  multiplier:    "#a371f7",
  distribution:  "#79c0ff",
  phase_shifter: "#ff7b72",
  switch:        "#d2a8ff",
  // M14.7: configurable closed-loop PLL macro (LoopMotif).
  pll:           "#ffa657",
};

// M14.7: per-type fly-out blurbs that complement the schema description on
// the palette card.  Keyed by ``type_name``; only types listed here get the
// extra blurb (others fall through to the schema's own description).
const NODE_BLURBS = {
  LoopMotif:
    "Pick a feedback recipe (div:N, mix:lo|div:N, mult:M|div:N, " +
    "ddsdiv:R, ...). Up to 3 inputs: ref_in always; aux_in_1 only when " +
    "recipe contains 'mix:lo'; aux_in_2 only when recipe contains " +
    "'ddsdiv:R'. Double-click the node (or use Properties → Show " +
    "internals) to open a schematic of the closed-loop blocks.",
};

const NODE_W = 200;
const NODE_HEADER_H = 26;
const NODE_ROW_H = 16;
const PORT_PITCH = 16;
const PORT_TOP   = 12;          // first port y-offset under header
const GRID_X = 240;
const GRID_Y = 160;
const CANVAS_PAD_X = 60;
const CANVAS_PAD_Y = 40;

const state = {
  graph: null,             // FlowGraph dict
  selectedId: null,        // selected node id
  selectedEdgeIdx: null,   // selected edge index
  nodeTypes: {},           // type_name -> schema
  nextIdSeq: 1,
  drag: null,              // { id, dx, dy, moved } while dragging a node
  wire: null,              // { src_id, src_port, x, y } while drawing edge
  portPos: new Map(),      // "id|port" -> { x, y, direction } cache
  adCompare: {
    candidates: [],
    selected: new Set(),
    spec: null,
  },
  // Display-only LoopMotif schematic (draggable layout).
  motifSchematic: null,   // { nodes:[{id,x,y,h,...}], edges:[...] }
  motifDrag: null,        // { id, ox, oy } while dragging a schematic node
};

const PN_COMPARE_COLORS = [
  "#58a6ff", "#3fb950", "#d29922", "#bf3989", "#a371f7",
  "#f85149", "#79c0ff", "#56d364", "#ffa657", "#ff7b72",
];

// ---------------------------------------------------------- API helpers
async function api(method, path, body) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${method} ${path} -> ${r.status} ${await r.text()}`);
  return r.json();
}

function flash(msg, tone = "") {
  const el = document.getElementById("status");
  el.textContent = msg;
  el.className = "status show " + tone;
  clearTimeout(flash._t);
  flash._t = setTimeout(() => el.classList.remove("show"), 2200);
}

// --------------------------------------------------------- bootstrap
async function init() {
  // Load node-type palette + preset list in parallel.
  const [nodeTypes, presets] = await Promise.all([
    api("GET", "/api/node_types"),
    api("GET", "/api/presets"),
  ]);
  for (const t of nodeTypes) state.nodeTypes[t.type_name] = t;
  renderPalette(nodeTypes);

  const sel = document.getElementById("preset-select");
  for (const p of presets) {
    const opt = document.createElement("option");
    opt.value = p; opt.textContent = p;
    sel.appendChild(opt);
  }
  sel.addEventListener("change", async (e) => {
    if (!e.target.value) return;
    state.graph = await api("GET", `/api/presets/${e.target.value}`);
    afterGraphChanged(`Loaded preset: ${e.target.value}`);
  });

  document.getElementById("btn-new-graph").addEventListener("click", newEmptyGraph);
  document.getElementById("btn-load-json")
    .addEventListener("click", () => document.getElementById("file-load").click());
  document.getElementById("file-load").addEventListener("change", onFileLoad);
  document.getElementById("btn-save-json").addEventListener("click", saveJSON);
  document.getElementById("btn-delete").addEventListener("click", deleteSelected);
  document.getElementById("btn-evaluate").addEventListener("click", evaluate);
  document.getElementById("btn-bom").addEventListener("click", showBom);
  document.getElementById("btn-datasheet").addEventListener("click", showDatasheetCheck);

  // M11 Auto-Design panel
  document.getElementById("btn-auto-design")
    .addEventListener("click", () => openAutoDesign());
  document.getElementById("ad-close")
    .addEventListener("click", () => closeAutoDesign());
  // M14.13: Design-Intent fields are sticky -- their values are
  // mirrored to localStorage on every edit so they survive page
  // reloads, panel close/reopen, and accidental candidate-card
  // clicks (which used to overwrite the carrier with the candidate
  // graph's intermediate DDS frequency).  This replaces the previous
  // ``dataset.userTouched`` heuristic which only worked within one
  // page session.
  installStickyDesignIntent();
  document.getElementById("ad-run")
    .addEventListener("click", () => runAutoDesign());
  document.getElementById("ad-compare-all")
    ?.addEventListener("click", () => {
      state.adCompare.selected = new Set(
        state.adCompare.candidates.map((_, i) => i),
      );
      syncAdCompareCheckboxes();
      updateAdPnCompare();
    });
  document.getElementById("ad-compare-none")
    ?.addEventListener("click", () => {
      state.adCompare.selected.clear();
      syncAdCompareCheckboxes();
      updateAdPnCompare();
    });
  document.getElementById("auto-design-overlay")
    .addEventListener("click", (e) => {
      if (e.target.id === "auto-design-overlay") closeAutoDesign();
    });

  // LoopMotif internals schematic modal
  document.getElementById("motif-internals-close")
    ?.addEventListener("click", () => closeLoopMotifInternals());
  document.getElementById("motif-internals-overlay")
    ?.addEventListener("click", (e) => {
      if (e.target.id === "motif-internals-overlay") closeLoopMotifInternals();
    });
  document.getElementById("canvas")
    ?.addEventListener("dblclick", onCanvasDoubleClick);

  // Canvas accepts palette drops.
  const cw = document.getElementById("canvas-wrap");
  cw.addEventListener("dragover", onCanvasDragOver);
  cw.addEventListener("dragleave", onCanvasDragLeave);
  cw.addEventListener("drop", onCanvasDrop);

  // Global keyboard: Delete to remove node/edge, ESC to cancel wire,
  // Space to rotate selected node 90 deg clockwise (M14.13-redux5).
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "Delete" || e.key === "Backspace") deleteSelected();
    else if (e.key === "Escape") {
      if (!document.getElementById("motif-internals-overlay")?.hidden) {
        closeLoopMotifInternals();
      } else {
        cancelWire();
      }
    }
    else if (e.key === " " || e.code === "Space") {
      if (state.selectedId) {
        rotateSelected();
        e.preventDefault();  // stop page scroll
      }
    }
  });

  for (const t of document.querySelectorAll(".tab")) {
    t.addEventListener("click", () => switchTab(t.dataset.tab));
  }
  // Auto-load LMX2594 preset on first visit so the canvas isn't empty.
  if (presets.includes("lmx2594")) {
    sel.value = "lmx2594";
    sel.dispatchEvent(new Event("change"));
  }

  // M14: load the real-parts library so the Auto-Design panel can show
  // a meaningful hint and disable the toggle if the catalogue is empty.
  loadComponentLibrary().catch(() => {});
}

// =============================================================
// M14.3: real-component library hint + helpers
// =============================================================
async function loadComponentLibrary() {
  try {
    const lib = await api("GET", "/api/components");
    state.componentLib = lib;
    const hint = document.getElementById("ad-lib-hint");
    const cb   = document.getElementById("ad-real-parts");
    if (!hint || !cb) return;
    if (!lib || !lib.n_parts) {
      hint.className = "hint warn";
      hint.textContent = "Component library is empty (no datasheets in rfnn/components/library/).";
      cb.checked = false;
      cb.disabled = true;
    } else {
      hint.className = "hint";
      hint.textContent =
        `Library loaded: ${lib.n_parts} parts across ${lib.categories.length} ` +
        `categories (${lib.categories.join(", ")}).`;
      cb.disabled = false;
    }
  } catch (err) {
    const hint = document.getElementById("ad-lib-hint");
    if (hint) {
      hint.className = "hint warn";
      hint.textContent = `Failed to load /api/components: ${err}`;
    }
  }
}

// Real-component metadata is baked into the node's params with leading
// underscores by rfnn.search.real_cell_ops._real_params. We hide those
// keys from the parameter form but surface them in a dedicated info block.
const REAL_META_KEYS = [
  "_part_number", "_manufacturer", "_package",
  "_price_usd",   "_power_mw",    "_fit_quality",
];

function isRealPartNode(node) {
  return !!(node && node.params && node.params._part_number);
}

function realMetaOf(node) {
  if (!isRealPartNode(node)) return null;
  const p = node.params;
  return {
    part_number:  String(p._part_number),
    manufacturer: p._manufacturer ? String(p._manufacturer) : "",
    package:      p._package      ? String(p._package)      : "",
    price_usd:    typeof p._price_usd === "number" ? p._price_usd : null,
    power_mw:     typeof p._power_mw  === "number" ? p._power_mw  : null,
    fit_quality:  p._fit_quality  ? String(p._fit_quality)  : "",
  };
}

// -------------------------------------------------------------- palette
function renderPalette(types) {
  const root = document.getElementById("palette");
  const byCat = {};
  for (const t of types) {
    if (!byCat[t.category]) byCat[t.category] = [];
    byCat[t.category].push(t);
  }
  root.innerHTML = "";
  for (const cat of Object.keys(byCat).sort()) {
    const h = document.createElement("div"); h.className = "cat"; h.textContent = cat;
    root.appendChild(h);
    for (const t of byCat[cat]) {
      const card = document.createElement("div");
      card.className = "palette-item";
      card.draggable = true;
      card.dataset.typeName = t.type_name;
      card.style.borderLeftColor = NODE_COLOURS[cat] || "#888";
      card.title = "Drag to canvas to add; double-click to inspect schema.";
      const blurb = NODE_BLURBS[t.type_name];
      card.innerHTML = `
        <div class="pname">${t.type_name}</div>
        <div class="pdesc">${t.description}</div>` +
        (blurb ? `<div class="pdesc" style="opacity:.7;font-style:italic;margin-top:4px">${blurb}</div>` : "");
      card.addEventListener("dblclick", () => {
        document.getElementById("json-view").textContent =
          JSON.stringify(t, null, 2);
        switchTab("json");
        flash("Schema printed to JSON tab");
      });
      card.addEventListener("dragstart", (e) => {
        e.dataTransfer.effectAllowed = "copy";
        e.dataTransfer.setData("application/x-rfnn-type", t.type_name);
        // Some browsers need text/plain too as a fallback.
        e.dataTransfer.setData("text/plain", t.type_name);
        card.classList.add("dragging");
      });
      card.addEventListener("dragend", () => card.classList.remove("dragging"));
      root.appendChild(card);
    }
  }
}

// ----------------------------------------------------- canvas <-- palette drop
function onCanvasDragOver(e) {
  // Only accept if the drag carries our custom mime (or text fallback).
  if (e.dataTransfer.types.includes("application/x-rfnn-type") ||
      e.dataTransfer.types.includes("text/plain")) {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    document.getElementById("canvas-wrap").classList.add("drop-target");
  }
}
function onCanvasDragLeave(e) {
  // Only clear when leaving the wrap entirely (not a child).
  const wrap = document.getElementById("canvas-wrap");
  if (e.target === wrap) wrap.classList.remove("drop-target");
}
function onCanvasDrop(e) {
  e.preventDefault();
  const wrap = document.getElementById("canvas-wrap");
  wrap.classList.remove("drop-target");
  const typeName = e.dataTransfer.getData("application/x-rfnn-type") ||
                   e.dataTransfer.getData("text/plain");
  if (!typeName || !state.nodeTypes[typeName]) {
    flash("Unknown node type dropped", "bad");
    return;
  }
  const [gx, gy] = clientToGrid(e.clientX, e.clientY);
  addNodeOfType(typeName, gx, gy);
}

function clientToGrid(clientX, clientY) {
  // Convert page coords -> SVG viewBox coords -> grid units.
  // Since renderCanvas() now sets width/height to match viewBox 1:1
  // (so the user can scroll inside .canvas-wrap), the conversion is a
  // simple translate by the viewBox origin.  The fallback divisor
  // shape preserves correctness even if the SVG is briefly empty.
  const svg = document.getElementById("canvas");
  const rect = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  const scaleX = (vb.width  || rect.width)  / Math.max(rect.width,  1);
  const scaleY = (vb.height || rect.height) / Math.max(rect.height, 1);
  const sx = (clientX - rect.left) * scaleX + (vb.x || 0);
  const sy = (clientY - rect.top)  * scaleY + (vb.y || 0);
  // Reverse the renderCanvas() mapping: x = pad + grid * GRID_X.
  let gx = (sx - CANVAS_PAD_X) / GRID_X;
  let gy = (sy - CANVAS_PAD_Y) / GRID_Y - 1;       // -1 because of (pos[1]+1)
  // Snap to half-grid for tidy placement.
  gx = Math.max(0, Math.round(gx * 2) / 2);
  gy = Math.round(gy * 2) / 2;
  return [gx, gy];
}

function genNodeId(typeName) {
  const base = typeName.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  const used = new Set((state.graph?.nodes || []).map((n) => n.id));
  let i = 1;
  while (used.has(`${base}_${i}`)) i += 1;
  return `${base}_${i}`;
}

function defaultParamsFor(typeName) {
  const sch = state.nodeTypes[typeName];
  if (!sch) return {};
  const params = {};
  for (const p of sch.params) params[p.name] = p.default;
  return params;
}

function addNodeOfType(typeName, gx, gy) {
  if (!state.graph) {
    state.graph = { version: "0.1", meta: {}, nodes: [], edges: [] };
  }
  const node = {
    id: genNodeId(typeName),
    type: typeName,
    params: defaultParamsFor(typeName),
    position: [gx, gy],
  };
  state.graph.nodes.push(node);
  state.selectedId = node.id;
  renderCanvas();
  renderProps();
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
  flash(`Added ${typeName} as #${node.id}`, "good");
}

function newEmptyGraph() {
  state.graph = { version: "0.1", meta: {}, nodes: [], edges: [] };
  state.selectedId = null;
  renderCanvas();
  renderProps();
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
  flash("New empty graph", "good");
}

function deleteSelected() {
  if (!state.graph) return;
  // Prefer edge deletion when an edge is highlighted.
  if (state.selectedEdgeIdx !== null && state.graph.edges &&
      state.selectedEdgeIdx < state.graph.edges.length) {
    const e = state.graph.edges[state.selectedEdgeIdx];
    state.graph.edges.splice(state.selectedEdgeIdx, 1);
    state.selectedEdgeIdx = null;
    renderCanvas();
    document.getElementById("json-view").textContent =
      JSON.stringify(state.graph, null, 2);
    flash(`Deleted edge ${e.src_id}.${e.src_port} -> ${e.dst_id}.${e.dst_port}`, "good");
    return;
  }
  if (!state.selectedId) {
    flash("Nothing selected", "bad");
    return;
  }
  const id = state.selectedId;
  state.graph.nodes = state.graph.nodes.filter((n) => n.id !== id);
  state.graph.edges = (state.graph.edges || []).filter(
    (e) => e.src_id !== id && e.dst_id !== id,
  );
  // M14.13-redux5: drop the orientation entry too so meta.orientations
  // doesn't accumulate stale node ids across delete + re-create cycles.
  if (state.graph.meta && state.graph.meta.orientations) {
    delete state.graph.meta.orientations[id];
  }
  state.selectedId = null;
  renderCanvas();
  renderProps();
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
  flash(`Deleted #${id}`, "good");
}

// M14.13-redux5: advance the selected node's orientation by +90 deg
// (clockwise).  Wraps around 0 -> 90 -> 180 -> 270 -> 0.  Triggered
// by the Space-key shortcut.
function rotateSelected() {
  if (!state.selectedId || !state.graph) return;
  const id = state.selectedId;
  const cur = _orientationOf(id);
  const next = (cur + 90) % 360;
  _setOrientation(id, next);
  renderCanvas();
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
  flash(`Rotated #${id} -> ${next}\u00B0`, "good");
}

// -------------------------------------------------------------- canvas
function _portsFor(node) {
  // Return {ins:[PortSpec], outs:[PortSpec]}; falls back to a single
  // anonymous in/out pair for unknown types so legacy graphs render.
  // For LoopMotif we hide auxiliary input ports the recipe does NOT
  // consume so the canvas only shows the inputs the user actually
  // wires (e.g. ``div:N`` only shows ``ref_in``; ``mix:lo|div:N``
  // shows ``ref_in`` + ``aux_in_1`` etc.).
  const sch = state.nodeTypes[node.type];
  if (!sch || !sch.ports || sch.ports.length === 0) {
    return {
      ins:  [{ name: "in",  kind: "spectrum", direction: "in"  }],
      outs: [{ name: "out", kind: "spectrum", direction: "out" }],
    };
  }
  let ins = sch.ports.filter((p) => p.direction === "in");
  const outs = sch.ports.filter((p) => p.direction === "out");
  if (node.type === "LoopMotif") {
    const recipe = String(node.params?.recipe || "");
    const needsLo  = /\bmix:/.test(recipe);
    const needsDds = /\bddsdiv:/.test(recipe);
    ins = ins.filter((p) => {
      if (p.name === "aux_in_1") return needsLo;
      if (p.name === "aux_in_2") return needsDds;
      return true;
    });
  }
  return { ins, outs };
}

// Human-friendly label for a port: combines the technical port name with
// the role it plays for nodes that have multi-purpose inputs (e.g.
// LoopMotif's aux_in_1 = LO when the recipe contains mix:lo).
function _portRoleLabel(node, portName) {
  if (node.type === "LoopMotif") {
    if (portName === "aux_in_1") return "aux_in_1 (LO)";
    if (portName === "aux_in_2") return "aux_in_2 (CLK)";
    if (portName === "ref_in")   return "ref_in (REF)";
  }
  if (node.type === "Mixer") {
    if (portName === "lo_in") return "lo_in (LO)";
    if (portName === "rf_in") return "rf_in (RF)";
  }
  return portName;
}

// LoopMotif gets an extra 18 px below the header for the recipe chip
// so port circles + recipe don't overlap (M14.7-display fix).
function _extraHeaderH(node) {
  if (node.type === "LoopMotif" && String(node.params?.recipe || "")) {
    return 18;
  }
  return 0;
}

function _nodeHeight(node) {
  const { ins, outs } = _portsFor(node);
  const portsH = Math.max(ins.length, outs.length, 1) * PORT_PITCH;
  const paramKeys = Object.keys(node.params)
    .filter((k) => !k.startsWith("_") && k !== "recipe")
    .slice(0, 3);
  const paramsH  = paramKeys.length * NODE_ROW_H;
  return NODE_HEADER_H + _extraHeaderH(node) + portsH + paramsH + 12;
}

function renderCanvas() {
  const svg = document.getElementById("canvas");
  const empty = document.getElementById("canvas-empty");
  svg.innerHTML = "";
  state.portPos.clear();
  if (!state.graph) { empty.style.display = ""; return; }
  empty.style.display = "none";

  // Compute pixel-space layout from grid-space node.position.
  const nodes = state.graph.nodes.map((n, i) => {
    const pos = n.position || [i % 4, Math.floor(i / 4)];
    return {
      ...n,
      x: CANVAS_PAD_X + pos[0] * GRID_X,
      y: CANVAS_PAD_Y + (pos[1] + 1) * GRID_Y,
    };
  });
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));

  // Pre-compute and cache port pixel positions (for edge routing).
  // M14.13-redux5: when the node is rotated (via the Space-key shortcut)
  // the SVG ``<g transform="rotate(...)">`` wrapper visually rotates the
  // node and its child elements (rect, ports, text) -- but edges are
  // drawn OUTSIDE that group, so they need the rotated screen-space
  // coordinates of each port.  We bake the rotation into the cached
  // ``portPos`` so all downstream consumers (edge router, edge labels,
  // wire-temp drag) see the geometrically-correct endpoints.
  for (const n of nodes) {
    const { ins, outs } = _portsFor(n);
    const headerExtra = _extraHeaderH(n);
    const h = _nodeHeight(n);
    const cx = n.x + NODE_W / 2;
    const cy = n.y + h / 2;
    const rot = _orientationOf(n.id);
    ins.forEach((p, i) => {
      const baseX = n.x;
      const baseY = n.y + NODE_HEADER_H + headerExtra + PORT_TOP + i * PORT_PITCH;
      const r = rotatePoint(baseX, baseY, cx, cy, rot);
      state.portPos.set(`${n.id}|${p.name}`, {
        x: r.x, y: r.y, direction: "in",
      });
    });
    outs.forEach((p, i) => {
      const baseX = n.x + NODE_W;
      const baseY = n.y + NODE_HEADER_H + headerExtra + PORT_TOP + i * PORT_PITCH;
      const r = rotatePoint(baseX, baseY, cx, cy, rot);
      state.portPos.set(`${n.id}|${p.name}`, {
        x: r.x, y: r.y, direction: "out",
      });
    });
  }

  // Resize SVG to fit content.  We render at natural pixel size and
  // let the wrapping ``.canvas-wrap`` scroll instead of using
  // ``preserveAspectRatio="xMidYMid meet"``, which previously squashed
  // wide stage_hybrid / open_dag graphs (8+ nodes in a row) until each
  // node looked like a tiny dot.
  // M14.13-redux5: when nodes are rotated 90/270 deg the visual bounding
  // box swaps width and height -- compute the union of un-rotated and
  // rotated extents so the SVG viewBox always contains every node.
  const _bounds = nodes.map((n) => {
    const h = _nodeHeight(n);
    const cx = n.x + NODE_W / 2;
    const cy = n.y + h / 2;
    const rot = _orientationOf(n.id);
    const corners = [
      [n.x, n.y], [n.x + NODE_W, n.y],
      [n.x, n.y + h], [n.x + NODE_W, n.y + h],
    ].map(([x, y]) => rotatePoint(x, y, cx, cy, rot));
    return {
      minX: Math.min(...corners.map((c) => c.x)),
      maxX: Math.max(...corners.map((c) => c.x)),
      minY: Math.min(...corners.map((c) => c.y)),
      maxY: Math.max(...corners.map((c) => c.y)),
    };
  });
  const minY = Math.min(...(_bounds.map((b) => b.minY)), 0);
  const maxX = Math.max(...(_bounds.map((b) => b.maxX)), 600);
  const maxY = Math.max(...(_bounds.map((b) => b.maxY)), 400);
  const vbW = maxX + CANVAS_PAD_X;
  const vbH = (maxY - minY) + CANVAS_PAD_Y * 2;
  // Anchor at top-left so nodes don't drift when the graph grows; allow
  // negative-y rows (multi-row layouts for LoopMotif).
  svg.setAttribute("viewBox",
    `0 ${minY - CANVAS_PAD_Y} ${vbW} ${vbH}`);
  svg.setAttribute("preserveAspectRatio", "xMinYMin meet");
  svg.setAttribute("width", String(Math.round(vbW)));
  svg.setAttribute("height", String(Math.round(vbH)));

  // Arrowhead defs.
  svg.innerHTML += `
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0,0 L10,5 L0,10 z" fill="#5b6470"/>
      </marker>
    </defs>`;

  // Render edges first (under nodes) using cached named-port positions.
  // Skip edges where ports are missing or directions are invalid - keeps
  // the canvas honest in the face of legacy / hand-edited graphs.
  // M14.7-display: when several edges share the same (src.port, dst)
  // bucket (e.g. mix:lo LoopMotif with both LO and REF wired to the
  // same upstream xo), nudge later occurrences vertically so the user
  // can visually tell them apart instead of seeing a single fat line.
  // M14.13-redux4: also compute per-node output carriers so each edge
  // can be labelled with the signal frequency it carries.
  const nodeCarriers = computeNodeCarriers(state.graph);
  const _edgeBucketCount = {};
  const _edgeLabels = [];  // emit AFTER paths so labels float on top
  (state.graph.edges || []).forEach((e, idx) => {
    const s = state.portPos.get(`${e.src_id}|${e.src_port}`);
    const d = state.portPos.get(`${e.dst_id}|${e.dst_port}`);
    if (!s || !d) return;
    if (s.direction !== "out" || d.direction !== "in") return;
    const bucket = `${e.src_id}|${e.src_port}->${e.dst_id}`;
    const occ = _edgeBucketCount[bucket] || 0;
    _edgeBucketCount[bucket] = occ + 1;
    const cls = state.selectedEdgeIdx === idx ? "edge selected" : "edge";
    const dy = occ === 0 ? 0
             : (occ % 2 === 1 ? 12 : -12) * Math.ceil(occ / 2);
    const dyTarget = d.y + dy;
    const carrierHz = nodeCarriers[e.src_id] || 0;
    const carrierLabel = formatCarrierHz(carrierHz);
    const tooltip = carrierLabel
      ? `${e.src_id}.${e.src_port}  ⇒  ${carrierLabel}  ⇒  ${e.dst_id}.${e.dst_port}`
      : `${e.src_id}.${e.src_port}  ⇒  ${e.dst_id}.${e.dst_port}`;
    svg.innerHTML += `
      <path class="${cls}" d="${cubicPath(s.x, s.y, d.x, dyTarget)}"
            data-idx="${idx}"
            data-from="${e.src_id}|${e.src_port}"
            data-to="${e.dst_id}|${e.dst_port}"
            ><title>${escapeXml(tooltip)}</title></path>`;
    if (carrierLabel) {
      // Cubic Bezier midpoint at t=0.5 is (sx+3cx+3cx+dx)/8 simplified
      // for our cx = (sx+dx)/2 control points -> just the geometric
      // midpoint of the endpoints, which is visually accurate enough
      // for a frequency tag.  Background pill is sized to the text.
      const mx = (s.x + d.x) / 2;
      const my = (s.y + dyTarget) / 2;
      const w = Math.max(22, carrierLabel.length * 6.0 + 8);
      const h = 13;
      _edgeLabels.push(`
        <rect class="edge-freq-bg" x="${(mx - w / 2).toFixed(1)}"
              y="${(my - h / 2).toFixed(1)}" width="${w}" height="${h}"
              ><title>${escapeXml(tooltip)}</title></rect>
        <text class="edge-freq-text" x="${mx.toFixed(1)}"
              y="${(my + 0.5).toFixed(1)}"
              ><title>${escapeXml(tooltip)}</title>${escapeXml(carrierLabel)}</text>`);
    }
  });

  // Render nodes.
  for (const n of nodes) {
    const sch = state.nodeTypes[n.type] || { category: "composer", params: [] };
    const colour = NODE_COLOURS[sch.category] || "#888";
    const { ins, outs } = _portsFor(n);
    const h = _nodeHeight(n);

    // Port circles + labels.
    const headerExtra = _extraHeaderH(n);
    const portRowsH = Math.max(ins.length, outs.length, 1) * PORT_PITCH;
    const inPortsHTML = ins.map((p, i) => {
      const cy = n.y + NODE_HEADER_H + headerExtra + PORT_TOP + i * PORT_PITCH;
      const isSrc = state.wire &&
                    state.wire.src_id === n.id && state.wire.src_port === p.name;
      const label = _portRoleLabel(n, p.name);
      return `
        <circle class="port port-in ${isSrc ? "wire-src" : ""}"
                cx="${n.x}" cy="${cy}" r="4.5"
                data-node-id="${n.id}" data-port-name="${p.name}"
                data-direction="in"><title>${label} (${p.kind})</title></circle>
        <text class="port-label" x="${n.x + 8}" y="${cy + 3}">${label}</text>`;
    }).join("");
    const outPortsHTML = outs.map((p, i) => {
      const cy = n.y + NODE_HEADER_H + headerExtra + PORT_TOP + i * PORT_PITCH;
      const isSrc = state.wire &&
                    state.wire.src_id === n.id && state.wire.src_port === p.name;
      const label = _portRoleLabel(n, p.name);
      return `
        <circle class="port port-out ${isSrc ? "wire-src" : ""}"
                cx="${n.x + NODE_W}" cy="${cy}" r="4.5"
                data-node-id="${n.id}" data-port-name="${p.name}"
                data-direction="out"><title>${label} (${p.kind})</title></circle>
        <text class="port-label" x="${n.x + NODE_W - 8}" y="${cy + 3}"
              text-anchor="end">${label}</text>`;
    }).join("");

    // Param summary (first 3 *visible* params -- hide M14 metadata
    // (leading underscore) and the recipe string (already shown in the
    // dedicated chip for LoopMotif).
    const paramKeys = Object.keys(n.params)
      .filter((k) => !k.startsWith("_") && !(n.type === "LoopMotif" && k === "recipe"))
      .slice(0, 3);
    const paramsBaseY = n.y + NODE_HEADER_H + headerExtra + portRowsH + 14;
    const rowsHTML = paramKeys.map((k, i) => `
      <text class="kv" x="${n.x + 10}" y="${paramsBaseY + i * NODE_ROW_H}">
        ${k} = <tspan class="v">${formatValue(n.params[k])}</tspan>
      </text>`).join("");

    // M14.3: real-component badge in the header (right side, before #id).
    const meta = realMetaOf(n);
    let chipHTML = "";
    let loopBadgeHTML = "";
    let titleHTML = `<title>${escapeXml(n.type)} #${escapeXml(n.id)}</title>`;
    let idHTML = `
        <text class="id" x="${n.x + NODE_W - 10}" y="${n.y + 17}"
              text-anchor="end">#${n.id}</text>`;

    // M14.7: prominently surface the LoopMotif feedback recipe on the
    // canvas itself so the user can read the topology without opening
    // the properties panel.  The recipe sits on a small chip BELOW the
    // header; a unicode "loop-back arrow" decorates the title to make
    // it visually obvious this is a closed loop.
    if (n.type === "LoopMotif") {
      const recipe = String(n.params?.recipe || "");
      if (recipe) {
        const chipW = Math.max(48, recipe.length * 6.0 + 14);
        const chipX = n.x + 8;
        const chipY = n.y + NODE_HEADER_H + 2;
        loopBadgeHTML = `
          <rect class="loop-recipe-chip" x="${chipX}" y="${chipY}"
                width="${chipW}" height="14" rx="3"></rect>
          <text class="loop-recipe-text"  x="${chipX + chipW / 2}"
                y="${chipY + 10.5}" text-anchor="middle"
                >${escapeXml(recipe)}</text>`;
      }
    }
    // Header title footprint (computed early so the part chip can avoid
    // overlapping it; the same string is rendered below).
    const titleStr0 = n.type === "LoopMotif" ? `${n.type}  \u21BB` : n.type;
    if (meta) {
      // Composite macro part strings ("HMC512+HMC1113+offset_loop") list
      // the real constituent devices plus the abstract macro name; drop
      // the macro suffix for the on-canvas chip (the hover tooltip keeps
      // the full string) and truncate whatever still doesn't fit next to
      // the node title instead of painting over it.
      let chipText = String(meta.part_number).replace(/\+offset_loop\w*$/, "");
      const titleW = 10 + titleStr0.length * 7.2 + 6;
      const maxChipW = Math.max(40, NODE_W - titleW - 10);
      let chipW = Math.max(34, chipText.length * 6.0 + 10);
      if (chipW > maxChipW) {
        const maxChars = Math.max(4, Math.floor((maxChipW - 10) / 6.0) - 1);
        chipText = chipText.slice(0, maxChars) + "\u2026";
        chipW = Math.max(34, chipText.length * 6.0 + 10);
      }
      const chipX = n.x + NODE_W - chipW - 6;
      const chipY = n.y + 6;
      chipHTML = `
        <rect class="part-chip" x="${chipX}" y="${chipY}"
              width="${chipW}" height="14"></rect>
        <text class="part-chip-text" x="${chipX + chipW / 2}"
              y="${chipY + 10.5}" text-anchor="middle">${escapeXml(chipText)}</text>`;
      // Suppress the in-header #id so the part chip dominates; the
      // node id stays available via the hover tooltip and the right-
      // hand properties panel header.
      idHTML = "";
      const lines = [
        `${meta.part_number}` + (meta.manufacturer ? ` (${meta.manufacturer})` : ""),
        meta.package ? `Package: ${meta.package}` : "",
        meta.price_usd != null ? `Price:   $${meta.price_usd.toFixed(2)}` : "",
        meta.power_mw  != null ? `Power:   ${meta.power_mw.toFixed(1)} mW` : "",
        meta.fit_quality ? `Fit:     ${meta.fit_quality}` : "",
        `Type:    ${n.type}`,
        `Node id: ${n.id}`,
      ].filter(Boolean);
      titleHTML = `<title>${escapeXml(lines.join("\n"))}</title>`;
    }

    // Decorate the LoopMotif title with a feedback-loop arrow so it
    // visually pops out as a closed loop topology rather than a regular
    // chain element.
    const titleStr = titleStr0;

    // M14.13-redux5: rotate the entire node group around its centre.
    // ``transform="rotate(deg, cx, cy)"`` keeps all child coordinates
    // un-rotated (so port hit-testing via ``getBoundingClientRect`` still
    // works for free) while the visual orientation matches the user's
    // Space-key rotations.  The cached ``portPos`` already stores the
    // rotated screen-space coordinates so external edges line up.
    const rot = _orientationOf(n.id);
    const cx = n.x + NODE_W / 2;
    const cy = n.y + h / 2;
    const xform = rot ? ` transform="rotate(${rot} ${cx} ${cy})"` : "";
    svg.innerHTML += `
      <g class="gnode ${state.selectedId === n.id ? "selected" : ""}"
         data-id="${n.id}"${xform}>
        ${titleHTML}
        <rect class="body" x="${n.x}" y="${n.y}" width="${NODE_W}" height="${h}"></rect>
        <rect class="header" x="${n.x}" y="${n.y}"
              width="${NODE_W}" height="${NODE_HEADER_H}" fill="${colour}"></rect>
        <text class="title" x="${n.x + 10}" y="${n.y + 17}">${titleStr}</text>
        ${chipHTML}
        ${loopBadgeHTML}
        ${idHTML}
        ${inPortsHTML}
        ${outPortsHTML}
        ${rowsHTML}
      </g>`;
  }

  // M14.13-redux4: emit edge frequency labels AFTER the nodes so the
  // pill backgrounds float above any visual overlap (node headers are
  // typically clear of edge midpoints, but tall multi-port nodes can
  // graze the label pill area).
  if (_edgeLabels.length) {
    svg.innerHTML += _edgeLabels.join("");
  }

  // Re-emit a temporary wire if user is mid-drag.
  if (state.wire) {
    const a = state.portPos.get(`${state.wire.src_id}|${state.wire.src_port}`);
    if (a) {
      const tx = state.wire.x ?? a.x + 30;
      const ty = state.wire.y ?? a.y;
      svg.innerHTML += `
        <path id="wire-temp" class="edge wire-temp"
              d="${cubicPath(a.x, a.y, tx, ty)}"></path>`;
    }
  }

  // Event delegation (addEventListener dedups by function ref, so safe).
  svg.addEventListener("mousedown", onCanvasMouseDown);
  svg.addEventListener("mousemove", onCanvasMouseMove);
  window.addEventListener("mouseup", onCanvasMouseUp);
}

function cubicPath(sx, sy, dx, dy) {
  const cx = (sx + dx) / 2;
  return `M${sx},${sy} C${cx},${sy} ${cx},${dy} ${dx},${dy}`;
}

// M14.13-redux5: per-node orientation (0/90/180/270 degrees, clockwise).
// Stored under ``graph.meta.orientations[nodeId]`` so it round-trips
// through Save/Load JSON without touching the backend FlowGraph schema
// (``meta`` is already a free-form dict).  ``Space`` key on a selected
// node advances the orientation by +90 degrees clockwise.
function _orientationOf(nodeId) {
  if (!state.graph || !state.graph.meta) return 0;
  const map = state.graph.meta.orientations;
  if (!map) return 0;
  const v = Number(map[nodeId]);
  return ((v % 360) + 360) % 360 || 0;
}

function _setOrientation(nodeId, deg) {
  if (!state.graph) return;
  if (!state.graph.meta) state.graph.meta = {};
  if (!state.graph.meta.orientations) state.graph.meta.orientations = {};
  const norm = ((Number(deg) % 360) + 360) % 360;
  if (norm === 0) {
    delete state.graph.meta.orientations[nodeId];
  } else {
    state.graph.meta.orientations[nodeId] = norm;
  }
}

// Rotate (x, y) clockwise by ``deg`` around (cx, cy).  SVG y-axis grows
// DOWN, which already matches the "clockwise" intuition when the
// rotation matrix is applied in standard form.
function rotatePoint(x, y, cx, cy, deg) {
  if (!deg) return { x, y };
  const rad = (deg * Math.PI) / 180;
  const cos = Math.cos(rad), sin = Math.sin(rad);
  const dx = x - cx, dy = y - cy;
  return { x: cx + dx * cos - dy * sin, y: cy + dx * sin + dy * cos };
}

// M14.13-redux4/5: client-side carrier propagation, mirroring the
// backend ``rfnn.search.scoring._topo_carriers`` walk so the canvas
// can label every edge with the signal frequency the runtime executor
// will actually carry through that wire.  Purely cosmetic (no graph
// state mutation); tolerates malformed / cyclic graphs by skipping.
//
// Two-pass design (M14.13-redux6) so PLL feedback loops resolve
// correctly:
//
// 1. **Self-carrier nodes** -- VCO / PFD / DDS / SDM / Spurs / RefOsc
//    know their own carrier from their ``params`` directly (e.g.
//    LeesonVCO.f_carrier_hz, PfdChargePump.f_pfd_hz).  We seed
//    ``out[id]`` from those params in pass 1 *without* requiring any
//    upstream input -- breaking the chicken-and-egg of pure-Kahn
//    topology in a closed loop.
//
// 2. **Derived nodes** -- IntegerDivider / FrequencyMultiplier / Mixer
//    / RFFilter / RFAmplifier / LoopMotif / etc. derive their carrier
//    from upstream.  We iterate up to ``MAX_PASSES`` passes; each pass
//    fills in any node whose inputs have all been resolved.  This
//    naturally rides through PLL feedback (VCO is self-carrier in
//    pass 1, divider can resolve in pass 2 once VCO is known).
//
// Pre-fix the lmx2594 preset displayed VCO->divider as 100 MHz (the
// reference frequency) because Kahn topology stalled on the feedback
// edge and fell back to declaration order, propagating the reference
// carrier all the way around the loop.  Post-fix VCO->div correctly
// reads the VCO's stored f_carrier_hz (e.g. 15.04 GHz) and div->PFD
// reads f_carrier_hz / n_div = f_pfd (e.g. 200 MHz).
const SELF_CARRIER_PARAM = {
  "ReferenceOscillator": "f_carrier_hz",
  "DDS":                 "f_out_hz",
  "LeesonVCO":           "f_carrier_hz",
  "PfdChargePump":       "f_pfd_hz",
  "SigmaDeltaModulator": "f_pfd_hz",
  "ReferenceSpurs":      "f_pfd_hz",
};
const DEFAULT_SELF_CARRIER_HZ = {
  "ReferenceOscillator": 100e6,
  "DDS":                 100e6,
};

function computeNodeCarriers(graph) {
  const out = {};
  if (!graph || !Array.isArray(graph.nodes)) return out;
  const nodes = {};
  for (const n of graph.nodes) nodes[n.id] = n;
  const inEdges = {}; const outEdges = {};
  for (const id of Object.keys(nodes)) { inEdges[id] = []; outEdges[id] = []; }
  for (const e of (graph.edges || [])) {
    if (inEdges[e.dst_id])  inEdges[e.dst_id].push(e);
    if (outEdges[e.src_id]) outEdges[e.src_id].push(e);
  }

  // ----- pass 1: self-carrier nodes -----
  // ReferenceOscillator now declares an explicit ``f_carrier_hz`` param
  // (default 100 MHz).  We still keep a backward-compat fallback to
  // ``_carrier_hz`` for older saved graphs, and if BOTH are missing we
  // defer to pass 3 (reverse-infer from downstream PFD/SDM/Spurs).
  for (const n of graph.nodes) {
    const t = n.type;
    const paramName = SELF_CARRIER_PARAM[t];
    if (!paramName) continue;
    const params = n.params || {};
    let v = Number(params[paramName]);
    if (!isFinite(v) || v <= 0) {
      // Backward-compat: legacy graphs used "_carrier_hz" for both DDS
      // and ReferenceOscillator before f_carrier_hz was a real param.
      if (t === "DDS" || t === "ReferenceOscillator") {
        v = Number(params._carrier_hz);
      }
      if (t === "ReferenceOscillator") {
        // Still unresolved -> let pass 3 reverse-infer from downstream.
        if (!isFinite(v) || v <= 0) continue;
      } else if (!isFinite(v) || v <= 0) {
        v = DEFAULT_SELF_CARRIER_HZ[t] || 0;
      }
    }
    if (v > 0) out[n.id] = v;
  }

  // ----- pass 2: iterative derived-node propagation -----
  const computeDerived = (n) => {
    const params = n.params || {};
    const portCarriers = {};
    let primary = null;
    for (const e of inEdges[n.id]) {
      const src = out[e.src_id];
      if (!src || src <= 0) continue;
      const port = e.dst_port || "";
      if (port && !(port in portCarriers)) portCarriers[port] = src;
      if (!(n.type === "DDS" && port === "clock") && primary === null) {
        primary = src;
      }
    }
    const t = n.type;
    if (t === "FrequencyMultiplier") {
      const m = Number(params.multiplication_factor) || 1;
      return (primary || 0) * m;
    }
    if (t === "IntegerDivider") {
      const nd = Math.max(Number(params.n_div) || 1, 1);
      return (primary || 0) / nd;
    }
    if (t === "LoopMotif") {
      const recipe = String(params.recipe || "div:1");
      let f = portCarriers["ref_in"] || primary || 0;
      const fLo = portCarriers["aux_in_1"] || 0;
      const stages = recipe.split("|").map((s) => {
        const [k, v] = s.split(":");
        return { kind: (k || "").trim(), arg: (v || "").trim() };
      });
      // M14.20-fix: a mix:lo loop's output is ref+LO -- if the LO wire
      // exists but its (often deep) multiplier chain hasn't resolved in
      // this pass yet, we must WAIT rather than lock in ref-only (the
      // pre-fix behaviour labelled a 14.9 GHz offset-loop output as
      // "500M" because the reference branch resolved first and the
      // node was then skipped by every later pass).
      const hasMix = stages.some((s) => s.kind === "mix");
      const auxWired = inEdges[n.id].some(
        (e) => (e.dst_port || "") === "aux_in_1");
      if (hasMix && auxWired && !(fLo > 0)) return 0;
      for (let i = stages.length - 1; i >= 0; i--) {
        const s = stages[i];
        const a = parseFloat(s.arg);
        if (s.kind === "div" || s.kind === "ddsdiv") f = f * (isFinite(a) ? a : 1);
        else if (s.kind === "mult") f = f / Math.max(isFinite(a) ? a : 1, 1e-12);
        else if (s.kind === "mix")  f = f + fLo;
      }
      return f;
    }
    if (t === "ClosedLoopPLL" || t === "OffsetLoopPLL") {
      const nd = Number(params.n_div) || 1;
      return (primary || 0) * nd;
    }
    // Mixer / RFFilter / RFAmplifier / PhaseShifter / RFSwitch /
    // ReferenceDistribution / LoopFilter2/3/4 / unknown:
    // carrier-preserving -- pass primary input through.
    return primary || 0;
  };

  // Deep composed LO cascades (xo -> dist -> drv -> comb -> bpf -> drv
  // -> mult -> bpf -> ... -> LoopMotif) resolve one level per pass, so
  // the budget must exceed the longest real chain (M14.20: was 8, which
  // starved 10+-node multiplier chains).
  const MAX_PASSES = 40;
  for (let pass = 0; pass < MAX_PASSES; pass++) {
    let changed = false;
    for (const n of graph.nodes) {
      if (n.id in out) continue;
      const c = computeDerived(n);
      if (c > 0 && isFinite(c)) {
        out[n.id] = c;
        changed = true;
      }
    }
    if (!changed) break;
  }

  // ----- pass 3: reverse-infer ReferenceOscillator carrier from
  // downstream PFD / SDM / Spurs (which all carry an f_pfd_hz hint).
  // This handles the lmx2594-style PLL preset where ``ref`` has no
  // own ``_carrier_hz`` parameter and pure forward propagation can't
  // know whether the design uses 100/200 MHz reference.  We pick the
  // first non-trivial f_pfd_hz reachable via direct out-edges; if no
  // such hint exists fall back to the historical 100 MHz default.
  for (const n of graph.nodes) {
    if (n.type !== "ReferenceOscillator") continue;
    if (n.id in out) continue;
    let inferred = 0;
    for (const e of outEdges[n.id]) {
      const ds = nodes[e.dst_id];
      if (!ds) continue;
      const dsParams = ds.params || {};
      const fp = Number(dsParams.f_pfd_hz);
      if (isFinite(fp) && fp > 0) { inferred = fp; break; }
    }
    out[n.id] = inferred > 0 ? inferred : (DEFAULT_SELF_CARRIER_HZ.ReferenceOscillator || 100e6);
  }

  // ----- pass 4: re-run derived propagation now that any newly-resolved
  // RefOsc carriers can flow downstream.  Rare in practice (RefOsc
  // typically feeds PFD which is already self-carrier), but free to run.
  for (let pass = 0; pass < MAX_PASSES; pass++) {
    let changed = false;
    for (const n of graph.nodes) {
      if (n.id in out) continue;
      const c = computeDerived(n);
      if (c > 0 && isFinite(c)) {
        out[n.id] = c;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return out;
}

// Compact carrier-frequency formatter for edge labels (canvas-tight).
// 2.4e9 -> "2.4G", 100e6 -> "100M", 1.5e6 -> "1.5M", 100e3 -> "100k",
// 0/NaN -> "" so caller can skip the label entirely.
//
// We round to a sensible decimal count then round-trip through
// ``parseFloat`` to strip insignificant trailing zeros (so "100.0M"
// becomes "100M" but "2.40G" becomes "2.4G").  Earlier versions used
// ``replace(/\.?0+$/, "")`` which incorrectly chewed off trailing
// zeros on integer-valued strings (e.g. "100" -> "1") and made
// 100 MHz render as "1M" on the canvas.
function formatCarrierHz(hz) {
  if (!hz || !isFinite(hz) || hz <= 0) return "";
  const fmt = (val, dp) => {
    const s = parseFloat(val.toFixed(dp)).toString();
    return s;
  };
  const a = Math.abs(hz);
  if (a >= 1e9) {
    const v = hz / 1e9;
    const dp = v >= 100 ? 0 : (v >= 10 ? 1 : 3);
    return fmt(v, dp) + "G";
  }
  if (a >= 1e6) {
    const v = hz / 1e6;
    const dp = v >= 100 ? 0 : 1;
    return fmt(v, dp) + "M";
  }
  if (a >= 1e3) {
    const v = hz / 1e3;
    const dp = v >= 100 ? 0 : 1;
    return fmt(v, dp) + "k";
  }
  return fmt(hz, 0);
}

function svgClientToSvg(clientX, clientY) {
  const svg = document.getElementById("canvas");
  const rect = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  return {
    x: (clientX - rect.left) / rect.width  * (vb.width  || rect.width),
    y: (clientY - rect.top)  / rect.height * (vb.height || rect.height),
  };
}

function onCanvasMouseDown(e) {
  // 1. Port click -> start/finish wire.
  const port = e.target.closest(".port");
  if (port) {
    handlePortClick(port);
    e.preventDefault();
    return;
  }

  // 2. Edge click -> select edge (for delete).
  const edge = e.target.closest(".edge:not(.wire-temp)");
  if (edge) {
    state.selectedEdgeIdx = parseInt(edge.dataset.idx, 10);
    state.selectedId = null;
    cancelWire(/*silent*/ true);
    renderProps();
    renderCanvas();
    e.preventDefault();
    return;
  }

  // 3. Node body click -> select + start drag.
  const g = e.target.closest(".gnode");
  if (!g) {
    state.selectedId = null;
    state.selectedEdgeIdx = null;
    cancelWire(/*silent*/ true);
    renderProps();
    renderCanvas();
    return;
  }
  state.selectedId = g.dataset.id;
  state.selectedEdgeIdx = null;
  cancelWire(/*silent*/ true);
  const node = state.graph.nodes.find((n) => n.id === g.dataset.id);
  if (!node) return;
  const pos = node.position || [0, 0];
  const { x: mx, y: my } = svgClientToSvg(e.clientX, e.clientY);
  const node_x = CANVAS_PAD_X + pos[0] * GRID_X;
  const node_y = CANVAS_PAD_Y + (pos[1] + 1) * GRID_Y;
  state.drag = {
    id: node.id,
    dx: (mx - node_x) / GRID_X,
    dy: (my - node_y) / GRID_Y,
    moved: false,
  };
  renderProps();
  renderCanvas();
  e.preventDefault();
}

function onCanvasMouseMove(e) {
  // (a) Wire-in-progress: live-update temp path.
  if (state.wire) {
    const { x: mx, y: my } = svgClientToSvg(e.clientX, e.clientY);
    state.wire.x = mx;
    state.wire.y = my;
    const a = state.portPos.get(`${state.wire.src_id}|${state.wire.src_port}`);
    const tmp = document.getElementById("wire-temp");
    if (a && tmp) tmp.setAttribute("d", cubicPath(a.x, a.y, mx, my));
    return;
  }
  // (b) Node-drag.
  if (!state.drag) return;
  const node = state.graph.nodes.find((n) => n.id === state.drag.id);
  if (!node) return;
  const { x: mx, y: my } = svgClientToSvg(e.clientX, e.clientY);
  let gx = (mx - CANVAS_PAD_X) / GRID_X - state.drag.dx;
  let gy = (my - CANVAS_PAD_Y) / GRID_Y - state.drag.dy - 1;
  gx = Math.max(0, gx);
  node.position = [gx, gy];
  state.drag.moved = true;
  renderCanvas();
}

function onCanvasMouseUp() {
  if (!state.drag) return;
  if (state.drag.moved) {
    const node = state.graph.nodes.find((n) => n.id === state.drag.id);
    if (node && node.position) {
      node.position = [
        Math.round(node.position[0] * 2) / 2,
        Math.round(node.position[1] * 2) / 2,
      ];
    }
    document.getElementById("json-view").textContent =
      JSON.stringify(state.graph, null, 2);
  }
  state.drag = null;
  renderCanvas();
}

// ----------------------------------------------------- wire mode (port -> port)
function handlePortClick(circle) {
  const id   = circle.dataset.nodeId;
  const port = circle.dataset.portName;
  const dir  = circle.dataset.direction;

  if (!state.wire) {
    if (dir !== "out") {
      flash("Start a wire from an OUT port (right side)", "bad");
      return;
    }
    const a = state.portPos.get(`${id}|${port}`);
    state.wire = { src_id: id, src_port: port, x: a?.x ?? 0, y: a?.y ?? 0 };
    flash(`Wire from ${id}.${port} - click an IN port to connect (Esc to cancel)`);
    renderCanvas();
    return;
  }
  // A wire is in progress.
  if (state.wire.src_id === id && state.wire.src_port === port) {
    cancelWire();   // clicking source again cancels
    return;
  }
  if (dir !== "in") {
    // Treat clicking another OUT as restarting the wire from there.
    cancelWire(/*silent*/ true);
    handlePortClick(circle);
    return;
  }
  if (state.wire.src_id === id) {
    flash("Cannot connect a node to itself", "bad");
    return;
  }
  // Type-check via NodeSpec PortSpec.kind (warn-only - kinds may interop).
  const srcSpec = _getPortSpec(state.wire.src_id, state.wire.src_port);
  const dstSpec = _getPortSpec(id, port);
  if (srcSpec && dstSpec && srcSpec.kind !== dstSpec.kind) {
    flash(`Type mismatch: ${srcSpec.kind} -> ${dstSpec.kind}`, "bad");
    // Allow it anyway - the backend evaluator is the source of truth.
  }
  // Reject duplicate edge.
  const exists = (state.graph.edges || []).some(
    (e) => e.src_id === state.wire.src_id && e.src_port === state.wire.src_port
        && e.dst_id === id && e.dst_port === port,
  );
  if (exists) {
    flash("Edge already exists", "bad");
    cancelWire(/*silent*/ true);
    return;
  }
  state.graph.edges = state.graph.edges || [];
  state.graph.edges.push({
    src_id:   state.wire.src_id,
    src_port: state.wire.src_port,
    dst_id:   id,
    dst_port: port,
  });
  flash(`Connected ${state.wire.src_id}.${state.wire.src_port} -> ${id}.${port}`, "good");
  state.wire = null;
  renderCanvas();
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
}

function _getPortSpec(nodeId, portName) {
  const n = state.graph.nodes.find((x) => x.id === nodeId);
  if (!n) return null;
  const sch = state.nodeTypes[n.type];
  if (!sch || !sch.ports) return null;
  return sch.ports.find((p) => p.name === portName) || null;
}

function cancelWire(silent = false) {
  if (!state.wire) return;
  state.wire = null;
  if (!silent) flash("Wire cancelled");
  renderCanvas();
}

// ------------------------------------------------------ LoopMotif internals
// Display-only schematic: same SVG node/edge language as the main canvas.
// The closed loop is NOT expanded into an evaluable outer DAG.

function parseLoopMotifRecipe(recipe) {
  return String(recipe || "div:1").split("|").map((s) => {
    const [k, v] = s.split(":");
    return { kind: (k || "").trim(), arg: (v || "").trim() };
  }).filter((s) => s.kind);
}

function buildLoopMotifInternalGraph(node) {
  const params = node.params || {};
  const stages = parseLoopMotifRecipe(params.recipe);
  const mixerPn = params._mixer_part_number || null;
  const pfdinPn = params._pfdin_part_number || null;
  const partList = Array.isArray(params._part_numbers) ? params._part_numbers : [];
  const pllPn = pfdinPn || partList.find((p) => /^(LMX|ADF|HMC|MAX)/i.test(String(p))) || null;
  const vcoHz = Number(params.vco_carrier_hz || params.carrier_hz || params._carrier_hz) || null;
  const fPfd = Number(params.f_pfd_hz) || null;
  const loopKind = String(params._loop_kind || "");

  const nodes = [];
  const edges = [];
  const add = (id, type, position, p = {}, category = null) => {
    nodes.push({
      id, type, position, params: p,
      _category: category,
      _ext: type === "ExtPort",
    });
  };
  const wire = (src_id, src_port, dst_id, dst_port, cls = "") => {
    edges.push({ src_id, src_port, dst_id, dst_port, _cls: cls });
  };

  // Core closed-loop chain: VCO → feedback stages → PFD → LF ↻ VCO
  // External stubs (dashed) show how the outer FlowGraph attaches.
  const vcoParams = {
    f_carrier_hz: vcoHz || undefined,
    _part_number: pllPn || undefined,
  };
  if (loopKind) vcoParams._loop_kind = loopKind;
  add("vco", "LeesonVCO", [1, 1], vcoParams, "vco");
  add("ext_out", "ExtPort", [1, 0], { label: "OUT", role: "to outer graph" }, "composer");
  wire("vco", "out", "ext_out", "in", "edge-ext");

  let prevId = "vco";
  let prevPort = "out";
  let col = 2;
  let mixId = null;
  let ddsId = null;

  stages.forEach((st, i) => {
    const id = `stage_${i}_${st.kind}`;
    if (st.kind === "mix") {
      add(id, "Mixer", [col, 1], {
        _part_number: mixerPn || undefined,
        note: loopKind === "pfdin_offset_mix"
          ? "external mixer → PFDIN"
          : "feedback mixer",
      }, "mixer");
      wire(prevId, prevPort, id, "rf_in");
      mixId = id;
      add("ext_lo", "ExtPort", [col, 0], { label: "LO", role: "aux_in_1" }, "source");
      wire("ext_lo", "out", id, "lo_in", "edge-ext");
      prevId = id;
      prevPort = "if_out";
    } else if (st.kind === "mult") {
      add(id, "FrequencyMultiplier", [col, 1], {
        multiplication_factor: parseFloat(st.arg) || 1,
      }, "multiplier");
      wire(prevId, prevPort, id, "rf_in");
      prevId = id;
      prevPort = "rf_out";
    } else if (st.kind === "ddsdiv") {
      add(id, "DDS", [col, 1], {
        ratio_hint: st.arg || "R",
        note: "DDS as ÷R in feedback",
      }, "modulator");
      wire(prevId, prevPort, id, "rf_in");
      ddsId = id;
      add("ext_clk", "ExtPort", [col, 0], { label: "CLK", role: "aux_in_2" }, "source");
      wire("ext_clk", "out", id, "clock", "edge-ext");
      prevId = id;
      prevPort = "out";
    } else {
      // div (default)
      add(id, "IntegerDivider", [col, 1], {
        n_div: parseFloat(st.arg) || 1,
        floor_dbc_hz: params.div_floor_dbc_hz,
      }, "divider");
      wire(prevId, prevPort, id, "rf_in");
      prevId = id;
      prevPort = "rf_out";
    }
    col += 1;
  });

  const pfdParams = {
    f_pfd_hz: fPfd || undefined,
    pfd_fom_dbc_hz: params.pfd_fom_dbc_hz,
    _part_number: pllPn || undefined,
  };
  if (loopKind === "pfdin_offset_mix") {
    pfdParams.note = "PFDIN (N bypass)";
  }
  add("pfd", "PfdChargePump", [col, 1], pfdParams, "pll");
  wire(prevId, prevPort, "pfd", "fb_in");
  add("ext_ref", "ExtPort", [col, 2], { label: "REF", role: "ref_in" }, "source");
  wire("ext_ref", "out", "pfd", "ref_in", "edge-ext");

  add("lf", "LoopFilter2", [col + 1, 1], {
    bw_hz: params.bw_hz,
  }, "loop_filter");
  wire("pfd", "out", "lf", "in");
  // Control path back to VCO (schematic only; dashed).
  wire("lf", "out", "vco", "vtune", "edge-feedback");

  return { nodes, edges, recipe: String(params.recipe || "div:1"), mixId, ddsId };
}

function _schematicPortsFor(node) {
  if (node.type === "ExtPort") {
    const label = String(node.params?.label || "port");
    if (label === "OUT") {
      return { ins: [{ name: "in" }], outs: [] };
    }
    return { ins: [], outs: [{ name: "out" }] };
  }
  const table = {
    LeesonVCO: {
      ins: [{ name: "vtune" }],
      outs: [{ name: "out" }],
    },
    Mixer: {
      ins: [{ name: "rf_in" }, { name: "lo_in" }],
      outs: [{ name: "if_out" }],
    },
    IntegerDivider: {
      ins: [{ name: "rf_in" }],
      outs: [{ name: "rf_out" }],
    },
    FrequencyMultiplier: {
      ins: [{ name: "rf_in" }],
      outs: [{ name: "rf_out" }],
    },
    DDS: {
      ins: [{ name: "rf_in" }, { name: "clock" }],
      outs: [{ name: "out" }],
    },
    PfdChargePump: {
      ins: [{ name: "ref_in" }, { name: "fb_in" }],
      outs: [{ name: "out" }],
    },
    LoopFilter2: {
      ins: [{ name: "in" }],
      outs: [{ name: "out" }],
    },
  };
  return table[node.type] || {
    ins: [{ name: "in" }],
    outs: [{ name: "out" }],
  };
}

function _schematicNodeHeight(node) {
  const { ins, outs } = _schematicPortsFor(node);
  const portsH = Math.max(ins.length, outs.length, 1) * PORT_PITCH;
  const keys = Object.keys(node.params || {})
    .filter((k) => !k.startsWith("_") && k !== "label" && k !== "role")
    .slice(0, 2);
  return NODE_HEADER_H + portsH + keys.length * NODE_ROW_H + 14;
}

function _layoutLoopMotifSchematic(graph) {
  // Convert grid slots → pixel coords with generous spacing so the
  // feedback arc / LO stubs don't pile on top of the main chain.
  const padX = 48;
  const padY = 40;
  const gX = 260;
  const gY = 160;
  return {
    edges: graph.edges,
    recipe: graph.recipe,
    nodes: graph.nodes.map((n) => {
      const pos = n.position || [0, 0];
      return {
        ...n,
        x: padX + pos[0] * gX,
        y: padY + pos[1] * gY,
        h: _schematicNodeHeight(n),
      };
    }),
  };
}

function _motifPortPos(n, portName, direction) {
  const { ins, outs } = _schematicPortsFor(n);
  const list = direction === "in" ? ins : outs;
  const i = Math.max(0, list.findIndex((p) => p.name === portName));
  const yi = n.y + NODE_HEADER_H + PORT_TOP + i * PORT_PITCH;
  return direction === "in"
    ? { x: n.x, y: yi }
    : { x: n.x + NODE_W, y: yi };
}

function _motifEdgePath(e, byId) {
  const src = byId[e.src_id];
  const dst = byId[e.dst_id];
  if (!src || !dst) return null;
  // Producers expose "out" ports; ExtPort sinks (OUT) only have "in".
  // VCO→OUT uses src out + dst in; REF/LO/CLK→core uses ExtPort out + dst in.
  const srcDir = (_schematicPortsFor(src).outs.some((p) => p.name === e.src_port))
    ? "out" : "in";
  const dstDir = (_schematicPortsFor(dst).ins.some((p) => p.name === e.dst_port))
    ? "in" : "out";
  const a = _motifPortPos(src, e.src_port, srcDir);
  const b = _motifPortPos(dst, e.dst_port, dstDir);
  if (e._cls === "edge-feedback") {
    const y = Math.max(a.y, b.y, src.y + src.h, dst.y + dst.h) + 56;
    return `M ${a.x} ${a.y} C ${a.x + 40} ${y}, ${b.x - 40} ${y}, ${b.x} ${b.y}`;
  }
  if (Math.abs(a.x - b.x) < NODE_W * 0.6) {
    const midY = (a.y + b.y) / 2;
    return `M ${a.x} ${a.y} C ${a.x + 50} ${midY}, ${b.x - 50} ${midY}, ${b.x} ${b.y}`;
  }
  return cubicPath(a.x, a.y, b.x, b.y);
}

function motifClientToSvg(clientX, clientY) {
  const svg = document.getElementById("motif-internals-svg");
  if (!svg) return { x: 0, y: 0 };
  // Prefer CTM so dragging stays stable when viewBox/width grow.
  if (typeof svg.createSVGPoint === "function" && svg.getScreenCTM()) {
    const pt = svg.createSVGPoint();
    pt.x = clientX;
    pt.y = clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return { x: p.x, y: p.y };
  }
  const rect = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  const vw = vb.width || rect.width || 1;
  const vh = vb.height || rect.height || 1;
  return {
    x: (clientX - rect.left) / Math.max(rect.width, 1) * vw,
    y: (clientY - rect.top) / Math.max(rect.height, 1) * vh,
  };
}

function renderLoopMotifInternalsSvg() {
  const svg = document.getElementById("motif-internals-svg");
  const sch = state.motifSchematic;
  if (!svg || !sch) return;
  const laid = sch.nodes;
  const byId = Object.fromEntries(laid.map((n) => [n.id, n]));

  let edgeHTML = "";
  for (const e of sch.edges) {
    const d = _motifEdgePath(e, byId);
    if (!d) continue;
    const cls = ["edge", e._cls || ""].filter(Boolean).join(" ");
    edgeHTML += `<path class="${cls}" d="${d}" marker-end="url(#motif-arrow)"></path>`;
  }

  let nodesHTML = "";
  for (const n of laid) {
    const { ins, outs } = _schematicPortsFor(n);
    const cat = n._category
      || (state.nodeTypes[n.type] && state.nodeTypes[n.type].category)
      || "composer";
    const colour = NODE_COLOURS[cat] || "#888";
    const h = n.h;
    const title = n.type === "ExtPort"
      ? String(n.params?.label || "EXT")
      : n.type;
    const idLabel = n.type === "ExtPort"
      ? String(n.params?.role || "")
      : `#${n.id}`;
    const part = n.params?._part_number
      ? String(n.params._part_number)
      : "";
    const paramKeys = Object.keys(n.params || {})
      .filter((k) => !k.startsWith("_") && k !== "label" && k !== "role"
                     && n.params[k] !== undefined && n.params[k] !== null)
      .slice(0, 2);
    const paramsBaseY = n.y + NODE_HEADER_H
      + Math.max(ins.length, outs.length, 1) * PORT_PITCH + 12;
    const rowsHTML = paramKeys.map((k, i) => `
      <text class="kv" x="${n.x + 10}" y="${paramsBaseY + i * NODE_ROW_H}">
        ${escapeXml(k)} = <tspan class="v">${escapeXml(formatValue(n.params[k]))}</tspan>
      </text>`).join("");
    const inPortsHTML = ins.map((p, i) => {
      const cy = n.y + NODE_HEADER_H + PORT_TOP + i * PORT_PITCH;
      return `
        <circle class="port" cx="${n.x}" cy="${cy}" r="4.5"></circle>
        <text class="port-label" x="${n.x + 8}" y="${cy + 3}">${escapeXml(p.name)}</text>`;
    }).join("");
    const outPortsHTML = outs.map((p, i) => {
      const cy = n.y + NODE_HEADER_H + PORT_TOP + i * PORT_PITCH;
      return `
        <circle class="port port-out" cx="${n.x + NODE_W}" cy="${cy}" r="4.5"></circle>
        <text class="port-label" x="${n.x + NODE_W - 8}" y="${cy + 3}"
              text-anchor="end">${escapeXml(p.name)}</text>`;
    }).join("");
    let chipHTML = "";
    if (part) {
      const chipText = part.length > 18 ? part.slice(0, 17) + "…" : part;
      const chipW = Math.max(34, chipText.length * 6.0 + 10);
      const chipX = n.x + NODE_W - chipW - 6;
      chipHTML = `
        <rect class="part-chip" x="${chipX}" y="${n.y + 6}"
              width="${chipW}" height="14"></rect>
        <text class="part-chip-text" x="${chipX + chipW / 2}"
              y="${n.y + 16.5}" text-anchor="middle">${escapeXml(chipText)}</text>`;
    }
    const extCls = n._ext ? " ext-port" : "";
    const dragCls = state.motifDrag && state.motifDrag.id === n.id
      ? " dragging" : "";
    nodesHTML += `
      <g class="gnode${extCls}${dragCls}" data-id="${escapeXml(n.id)}">
        <title>${escapeXml(title)} ${escapeXml(idLabel)} — drag to move</title>
        <rect class="body" x="${n.x}" y="${n.y}" width="${NODE_W}" height="${h}"></rect>
        <rect class="header" x="${n.x}" y="${n.y}"
              width="${NODE_W}" height="${NODE_HEADER_H}" fill="${colour}"></rect>
        <text class="title" x="${n.x + 10}" y="${n.y + 17}">${escapeXml(title)}</text>
        ${chipHTML}
        <text class="id" x="${n.x + NODE_W - 10}" y="${n.y + 17}"
              text-anchor="end">${escapeXml(idLabel)}</text>
        ${inPortsHTML}
        ${outPortsHTML}
        ${rowsHTML}
      </g>`;
  }

  // Grow-only canvas so dragging near the edge doesn't shrink viewBox
  // and jump the pointer mapping mid-gesture.
  let maxX = sch._canvasW || 480;
  let maxY = sch._canvasH || 320;
  for (const n of laid) {
    maxX = Math.max(maxX, n.x + NODE_W + 80);
    maxY = Math.max(maxY, n.y + n.h + 100);
  }
  sch._canvasW = maxX;
  sch._canvasH = maxY;

  svg.innerHTML = `
    <defs>
      <marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#5b6470"></path>
      </marker>
    </defs>
    ${edgeHTML}
    ${nodesHTML}`;
  svg.setAttribute("viewBox", `0 0 ${maxX} ${maxY}`);
  svg.setAttribute("width", String(maxX));
  svg.setAttribute("height", String(maxY));
  _ensureMotifDragHandlers(svg);
}

function _ensureMotifDragHandlers(svg) {
  if (svg.dataset.dragBound === "1") return;
  svg.dataset.dragBound = "1";
  svg.addEventListener("mousedown", onMotifSvgMouseDown);
  window.addEventListener("mousemove", onMotifSvgMouseMove);
  window.addEventListener("mouseup", onMotifSvgMouseUp);
}

function onMotifSvgMouseDown(e) {
  if (e.button !== 0) return;
  const overlay = document.getElementById("motif-internals-overlay");
  if (!overlay || overlay.hidden || !state.motifSchematic) return;
  const g = e.target.closest(".gnode");
  if (!g) return;
  const id = g.dataset.id;
  const node = state.motifSchematic.nodes.find((n) => n.id === id);
  if (!node) return;
  const { x, y } = motifClientToSvg(e.clientX, e.clientY);
  state.motifDrag = { id, ox: x - node.x, oy: y - node.y };
  e.preventDefault();
  e.stopPropagation();
  renderLoopMotifInternalsSvg();
}

function onMotifSvgMouseMove(e) {
  if (!state.motifDrag || !state.motifSchematic) return;
  const node = state.motifSchematic.nodes.find((n) => n.id === state.motifDrag.id);
  if (!node) return;
  const { x, y } = motifClientToSvg(e.clientX, e.clientY);
  node.x = Math.max(8, x - state.motifDrag.ox);
  node.y = Math.max(8, y - state.motifDrag.oy);
  renderLoopMotifInternalsSvg();
  e.preventDefault();
}

function onMotifSvgMouseUp() {
  if (!state.motifDrag) return;
  state.motifDrag = null;
  renderLoopMotifInternalsSvg();
}

function openLoopMotifInternals(node) {
  if (!node || node.type !== "LoopMotif") return;
  const overlay = document.getElementById("motif-internals-overlay");
  const title = document.getElementById("motif-internals-title");
  if (!overlay || !title) {
    flash("Internals panel missing — hard-refresh the page (Ctrl+F5)", "bad");
    return;
  }
  try {
    const g = buildLoopMotifInternalGraph(node);
    state.motifSchematic = _layoutLoopMotifSchematic(g);
    state.motifDrag = null;
    const pn = node.params?._part_number ? ` · ${node.params._part_number}` : "";
    title.textContent = `LoopMotif #${node.id}  ↻  ${g.recipe}${pn}`;
    overlay.hidden = false;
    renderLoopMotifInternalsSvg();
  } catch (err) {
    console.error("LoopMotif internals failed:", err);
    flash(`Show internals failed: ${err}`, "bad");
  }
}

function closeLoopMotifInternals() {
  const overlay = document.getElementById("motif-internals-overlay");
  if (overlay) overlay.hidden = true;
  state.motifDrag = null;
  state.motifSchematic = null;
}

function onCanvasDoubleClick(e) {
  const g = e.target.closest(".gnode");
  if (!g || !state.graph) return;
  const node = state.graph.nodes.find((n) => n.id === g.dataset.id);
  if (node && node.type === "LoopMotif") {
    e.preventDefault();
    openLoopMotifInternals(node);
  }
}

// -------------------------------------------------------------- properties
function renderProps() {
  const root = document.getElementById("props");
  const empty = document.getElementById("props-empty");
  const title = document.getElementById("props-title");
  root.innerHTML = "";
  if (!state.selectedId || !state.graph) { empty.style.display = ""; title.textContent = "Properties"; return; }
  empty.style.display = "none";

  const node = state.graph.nodes.find((n) => n.id === state.selectedId);
  if (!node) return;
  const sch = state.nodeTypes[node.type];
  title.textContent = `${node.type} #${node.id}`;

  if (node.type === "LoopMotif") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn motif-expand";
    btn.textContent = "Show internals ↻";
    btn.title = "Open a schematic of VCO / feedback / PFD / loop filter";
    btn.addEventListener("click", () => openLoopMotifInternals(node));
    root.appendChild(btn);
  }

  // M14.3: surface real-component metadata (part_number, manufacturer,
  // package, price, power, fit quality) at the top of the panel.
  const meta = realMetaOf(node);
  if (meta) {
    const info = document.createElement("div");
    info.className = "real-info";
    const rows = [
      ["package",   meta.package || "-"],
      ["price",     meta.price_usd != null ? `$${meta.price_usd.toFixed(2)}` : "-"],
      ["power",     meta.power_mw  != null ? `${meta.power_mw.toFixed(1)} mW` : "-"],
      ["fit",       meta.fit_quality || "(default)"],
    ];
    // M14.20: clickable per-part datasheet chips.  Macros (LoopMotif)
    // carry a _part_numbers list of their real constituents; plain real
    // nodes expose the single part.  Clicking opens the library's own
    // cached PDF via /api/datasheet_pdf (no vendor-website links).
    const partList = Array.isArray(node.params._part_numbers)
      ? node.params._part_numbers.filter((p) => p && !/macro/i.test(p))
      : [meta.part_number];
    const chips = partList.map((pn) =>
      `<button class="ds-pdf-chip" data-pn="${escapeXml(pn)}"
         title="Open local datasheet PDF">${escapeXml(pn)}</button>`).join(" ");
    info.innerHTML = `
      <div class="ri-head">
        <span class="ri-pn">${escapeXml(meta.part_number)}</span>
        <span class="ri-mfr">${escapeXml(meta.manufacturer || "")}</span>
      </div>
      ${rows.map(([k, v]) =>
        `<div class="ri-row"><span class="k">${k}</span>` +
        `<span class="v">${escapeXml(v)}</span></div>`).join("")}
      <div class="ri-row ri-ds"><span class="k">datasheet</span>
        <span class="v">${chips}</span></div>
    `;
    info.querySelectorAll(".ds-pdf-chip").forEach((btn) => {
      btn.addEventListener("click", () => openDatasheetPdf(btn.dataset.pn));
    });
    root.appendChild(info);
  }

  if (!sch) {
    if (!meta) root.textContent = "(no schema available)";
    return;
  }

  for (const p of sch.params) {
    if (p.name && p.name.startsWith("_")) continue;          // M14.3: hide _meta
    const val = node.params[p.name] ?? p.default;
    const f = document.createElement("div"); f.className = "field";
    f.innerHTML = `
      <label>${p.name} <span class="unit">${p.unit}</span></label>
      <input type="number" step="any" value="${val}" />
      <div class="desc">${p.description || ""}</div>
      <div class="range">range: [${p.range_lo}, ${p.range_hi}]
        ${p.log_scale ? "(log)" : ""}${p.integer ? " (int)" : ""}</div>`;
    const inp = f.querySelector("input");
    inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (!isFinite(v)) { flash("Not a number", "bad"); inp.value = node.params[p.name]; return; }
      if (v < p.range_lo || v > p.range_hi) {
        flash(`out of range [${p.range_lo}, ${p.range_hi}]`, "bad");
        inp.value = node.params[p.name];
        return;
      }
      node.params[p.name] = v;
      renderCanvas();   // update on-canvas summary
      flash(`${p.name} = ${v}`, "good");
    });
    root.appendChild(f);
  }
}

// -------------------------------------------------------------- actions
async function onFileLoad(e) {
  const f = e.target.files[0]; if (!f) return;
  const text = await f.text();
  try {
    const graph = JSON.parse(text);
    state.graph = await api("POST", "/api/flow_graph/save", graph);
    afterGraphChanged(`Loaded ${f.name}`);
  } catch (err) { flash(String(err), "bad"); }
}

function saveJSON() {
  if (!state.graph) return flash("No graph loaded", "bad");
  const blob = new Blob([JSON.stringify(state.graph, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "flow_graph.json";
  a.click();
  URL.revokeObjectURL(a.href);
  flash("Saved flow_graph.json", "good");
}

async function evaluate() {
  if (!state.graph) return flash("No graph loaded", "bad");
  flash("Evaluating...");
  try {
    const r = await api("POST", "/api/flow_graph/evaluate", state.graph);
    drawPN(r.offsets_hz, r.L_dbc_hz);
    drawMetrics(r.metrics);
    switchTab("pn");
    flash("Evaluation complete", "good");
  } catch (err) { flash(String(err), "bad"); }
}

async function showBom() {
  if (!state.graph) return flash("No graph loaded", "bad");
  try {
    const b = await api("POST", "/api/flow_graph/bom", state.graph);
    drawBom(b);
    switchTab("bom");
  } catch (err) { flash(String(err), "bad"); }
}

// M14.20: open a part's datasheet PDF from the *local* library cache.
// Falls back to a flash message when the PDF was never scraped -- we
// deliberately do not bounce the user to the vendor website.
async function openDatasheetPdf(partNumber) {
  const url = `/api/datasheet_pdf/${encodeURIComponent(partNumber)}`;
  try {
    const head = await fetch(url, { method: "HEAD" });
    if (head.ok) { window.open(url, "_blank"); return; }
    flash(`No local datasheet PDF cached for ${partNumber}`, "bad");
  } catch (err) { flash(String(err), "bad"); }
}

// M14.19: datasheet compliance audit -- compares every real part's
// operating point in the loaded graph against its library datasheet
// limits (bands / harmonic order / drive / PFD rate / DDS Nyquist).
async function showDatasheetCheck() {
  if (!state.graph) return flash("No graph loaded", "bad");
  try {
    const r = await api("POST", "/api/flow_graph/datasheet_check", state.graph);
    drawDatasheetCheck(r);
    switchTab("datasheet");
    const s = r.summary || {};
    const kind = (s.fail > 0) ? "bad" : (s.warn > 0) ? "" : "good";
    flash(`Datasheet check: ${s.pass || 0} pass / ${s.warn || 0} warn / ${s.fail || 0} fail`, kind);
  } catch (err) { flash(String(err), "bad"); }
}

function drawDatasheetCheck(r) {
  const rows = r.rows || [];
  const s = r.summary || {};
  const sumEl = document.getElementById("ds-summary");
  sumEl.innerHTML = rows.length
    ? `<span class="bom-chip">${s.n_parts_checked || 0} real parts</span>
       <span class="bom-chip">${s.n_checks || 0} checks</span>
       <span class="bom-chip ds-pass">${s.pass || 0} pass</span>
       <span class="bom-chip ds-warn">${s.warn || 0} warn</span>
       <span class="bom-chip ds-fail">${s.fail || 0} fail</span>`
    : `<span class="hint">No real catalogue parts in this graph &mdash;
       load an Auto-Design candidate (with "Use real parts") first.</span>`;
  const tbody = document.querySelector("#ds-table tbody");
  tbody.innerHTML = "";
  for (const row of rows) {
    const tr = document.createElement("tr");
    tr.className = `ds-row ds-${row.status}`;
    // Prefer the library's own cached PDF (datasheet_local endpoint)
    // over the vendor web link.
    const pdfHref = row.datasheet_local || "";
    const part = pdfHref
      ? `<a href="${escapeXml(pdfHref)}" target="_blank" rel="noopener"
           title="Open local datasheet PDF">${escapeXml(row.part_number)}</a>`
      : escapeXml(row.part_number);
    tr.innerHTML = `
      <td>${escapeXml(row.node_id)}</td>
      <td>${part}<span class="ds-mfr">${escapeXml(row.manufacturer)}</span></td>
      <td>${escapeXml(row.category)}</td>
      <td>${escapeXml(row.check)}</td>
      <td>${escapeXml(row.design_value)}</td>
      <td>${escapeXml(row.datasheet_limit)}</td>
      <td><span class="ds-badge ds-${row.status}">${escapeXml(row.status)}</span></td>
      <td class="ds-note">${escapeXml(row.note || "")}</td>`;
    tbody.appendChild(tr);
  }
}

function drawPN(f, L, opts = {}) {
  const traces = [{
    x: f, y: L, mode: "lines",
    line: { color: opts.color || "#58a6ff", width: opts.width || 2 },
    name: opts.name || "L(f)",
  }];
  drawPNMulti(traces, opts.containerId || "pn-plot", opts);
}

function drawPNMulti(traces, containerId = "pn-plot", opts = {}) {
  const layout = {
    paper_bgcolor: "#0d1117", plot_bgcolor: "#0d1117",
    font: { color: "#c9d1d9", family: "ui-monospace,Consolas,monospace", size: 11 },
    margin: { t: opts.title ? 36 : 24, r: opts.legend ? 140 : 18, b: 40, l: 60 },
    xaxis: { title: "Offset f [Hz]", type: "log", gridcolor: "#21262d" },
    yaxis: { title: "L(f) [dBc/Hz]", gridcolor: "#21262d" },
    showlegend: !!opts.legend,
    legend: opts.legend ? {
      orientation: "v",
      x: 1.02, y: 1,
      bgcolor: "rgba(13,17,23,0.8)",
      font: { size: 10 },
    } : undefined,
    title: opts.title ? { text: opts.title, font: { size: 12 } } : undefined,
  };
  if (opts.jitterBandHz && opts.jitterBandHz.length === 2) {
    layout.shapes = [{
      type: "rect",
      xref: "x", yref: "paper",
      x0: opts.jitterBandHz[0], x1: opts.jitterBandHz[1],
      y0: 0, y1: 1,
      fillcolor: "rgba(88,166,255,0.08)",
      line: { width: 0 },
    }];
  }
  Plotly.newPlot(containerId, traces, layout, { displaylogo: false, responsive: true });
}

function drawMetrics(m) {
  const fmt = (k, v) => {
    if (k === "f_carrier_hz") return `${(v / 1e9).toFixed(4)} GHz`;
    if (k === "f_pfd_hz")     return `${(v / 1e6).toFixed(2)} MHz`;
    if (k === "loop_bw_hz")   return `${(v / 1e3).toFixed(1)} kHz`;
    if (k === "phase_margin_deg") return `${v.toFixed(1)} deg`;
    if (k === "jitter_seconds")   return `${(v * 1e12).toFixed(2)} ps RMS`;
    if (k === "max_spur_dbc")     return Number.isNaN(v) ? "(none)" : `${v.toFixed(1)} dBc`;
    if (k === "n_div")            return v.toFixed(4);
    if (typeof v === "number")    return v.toString();
    return String(v);
  };
  const tbody = document.querySelector("#metrics-table tbody");
  tbody.innerHTML = "";
  for (const k of Object.keys(m)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${k}</td><td><strong>${fmt(k, m[k])}</strong></td>`;
    tbody.appendChild(tr);
  }
}

function drawBom(b) {
  const tbody = document.querySelector("#bom-table tbody");
  tbody.innerHTML = "";
  for (const it of b.items) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${it.designator}</td>
      <td>${it.type}</td>
      <td>${it.pretty}</td>
      <td>${it.raw_value.toExponential(3)}</td>
      <td>${it.vendor}</td>
      <td>$${it.unit_price_usd.toFixed(3)}</td>`;
    tbody.appendChild(tr);
  }
  document.getElementById("bom-total").textContent =
    `$${b.total_usd.toFixed(3)} (${b.num_components} parts)`;
}

function switchTab(name) {
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t.dataset.tab === name);
  for (const p of document.querySelectorAll(".pane")) p.classList.toggle("active", p.id === `pane-${name}`);
  if (name === "json" && state.graph) {
    document.getElementById("json-view").textContent =
      JSON.stringify(state.graph, null, 2);
  }
  if (name === "pn" && window.Plotly) Plotly.Plots.resize("pn-plot");
}

function afterGraphChanged(msg) {
  state.selectedId = null;
  renderCanvas();
  renderProps();
  if (msg) flash(msg, "good");
  document.getElementById("json-view").textContent =
    JSON.stringify(state.graph, null, 2);
  // Auto-evaluate so the user sees something immediately.
  evaluate().catch(() => {});
}

function escapeXml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&apos;");
}

function formatValue(v) {
  if (v === null || v === undefined) return "-";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string") return v;
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  const a = Math.abs(n);
  if (a === 0) return "0";
  if (a >= 1e9)  return (n / 1e9).toFixed(2) + "G";
  if (a >= 1e6)  return (n / 1e6).toFixed(2) + "M";
  if (a >= 1e3)  return (n / 1e3).toFixed(2) + "k";
  if (a >= 1)    return n.toFixed(2);
  if (a >= 1e-3) return (n * 1e3).toFixed(2) + "m";
  if (a >= 1e-6) return (n * 1e6).toFixed(2) + "u";
  if (a >= 1e-9) return (n * 1e9).toFixed(2) + "n";
  if (a >= 1e-12) return (n * 1e12).toFixed(2) + "p";
  return n.toExponential(2);
}

// =============================================================
// M11 Auto-Design panel: spec -> POST /api/optimize -> top-K cards
// =============================================================
// ----------------------------------------------------------------- M14.13
// Sticky Design-Intent fields
//
// Every field on the Auto-Design panel is mirrored to localStorage so
// the user's targets survive page reloads, panel close/reopen, and
// candidate-card clicks (which mutate ``state.graph`` and used to
// trigger an aggressive prefill that overwrote the user's typed carrier
// with an intermediate DDS frequency).
//
// Storage key format: ``rfnn.ad.<input-id>``.  Plain string values
// (matching ``input.value``); we don't bother with JSON for these
// scalar fields.  Checkbox state is stored as ``"1"`` / ``"0"``.
const STICKY_TEXT_FIELDS = [
  "ad-fc", "ad-jit", "ad-spur", "ad-tol", "ad-switch",
  "ad-topk", "ad-mode", "ad-steps", "ad-budget", "ad-objective", "ad-diversity",
  // M14.14: XO frequency + range-mode fields are also persisted.
  "ad-fxo", "ad-fc-mode", "ad-fmin", "ad-fmax",
];
const STICKY_BOOL_FIELDS = ["ad-real-parts"];
const STICKY_PREFIX = "rfnn.ad.";

function installStickyDesignIntent() {
  for (const id of STICKY_TEXT_FIELDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    const stored = localStorage.getItem(STICKY_PREFIX + id);
    if (stored != null && stored !== "") el.value = stored;
    el.addEventListener("input", () => {
      localStorage.setItem(STICKY_PREFIX + id, el.value);
    });
    el.addEventListener("change", () => {
      localStorage.setItem(STICKY_PREFIX + id, el.value);
    });
  }
  for (const id of STICKY_BOOL_FIELDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    const stored = localStorage.getItem(STICKY_PREFIX + id);
    if (stored != null) el.checked = stored === "1";
    el.addEventListener("change", () => {
      localStorage.setItem(STICKY_PREFIX + id, el.checked ? "1" : "0");
    });
  }
  // M14.14: wire the frequency-mode selector to show/hide the right rows.
  const modeSel = document.getElementById("ad-fc-mode");
  if (modeSel) {
    const sync = () => syncFcModeRows(modeSel.value);
    modeSel.addEventListener("change", sync);
    sync();   // initial state on panel build
  }
  // M14.14-fix: when Carrier centre changes in Range mode, auto-snap
  // f_min / f_max to ±5 % around the new centre IF the existing band
  // is now inconsistent with it.  Otherwise the user gets a silent
  // mismatch (typed 15 G into Carrier but search runs on stale
  // [2 G, 2.8 G] band).
  const fcEl = document.getElementById("ad-fc");
  if (fcEl) {
    fcEl.addEventListener("change", () => {
      if (modeSel && modeSel.value === "range") {
        autoSnapBandToCentre(true);
      }
    });
  }
}

function syncFcModeRows(mode) {
  // M14.14-fix: in *both* modes the Carrier field is visible.  In Point
  // mode it's the only field; in Range mode it serves as the "centre"
  // (relabelled accordingly) and is shown alongside f_min / f_max so
  // there's no possibility of the user editing one and the others
  // staying stale.  An earlier iteration hid the Carrier field in
  // Range mode -> a 15 GHz typed into Carrier was silently ignored
  // when the user had Range mode left over from an earlier session.
  const fcRow   = document.getElementById("ad-fc-row");
  const fcLabel = document.getElementById("ad-fc-label");
  const fminRow = document.getElementById("ad-fmin-row");
  const fmaxRow = document.getElementById("ad-fmax-row");
  if (!fcRow || !fminRow || !fmaxRow) return;
  if (mode === "range") {
    fcRow.hidden = false;
    if (fcLabel) fcLabel.textContent = "Carrier centre (Hz)";
    fminRow.hidden = false;
    fmaxRow.hidden = false;
    // If the current fmin/fmax is inconsistent with the centre (e.g.
    // user just typed a fresh centre while range fields are stale),
    // auto-snap the band to ±5 % around the new centre.  This is the
    // 99 %-of-the-time correct default; the user can still edit fmin/
    // fmax afterwards.
    autoSnapBandToCentre(/*only_if_inconsistent=*/true);
  } else {
    fcRow.hidden = false;
    if (fcLabel) fcLabel.textContent = "Carrier (Hz)";
    fminRow.hidden = true;
    fmaxRow.hidden = true;
  }
}

function autoSnapBandToCentre(only_if_inconsistent = true) {
  const fc   = parseFloat((document.getElementById("ad-fc")  || {}).value);
  const fmin = parseFloat((document.getElementById("ad-fmin")|| {}).value);
  const fmax = parseFloat((document.getElementById("ad-fmax")|| {}).value);
  if (!isFinite(fc) || fc <= 0) return;
  const inconsistent = !isFinite(fmin) || !isFinite(fmax)
                     || fmin <= 0 || fmax <= fmin
                     || fc < fmin || fc > fmax;
  if (only_if_inconsistent && !inconsistent) return;
  const newMin = fc * 0.95;
  const newMax = fc * 1.05;
  const fminEl = document.getElementById("ad-fmin");
  const fmaxEl = document.getElementById("ad-fmax");
  if (fminEl) {
    fminEl.value = String(newMin);
    fminEl.dispatchEvent(new Event("change"));   // persist to localStorage
  }
  if (fmaxEl) {
    fmaxEl.value = String(newMax);
    fmaxEl.dispatchEvent(new Event("change"));
  }
}

function openAutoDesign() {
  document.getElementById("auto-design-overlay").hidden = false;

  // M14.13: NEVER overwrite the carrier field on panel-open.  The
  // user's target is sourced exclusively from the input (which is
  // pre-restored from localStorage by ``installStickyDesignIntent``).
  // Pre-M14.13 the panel auto-prefilled from ``state.graph`` whenever
  // a candidate had been clicked, which silently changed the user's
  // target frequency every time they inspected a Pareto candidate.
  //
  // We intentionally fall through to nothing here: the field already
  // shows whatever value the user last set (or the HTML default
  // ``2.4e9`` for first-time visitors).
}
function closeAutoDesign() {
  document.getElementById("auto-design-overlay").hidden = true;
}

async function runAutoDesign() {
  const status = document.getElementById("ad-status");
  const cards  = document.getElementById("ad-cards");
  const runBtn = document.getElementById("ad-run");
  const cancelBtn = document.getElementById("ad-cancel");
  const progress = document.getElementById("ad-progress");
  const pFill = document.getElementById("ad-progress-fill");
  const pStage = document.getElementById("ad-progress-stage");
  const pLog = document.getElementById("ad-progress-log");
  cards.innerHTML = "";
  status.className = "ad-status";
  status.textContent = "";
  runBtn.disabled = true;
  cancelBtn.hidden = false;
  progress.hidden = false;
  pFill.style.width = "0%";
  pStage.textContent = "starting…";
  pLog.innerHTML = "";

  const mode    = document.getElementById("ad-mode").value;
  const nSteps  = parseInt(document.getElementById("ad-steps").value, 10);
  const hint = (mode === "templated")    ? "1-5 s"
             : (mode === "open_dag")     ? "30-90 s"
             : (mode === "stage_hybrid") ? "20-60 s"
             : (mode === "auto")         ? "1.5-2.5 min"
                                         : "10-30 s";
  status.textContent = `Searching (mode=${mode}, expected ${hint})...`;

  const realCb = document.getElementById("ad-real-parts");
  const useRealParts = !!(realCb && realCb.checked && !realCb.disabled);
  const ignoredRealParts =
    useRealParts && !(mode === "stage_hybrid" || mode === "open_dag" || mode === "auto");

  const fcMode  = (document.getElementById("ad-fc-mode") || {}).value || "point";
  const fcVal   = parseFloat(document.getElementById("ad-fc").value);
  const fminVal = parseFloat((document.getElementById("ad-fmin") || {}).value);
  const fmaxVal = parseFloat((document.getElementById("ad-fmax") || {}).value);
  const fxoRaw  = (document.getElementById("ad-fxo") || {}).value;
  const fxoVal  = (fxoRaw && fxoRaw.trim() !== "") ? parseFloat(fxoRaw) : null;

  const payload = {
    jitter_seconds_target: parseFloat(document.getElementById("ad-jit").value),
    max_spur_dbc_target:   parseFloat(document.getElementById("ad-spur").value),
    f_carrier_tolerance:   parseFloat(document.getElementById("ad-tol").value),
    max_switching_time_s_target:
      parseFloat(document.getElementById("ad-switch").value),
    top_k:                 parseInt(document.getElementById("ad-topk").value, 10),
    diversity:             (document.getElementById("ad-diversity") || {}).value || "archetype",
    mode:                  mode,
    n_steps:               nSteps,
    search_budget:         (document.getElementById("ad-budget") || {}).value || "quick",
    use_real_parts:        useRealParts,
    objective_profile:     (document.getElementById("ad-objective") || {}).value || "balanced",
    fast_cache:            !!((document.getElementById("ad-fast-cache") || {}).checked),
    force_refresh:         !!((document.getElementById("ad-force-refresh") || {}).checked),
  };

  // M14.14: range vs point mode.  ALWAYS send f_carrier_hz (so the user's
  // Carrier-centre input is the authoritative value, even in range mode),
  // and additionally send f_carrier_min/max in range mode.  Backend
  // validates that centre lies inside [min, max] and rejects the request
  // with a 400 if not -- which surfaces the inconsistency to the user
  // instead of silently using the band centre.
  payload.f_carrier_hz = fcVal;
  if (fcMode === "range") {
    if (!isFinite(fminVal) || !isFinite(fmaxVal)
        || fminVal <= 0 || fmaxVal <= fminVal) {
      status.className = "ad-status bad";
      status.textContent = "Range mode: f_min and f_max must satisfy 0 < f_min < f_max.";
      runBtn.disabled = false;
      cancelBtn.hidden = true;
      progress.hidden = true;
      return;
    }
    if (!isFinite(fcVal) || fcVal < fminVal || fcVal > fmaxVal) {
      status.className = "ad-status bad";
      status.textContent =
        `Range mode: Carrier centre (${fcVal}) must lie inside `
        + `[${fminVal}, ${fmaxVal}].  Either retype Carrier centre, or `
        + `adjust f_min / f_max to enclose it.`;
      runBtn.disabled = false;
      cancelBtn.hidden = true;
      progress.hidden = true;
      return;
    }
    payload.f_carrier_min_hz = fminVal;
    payload.f_carrier_max_hz = fmaxVal;
  }
  if (fxoVal != null && isFinite(fxoVal) && fxoVal > 0) {
    payload.f_xo_hz = fxoVal;
  }

  // M14.10: estimate progress from the event stream so the bar can
  // advance smoothly even though the backend doesn't know exact %.
  // For stage_hybrid: progress ≈ (seeds trained + scored count slack) / total.
  // For other modes: linear estimate based on phase counts.
  const estimateProgress = (events, mode) => {
    if (!events || !events.length) return 0;
    let trained = 0, scored = 0, submodeDone = 0;
    let nSeeds = 4, nSamplesPerSeed = 6, nSubmodes = 5;
    for (const e of events) {
      if (e.phase === "stage_hybrid_started" || e.phase === "open_dag_started") {
        nSeeds = e.n_seeds || nSeeds;
        nSamplesPerSeed = e.n_samples_per_seed || nSamplesPerSeed;
      }
      if (e.phase === "trained_seed") trained++;
      if (e.phase === "scored") scored++;
      if (e.phase === "submode_done") submodeDone++;
      if (e.phase === "search_complete") return 1.0;
    }
    if (mode === "auto") {
      return Math.min(0.97, submodeDone / nSubmodes);
    }
    if (mode === "stage_hybrid" || mode === "open_dag") {
      const trainShare  = 0.65 * (trained / nSeeds);
      const scoreShare  = 0.30 * Math.min(1, scored / (nSeeds * (1 + nSamplesPerSeed)));
      return Math.min(0.97, trainShare + scoreShare);
    }
    // Templated / macro / cell: rough indicator from
    // training_seed / scored counts.
    if (trained > 0 || scored > 0) {
      return Math.min(0.97, (trained * 0.6 + scored * 0.05));
    }
    return 0.05;
  };

  const formatEvent = (e) => {
    const ts = (e.t_s != null) ? `${e.t_s.toFixed(1)}s` : "";
    const phase = e.phase || "?";
    let msg = phase;
    if (phase === "search_started")
      msg = `start mode=${e.mode} budget=${e.search_budget || "normal"} fc=${(e.f_target_hz/1e6).toFixed(1)}MHz n_steps=${e.n_steps}`;
    else if (phase === "stage_hybrid_started")
      msg = `stage_hybrid: ${e.n_seeds} seeds × ${e.n_samples_per_seed + 1} samples × ${e.n_steps} steps on ${e.device || "?"}`;
    else if (phase === "open_dag_started")
      msg = `open_dag: ${e.n_seeds} seeds × ${e.n_samples_per_seed + 1} samples × ${e.n_steps} steps${e.use_real_parts ? " [real]" : ""}`;
    else if (phase === "training_seed")
      msg = `training seed ${e.seed_idx}/${e.of_seeds} (seed=${e.seed})…`;
    else if (phase === "training_seed_cached")
      msg = `⚡ seed ${e.seed_idx}/${e.of_seeds} hot-start: ${e.n_exports} cached exports (train skipped)`;
    else if (phase === "trained_seed")
      msg = `seed ${e.seed_idx}/${e.of_seeds} done loss=${e.final_loss.toFixed(3)} novelty=${e.novelty}`;
    else if (phase === "fast_cache_summary")
      msg = `fast cache: ${e.hits} hit(s), ${e.misses} miss(es)`;
    else if (phase === "neighbor_replay_started")
      msg = `⚡ borrowing library entries from ${(e.donor_f_carrier_hz/1e9).toFixed(3)} GHz (Δ ${e.delta_mhz.toFixed(1)} MHz)`;
    else if (phase === "neighbor_gate")
      msg = e.gate_passed
        ? `neighbor gate PASSED: ${e.n_replayed} borrowed candidates scored live`
        : `neighbor gate failed -> falling back to full search`;
    else if (phase === "phase_timings")
      msg = `timings: train=${(e.train_s || 0).toFixed(0)}s build=${(e.supernet_build_s || 0).toFixed(0)}s inject=${(e.initial_injection_s || 0).toFixed(0)}s evolve=${(e.evolution_construct_s || 0).toFixed(0)}s eval=${(e.hard_eval_s || 0).toFixed(0)}s`;
    else if (phase === "scored")
      msg = `scored #${e.n_scored} this=${e.this_score.toFixed(3)} best=${e.best_score.toFixed(3)} (${e.source})`;
    else if (phase === "submode_started")
      msg = `▶ submode: ${e.submode}`;
    else if (phase === "submode_done")
      msg = `✓ ${e.submode}: ${e.n_scored} scored`;
    else if (phase === "scoring_complete")
      msg = `scoring done: ${e.n_evaluated} candidates`;
    else if (phase === "search_complete")
      msg = `complete: ${e.elapsed_s.toFixed(1)}s, top=${e.n_top}, pareto=${e.n_pareto}, best=${e.best_score && e.best_score.toFixed(3)}`;
    else if (phase === "evolution_started")
      msg = `▶ evolution: ${e.generations} generation(s) × top-${e.parents_per_generation} parents`;
    else if (phase === "evolution_generation")
      msg = `evolution gen ${e.generation}: ${e.children_scored} children scored, best=${e.best_score && e.best_score.toFixed(3)}`;
    else if (phase === "evolution_fine_tune")
      msg = `evolution fine-tune: ${e.children_scored} refinements scored, best=${e.best_score && e.best_score.toFixed(3)}`;
    else if (phase === "topk_dumped")
      msg = `top-K saved: ${e.n_files} JSON file(s) → ${e.run_dir}`;
    else if (phase === "topk_dump_failed")
      msg = `top-K dump FAILED: ${e.error_msg}`;
    else if (phase === "error")
      msg = `ERROR: ${e.error_msg}`;
    return { ts, phase, msg };
  };

  // Track current job so cancelBtn can hit the cancel endpoint.
  let currentJobId = null;
  cancelBtn.onclick = async () => {
    if (!currentJobId) return;
    try { await api("POST", `/api/optimize/cancel/${currentJobId}`); } catch (_) {}
  };

  let result;
  let result_meta = null;
  try {
    const t0 = performance.now();
    // Submit asynchronously; poll for events + final result.
    const sub = await api("POST", "/api/optimize/start", payload);
    currentJobId = sub.job_id;
    let lastSeen = 0;
    let finalEvents = [];
    while (true) {
      const s = await api(
        "GET", `/api/optimize/status/${currentJobId}?since=${lastSeen}`,
      );
      // Append newly-arrived events to the log.
      for (const e of s.events || []) {
        const fe = formatEvent(e);
        const line = document.createElement("span");
        line.className = `log-line phase-${fe.phase}`;
        line.innerHTML = `<span class="ts">[${fe.ts}]</span>${escapeXml(fe.msg)}`;
        pLog.appendChild(line);
        if (fe.phase === "stage_hybrid_started" || fe.phase === "open_dag_started"
            || fe.phase === "training_seed"
            || fe.phase === "submode_started" || fe.phase === "search_started") {
          pStage.textContent = fe.msg;
        }
      }
      pLog.scrollTop = pLog.scrollHeight;
      lastSeen = s.events_total;
      // Estimate progress from events seen so far.
      // (we keep a running buffer in finalEvents for the estimator)
      if (s.events && s.events.length) {
        finalEvents = finalEvents.concat(s.events);
      }
      const pct = estimateProgress(finalEvents, mode);
      pFill.style.width = `${(pct * 100).toFixed(1)}%`;
      if (s.status === "done") {
        pFill.style.width = "100%";
        result = s.result;
        result_meta = { elapsed_s: s.elapsed_s };
        break;
      }
      if (s.status === "error") {
        throw new Error(s.error || "search failed");
      }
      if (s.status === "cancelled") {
        throw new Error("search cancelled");
      }
      await new Promise((r) => setTimeout(r, 600));
    }
    const dt = (result_meta ? result_meta.elapsed_s : (performance.now() - t0) / 1000).toFixed(2);
    status.className = "ad-status good";
    let msg = `Done in ${dt}s [${result.mode}] - ` +
              `evaluated ${result.n_evaluated}, ` +
              `Pareto ${result.n_pareto}, top ${result.top.length}.`;
    const logs = result.mode_logs || {};
    if (logs.winner) msg += ` Macro winner: ${logs.winner}.`;
    if (logs.summary && logs.summary.mult_n) {
      msg += ` Cell pick: N=${logs.summary.mult_n}, ` +
             `proc=[${logs.summary.proc_0},${logs.summary.proc_1},${logs.summary.proc_2}].`;
    }
    if (logs.unique_topos && logs.unique_topos.length) {
      msg += ` Open-DAG novel topos: ${logs.unique_topos.length} (${logs.unique_topos.slice(0,3).join(" | ")}${logs.unique_topos.length>3?" | ...":""}).`;
    }
    if (logs.open_dag && logs.open_dag.unique_topos) {
      msg += ` Open-DAG (in auto): ${logs.open_dag.unique_topos.length} topos.`;
    }
    if (logs.stage_hybrid && logs.stage_hybrid.unique_topos) {
      msg += ` Stage-Hybrid (in auto): ${logs.stage_hybrid.unique_topos.length} topos.`;
    }
    if (mode === "stage_hybrid" && logs.unique_topos) {
      msg += ` Stage-Hybrid topos: ${logs.unique_topos.length}` +
             (typeof logs.scored_graphs === "number"
                ? ` (${logs.scored_graphs} scored, ${logs.unique_signatures || "?"} unique sigs)` : "") +
             `.`;
    }
    const shLogs = logs.stage_hybrid || logs;
    if (typeof shLogs.closed_loop_mixer_scored === "number") {
      msg += ` Closed-loop mixer scored: ${shLogs.closed_loop_mixer_scored}`;
      const parts = [];
      if (typeof shLogs.closed_loop_mixer_vco_lo_scored === "number") {
        parts.push(`${shLogs.closed_loop_mixer_vco_lo_scored} locked-VCO LO`);
      }
      if (typeof shLogs.closed_loop_mixer_pll_mult_lo_scored === "number") {
        parts.push(`${shLogs.closed_loop_mixer_pll_mult_lo_scored} PLL+mult LO`);
      }
      if (typeof shLogs.closed_loop_mixer_xo_comb_lo_scored === "number") {
        parts.push(`${shLogs.closed_loop_mixer_xo_comb_lo_scored} XO-comb LO`);
      }
      if (parts.length) msg += ` (${parts.join(", ")})`;
      msg += `.`;
    }
    if (typeof shLogs.discrete_pll_scored === "number" && shLogs.discrete_pll_scored > 0) {
      msg += ` Discrete PLL (real VCO+PFD) scored: ${shLogs.discrete_pll_scored}.`;
    }
    if (typeof shLogs.xo_comb_direct_scored === "number" && shLogs.xo_comb_direct_scored > 0) {
      msg += ` XO-comb direct-multiply scored: ${shLogs.xo_comb_direct_scored}.`;
    }
    if (typeof shLogs.comb_dds_offset_scored === "number" && shLogs.comb_dds_offset_scored > 0) {
      msg += ` Comb+DDS offset-loop scored: ${shLogs.comb_dds_offset_scored}.`;
    }
    if (typeof shLogs.composed_scored === "number" && shLogs.composed_scored > 0) {
      msg += ` Cross-family composed (nested-loop / post-mult) scored: ${shLogs.composed_scored}.`;
    }
    if (typeof shLogs.coherent_array_scored === "number" && shLogs.coherent_array_scored > 0) {
      msg += ` Coherent combining arrays (uncorrelated-noise -10logK) scored: ${shLogs.coherent_array_scored}.`;
    }
    if (typeof shLogs.high_pfd_ref_scored === "number" && shLogs.high_pfd_ref_scored > 0) {
      msg += ` High-PFD multiplied-reference PLLs scored: ${shLogs.high_pfd_ref_scored}.`;
    }
    if (typeof shLogs.evolved_scored === "number" && shLogs.evolved_scored > 0) {
      msg += ` Evolutionary refinement children scored: ${shLogs.evolved_scored}.`;
    }
    if ((mode === "open_dag" || mode === "auto") && logs.scored_graphs) {
      msg += ` Scored ${logs.scored_graphs} graphs (${logs.unique_signatures || "?"} unique sigs).`;
    }
    // M14.7-fix: report how many top-K candidates contain emergent
    // mixer-in-loop / dds-in-loop motifs so the user can see at a
    // glance whether the search surfaced novel topologies.
    let nMixInLoop = 0, nDdsInLoop = 0, nAnyLoop = 0;
    for (const t of result.top) {
      const recipes = ((t.graph && t.graph.nodes) || [])
        .filter((n) => n.type === "LoopMotif")
        .map((n) => (n.params && n.params.recipe) || "");
      if (recipes.length) nAnyLoop++;
      if (recipes.some((r) => r.includes("mix:lo"))) nMixInLoop++;
      if (recipes.some((r) => r.includes("ddsdiv"))) nDdsInLoop++;
    }
    msg += ` Emergent: ${nMixInLoop} mix-in-loop, ${nDdsInLoop} dds-in-loop, ${nAnyLoop} any-loop.`;
    if (ignoredRealParts) {
      msg += ` (Note: 'Use real parts' is honoured in stage_hybrid / open_dag / auto; ${mode} ignored it.)`;
    } else if (useRealParts) {
      const totalReal = result.top.reduce(
        (acc, t) => acc + (t.real_parts_count || 0), 0);
      msg += ` Real parts in top-${result.top.length}: ${totalReal}.`;
    }
    // M14.13: surface the auto-dump path so the user can grep / open
    // the JSON files without hunting through the server log.
    if (result.dump && result.dump.run_dir) {
      const nf = (result.dump.files || []).length;
      msg += ` Saved ${nf} JSON file(s) → ${result.dump.run_dir}.`;
    }
    // M14.13-fix-redux: when the search failed to land any candidate
    // inside the carrier-tolerance band, the backend now returns a
    // SHORT top-K (1 closest-attempt fallback) and flags it via
    // ``mode_logs.fallback_used``.  Make this very visible so the user
    // doesn't mistake the closest-attempt for a valid solution.
    const ml = (result.mode_logs) || {};
    if (ml.diversity_mode === "family" && ml.n_architecture_families_in_top) {
      msg += ` ${ml.n_architecture_families_in_top} architecture famil${ml.n_architecture_families_in_top > 1 ? "ies" : "y"} in top-K.`;
    }
    if (ml.fallback_used) {
      const off = (ml.fallback_best_mismatch_frac || 0) * 100;
      const dropped = ml.n_dropped_carrier || 0;
      const tolPct = (payload.f_carrier_tolerance || 0.05) * 100;
      msg += ` ⚠ NO candidate met the ±${tolPct.toFixed(1)}% tolerance; showing the closest attempt (${off.toFixed(1)}% off). ${dropped} off-band candidate(s) dropped.`;
      status.className = "ad-status warn";
    } else if (ml.n_dropped_carrier) {
      msg += ` (${ml.n_dropped_carrier} off-band candidate(s) dropped.)`;
    }
    status.textContent = msg;
  } catch (err) {
    status.className = "ad-status bad";
    status.textContent = String(err);
    runBtn.disabled = false;
    cancelBtn.hidden = true;
    return;
  } finally {
    runBtn.disabled = false;
    cancelBtn.hidden = true;
  }

  state.adCompare.candidates = result.top.slice();
  state.adCompare.selected = new Set();
  state.adCompare.spec = result.spec || payload;
  document.getElementById("ad-compare-panel").hidden = true;

  for (let i = 0; i < result.top.length; i++) {
    const t = result.top[i];
    cards.appendChild(makeCandidateCard(i, t, payload));
  }
}

function _architectureFamilyLabel(cand) {
  const kn = cand.key_knobs || {};
  if (kn.architecture_family) return String(kn.architecture_family);
  if (kn.family) return String(kn.family);
  if (kn.heterodyne) return String(kn.heterodyne);
  const template = cand.graph && cand.graph.meta && cand.graph.meta.template;
  return template ? String(template) : "unknown";
}

function syncAdCompareCheckboxes() {
  document.querySelectorAll(".ad-compare-cb").forEach((cb) => {
    const idx = parseInt(cb.dataset.idx, 10);
    cb.checked = state.adCompare.selected.has(idx);
  });
}

function updateAdPnCompare() {
  const panel = document.getElementById("ad-compare-panel");
  const countEl = document.getElementById("ad-compare-count");
  const selected = [...state.adCompare.selected].sort((a, b) => a - b);
  if (!selected.length) {
    panel.hidden = true;
    Plotly.purge("ad-pn-compare-plot");
    return;
  }
  panel.hidden = false;
  countEl.textContent = `${selected.length} selected`;

  const spec = state.adCompare.spec || {};
  const jitterBand = spec.jitter_band_hz || [12000, 20000000];
  const traces = [];
  for (let si = 0; si < selected.length; si++) {
    const idx = selected[si];
    const cand = state.adCompare.candidates[idx];
    const pn = cand && cand.phase_noise;
    if (!pn || !pn.offsets_hz || !pn.L_dbc_hz) continue;
    const jitPs = (cand.jitter_seconds || 0) * 1e12;
    traces.push({
      x: pn.offsets_hz,
      y: pn.L_dbc_hz,
      mode: "lines",
      line: { color: PN_COMPARE_COLORS[si % PN_COMPARE_COLORS.length], width: 2 },
      name: `#${idx + 1} ${_architectureFamilyLabel(cand)} (${jitPs.toFixed(1)} fs)`,
    });
  }
  if (!traces.length) {
    countEl.textContent = `${selected.length} selected (no PN curves)`;
    Plotly.purge("ad-pn-compare-plot");
    return;
  }
  drawPNMulti(traces, "ad-pn-compare-plot", {
    legend: true,
    jitterBandHz: jitterBand,
    title: "Integrated band shaded (12 kHz – 20 MHz default)",
  });
}

// ---------------------------------------------------------------- M14.9: score radar
//
// Each candidate gets a small SVG radar over the 6 spec axes
// (jitter / spur / carrier / switching / cost / mask).  Each axis
// reports a *normalised slack* in [0, 1]:
//   - 0 = on-or-better than the user's target  (rendered at the centre)
//   - 1 = clamp at "10× over target" or worst-known of this batch
// So a small filled polygon ⇒ all axes meet spec; a fat polygon ⇒
// one or more axes are violated.  Saved as SVG so it stays crisp at
// any zoom, and the polygon fill colour grades green→amber→red by
// the worst axis so you can scan the panel for trouble cards in one
// glance.
function _radarAxes(cand, spec) {
  // Convert each metric into a [0, 1] "slack" where 0 = at-target,
  // 1 = 10× worse (clamped). Lower = better in every axis.
  const jit = Math.max(0,
    (cand.jitter_seconds / Math.max(spec.jitter_seconds_target, 1e-18)) - 1);
  const spurDelta = Math.max(0,
    cand.max_spur_dbc - spec.max_spur_dbc_target);  // dB above ceiling
  const car = Math.max(0,
    (cand.carrier_mismatch || 0) /
    Math.max(spec.f_carrier_tolerance || 0.05, 1e-3) - 1);
  const swT = (typeof cand.switching_time_s === "number")
    ? cand.switching_time_s : 0;
  const sw  = Math.max(0,
    swT / Math.max(spec.max_switching_time_s_target || 1e-3, 1e-12) - 1);
  // Cost & mask don't have explicit user targets; normalise against
  // soft anchors (10 nodes ≈ "complex" graph; 10 dB mask violation
  // ≈ "bad") so they reach 1.0 at clearly-worst values.
  const cost = Math.min(1.0, (cand.cost_index || 0) / 10);
  const maskV = (typeof cand.mask_violation_db === "number")
    ? cand.mask_violation_db : 0;
  const mask = Math.min(1.0, Math.max(0, maskV) / 10);
  // Final clamp + "slack→[0,1]" log-ish squashing so a 100× miss
  // doesn't blow off the chart.
  const squash = (v) => (v <= 0 ? 0 : Math.min(1.0, Math.log10(1 + v) / Math.log10(11)));
  return [
    { id: "jitter",    label: "jit",    raw: jit,       v: squash(jit),
      detail: `${(cand.jitter_seconds * 1e12).toFixed(2)} ps  vs target ${(spec.jitter_seconds_target * 1e12).toFixed(2)} ps` },
    { id: "spur",      label: "spur",   raw: spurDelta / 10, v: Math.min(1.0, spurDelta / 30),
      detail: `${cand.max_spur_dbc.toFixed(1)} dBc  vs ceiling ${spec.max_spur_dbc_target.toFixed(0)} dBc` },
    { id: "carrier",   label: "f_c",    raw: car,       v: squash(car),
      detail: `off by ${((cand.carrier_mismatch || 0) * 100).toFixed(2)}%  vs ±${((spec.f_carrier_tolerance || 0.05) * 100).toFixed(1)}%` },
    { id: "switch",    label: "t_sw",   raw: sw,        v: squash(sw),
      detail: `${(swT * 1e6).toFixed(2)} µs  vs target ${((spec.max_switching_time_s_target || 1e-3) * 1e6).toFixed(0)} µs` },
    { id: "cost",      label: "cost",   raw: cost,      v: cost,
      detail: `${cand.cost_index} nodes  (anchor 10)` },
    { id: "mask",      label: "mask",   raw: mask,      v: mask,
      detail: `${(maskV).toFixed(1)} dB worst PN-mask violation` },
  ];
}

function _radarColor(maxSlack) {
  // 0   → green  (#48d597)
  // 0.4 → amber  (#ffb547)
  // 0.8 → red    (#f86464)
  if (maxSlack < 0.05) return "#48d597";
  if (maxSlack < 0.4)  return "#88e6c0";
  if (maxSlack < 0.7)  return "#ffb547";
  return "#f86464";
}

function _renderScoreRadar(cand, spec) {
  const axes = _radarAxes(cand, spec);
  const N = axes.length;
  const size = 96;
  const cx = size / 2, cy = size / 2;
  const rMax = size / 2 - 12;
  const angle = (i) => (-Math.PI / 2) + (2 * Math.PI * i / N);
  const point = (i, r) => {
    const a = angle(i);
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };
  // Concentric grid rings at 25 / 50 / 75 / 100 % of rMax.
  const rings = [0.25, 0.5, 0.75, 1.0].map((t) => {
    const pts = axes.map((_, i) => point(i, rMax * t).join(",")).join(" ");
    return `<polygon class="radar-ring" points="${pts}"></polygon>`;
  }).join("");
  // Axis spokes + labels.
  const spokes = axes.map((ax, i) => {
    const [x2, y2] = point(i, rMax);
    const [lx, ly] = point(i, rMax + 8);
    return `<line class="radar-spoke" x1="${cx}" y1="${cy}" x2="${x2}" y2="${y2}"></line>` +
           `<text class="radar-label" x="${lx}" y="${ly}" text-anchor="middle" dominant-baseline="middle">${ax.label}</text>`;
  }).join("");
  // The candidate's actual polygon.
  const polyPts = axes.map((ax, i) => point(i, rMax * ax.v).join(",")).join(" ");
  const dotMarks = axes.map((ax, i) => {
    const [px, py] = point(i, rMax * ax.v);
    return `<circle class="radar-dot" cx="${px}" cy="${py}" r="2"><title>${escapeXml(ax.id)}: ${escapeXml(ax.detail)}</title></circle>`;
  }).join("");
  const maxSlack = axes.reduce((m, a) => Math.max(m, a.v), 0);
  const fill = _radarColor(maxSlack);
  return `
    <svg class="score-radar" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
      ${rings}
      ${spokes}
      <polygon class="radar-poly" points="${polyPts}"
               fill="${fill}" fill-opacity="0.35" stroke="${fill}" stroke-width="1.5"></polygon>
      ${dotMarks}
    </svg>
  `;
}

function makeCandidateCard(idx, cand, spec) {
  const rank = idx + 1;
  const div = document.createElement("div");
  div.className = `ad-card fam-${cand.family}`;
  div.dataset.compareIdx = String(idx);
  const jit_ps = cand.jitter_seconds * 1e12;
  const jit_target_ps = spec.jitter_seconds_target * 1e12;
  const jitClass = (jit_ps <= jit_target_ps) ? "good"
                 : (jit_ps <= jit_target_ps * 2) ? "warn" : "bad";
  const spurClass = (cand.max_spur_dbc <= spec.max_spur_dbc_target) ? "good"
                  : (cand.max_spur_dbc <= spec.max_spur_dbc_target + 10) ? "warn" : "bad";
  const carOff = cand.carrier_mismatch * 100;
  const carClass = (carOff <= 1) ? "good" : (carOff <= 5) ? "warn" : "bad";
  const swT_us = (typeof cand.switching_time_s === "number")
    ? cand.switching_time_s * 1e6 : 0;
  const swTarget_us =
    (spec.max_switching_time_s_target || 1e-3) * 1e6;
  const swClass = (swT_us <= swTarget_us) ? "good"
                : (swT_us <= swTarget_us * 2) ? "warn" : "bad";

  // M14.3: collect real-component info from the candidate's graph.
  const realParts = (cand.graph && cand.graph.nodes ? cand.graph.nodes : [])
    .filter(isRealPartNode)
    .map((n) => n.params._part_number);
  const nReal = (typeof cand.real_parts_count === "number")
    ? cand.real_parts_count : realParts.length;
  const bomUsd  = (typeof cand.bom_cost_usd   === "number") ? cand.bom_cost_usd   : 0;
  const powerMw = (typeof cand.total_power_mw === "number") ? cand.total_power_mw : 0;

  // M14.7-fix: surface the structural archetype of each candidate so
  // emergent topologies (LoopMotif with mix:lo / ddsdiv / mult feedback)
  // are visible without having to click into the graph view.
  const nodes = (cand.graph && cand.graph.nodes) ? cand.graph.nodes : [];
  const loopRecipes = nodes
    .filter((n) => n.type === "LoopMotif")
    .map((n) => (n.params && n.params.recipe) || "");
  const hasMixInLoop = loopRecipes.some((r) => r.includes("mix:lo"));
  const hasDdsInLoop = loopRecipes.some((r) => r.includes("ddsdiv"));
  const hasPllMacro = nodes.some((n) =>
    n.type === "ClosedLoopPLL" || n.type === "OffsetLoopPLL");
  const nDDS = nodes.filter((n) => n.type === "DDS").length;
  const nMult = nodes.filter((n) => n.type === "FrequencyMultiplier").length;
  const nMixer = nodes.filter((n) => n.type === "Mixer").length;
  const topoBadges = [];
  if (hasMixInLoop) topoBadges.push(
    `<span class="topo-chip mix-in-loop" title="LoopMotif with mixer in feedback (offset / translation PLL)">mix-in-loop</span>`);
  if (hasDdsInLoop) topoBadges.push(
    `<span class="topo-chip dds-in-loop" title="LoopMotif with DDS-as-fractional-divider in feedback">dds-in-loop</span>`);
  if (loopRecipes.length && !hasMixInLoop && !hasDdsInLoop) topoBadges.push(
    `<span class="topo-chip pll" title="Classic ${loopRecipes[0] || 'div:N'} PLL loop">pll</span>`);
  if (hasPllMacro && !loopRecipes.length) topoBadges.push(
    `<span class="topo-chip pll" title="Hand-authored PLL macro">pll-macro</span>`);
  if (nMixer > 0 && !hasMixInLoop) topoBadges.push(
    `<span class="topo-chip mixer" title="Stand-alone mixer (heterodyne)">mixer</span>`);
  if (nDDS > 0) topoBadges.push(
    `<span class="topo-chip dds" title="${nDDS} DDS stage${nDDS > 1 ? 's' : ''}">${nDDS}xDDS</span>`);
  if (nMult > 0) topoBadges.push(
    `<span class="topo-chip mult" title="${nMult} multiplier stage${nMult > 1 ? 's' : ''}">${nMult}xMULT</span>`);
  loopRecipes.forEach((r) => {
    if (r) topoBadges.push(
      `<span class="topo-chip recipe" title="LoopMotif feedback recipe">${escapeXml(r)}</span>`);
  });
  const archFamily = _architectureFamilyLabel(cand);
  const topoRow = topoBadges.length
    ? `<div class="topo-row">${topoBadges.join("")}</div>`
    : "";

  div.innerHTML = `
    <div class="rank">${rank}</div>
    <div>
      <div class="name">${escapeXml(cand.name)}</div>
      <div class="fam">${escapeXml(cand.family)} &middot;
        score ${cand.composite_score.toFixed(3)} &middot;
        ${cand.graph.nodes.length} nodes</div>
      <div class="arch-family" title="Architecture family bucket">${escapeXml(archFamily)}</div>
      ${topoRow}
    </div>
    <div class="compare-cell">
      <label title="Overlay this candidate's phase-noise curve">
        <input type="checkbox" class="ad-compare-cb" data-idx="${idx}" />
        Compare
      </label>
    </div>
    <div class="radar-cell" title="Score breakdown — small polygon = all axes meet spec; bulges = where the candidate misses target">
      ${_renderScoreRadar(cand, spec)}
    </div>
    <div class="metrics">
      <div class="m"><span class="lbl">jitter</span>
        <span class="val ${jitClass}">${jit_ps.toFixed(2)} ps</span></div>
      <div class="m"><span class="lbl">spur</span>
        <span class="val ${spurClass}">${cand.max_spur_dbc.toFixed(0)} dBc</span></div>
      <div class="m"><span class="lbl">carrier</span>
        <span class="val ${carClass}">${formatValue(cand.f_carrier_actual)}Hz</span></div>
      <div class="m"><span class="lbl">t<sub>sw</sub></span>
        <span class="val ${swClass}">${swT_us < 1 ? swT_us.toFixed(2) : swT_us.toFixed(0)} µs</span></div>
    </div>
    ${nReal > 0 ? `
      <div class="bom-row" title="Real catalogue parts in this candidate (M14)">
        <span class="bom-chip">${nReal} real part${nReal > 1 ? "s" : ""}</span>
        <span class="bom-chip">$${bomUsd.toFixed(2)} BOM</span>
        <span class="bom-chip">${powerMw.toFixed(0)} mW</span>
        ${realParts.slice(0, 4).map((p) =>
          `<span class="bom-chip muted">${escapeXml(p)}</span>`).join("")}
        ${realParts.length > 4 ? `<span class="bom-chip muted">+${realParts.length - 4}</span>` : ""}
      </div>` : ""}
  `;
  div.title = "Click to load this architecture into the canvas";
  const compareCb = div.querySelector(".ad-compare-cb");
  compareCb.addEventListener("click", (e) => {
    e.stopPropagation();
    if (compareCb.checked) state.adCompare.selected.add(idx);
    else state.adCompare.selected.delete(idx);
    updateAdPnCompare();
  });
  compareCb.addEventListener("mousedown", (e) => e.stopPropagation());
  div.addEventListener("click", () => {
    state.graph = cand.graph;
    state.selectedId = null;
    state.selectedEdgeIdx = null;
    closeAutoDesign();
    renderCanvas();
    renderProps();
    document.getElementById("json-view").textContent =
      JSON.stringify(state.graph, null, 2);
    flash(`Loaded ${cand.name} (${cand.family})`, "good");
    if (cand.phase_noise && cand.phase_noise.offsets_hz) {
      drawPN(cand.phase_noise.offsets_hz, cand.phase_noise.L_dbc_hz);
    }
    if (cand.metrics) drawMetrics(cand.metrics);
    switchTab("pn");
  });
  return div;
}

init().catch((err) => {
  console.error(err);
  flash(String(err), "bad");
});
