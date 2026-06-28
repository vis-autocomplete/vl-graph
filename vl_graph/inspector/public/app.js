const state = {
  data: null,
  topN: 120,
  showLabels: true,
  minEdgeOpacity: 0.08,
  initialized: false,
  renderNodes: [],
  hoveredNodeId: null,
  selectedNodeIds: new Set(),
  selectionHighlightCount: 18,
  selectionContext: null,
  isLoading: false,
  loadRequestSeq: 0,
  lastRefreshAt: null,
};

const elements = {
  graphCard: document.getElementById("graphCard"),
  canvas: document.getElementById("graphCanvas"),
  tooltip: document.getElementById("hoverTooltip"),
  topNInput: document.getElementById("topNInput"),
  labelToggle: document.getElementById("labelToggle"),
  opacityInput: document.getElementById("opacityInput"),
  refreshBtn: document.getElementById("refreshBtn"),
  clearSelectionBtn: document.getElementById("clearSelectionBtn"),
  statsText: document.getElementById("statsText"),
  metaText: document.getElementById("metaText"),
  runReportsValue: document.getElementById("runReportsValue"),
  runLlmValue: document.getElementById("runLlmValue"),
  runGraphSizeValue: document.getElementById("runGraphSizeValue"),
  runRangeValue: document.getElementById("runRangeValue"),
  runCoverageText: document.getElementById("runCoverageText"),
  resultRowsValue: document.getElementById("resultRowsValue"),
  resultChartsValue: document.getElementById("resultChartsValue"),
  resultSuccessValue: document.getElementById("resultSuccessValue"),
  resultCallsValue: document.getElementById("resultCallsValue"),
  resultCallsDistText: document.getElementById("resultCallsDistText"),
  resultRecentList: document.getElementById("resultRecentList"),
};

const ctx = elements.canvas.getContext("2d", { alpha: true, desynchronized: true });

function formatClock(dateObj) {
  if (!(dateObj instanceof Date)) {
    return "";
  }
  return dateObj.toLocaleTimeString([], { hour12: false });
}

function formatPct(value) {
  const clamped = clamp(Number(value || 0), 0, 1);
  return `${(clamped * 100).toFixed(1)}%`;
}

function topNodesByPrefix(data, prefix, limit = 3) {
  const nodes = Array.isArray(data?.nodes) ? data.nodes : [];
  return [...nodes]
    .filter((node) => String(node?.id || "").startsWith(prefix))
    .sort((a, b) => Number(b?.frequency || 0) - Number(a?.frequency || 0) || String(a.id).localeCompare(String(b.id)))
    .slice(0, Math.max(0, Number(limit || 0)))
    .map((node) => ({ id: String(node.id || ""), frequency: Number(node.frequency || 0) }));
}

function formatTopSummary(items, prefix) {
  if (!Array.isArray(items) || items.length === 0) {
    return "none";
  }
  return items
    .slice(0, 3)
    .map((item) => {
      const id = String(item?.id || "");
      const token = id.startsWith(prefix) ? id.slice(prefix.length) : id;
      return `${token} (${Number(item?.frequency || 0)})`;
    })
    .join(", ");
}

function updateRunSummary(data) {
  const meta = data?.meta || {};
  const runSummary = meta?.run_summary || {};
  const reportsUsed = Number(meta?.reports_used ?? 0);
  const reportsScanned = Number(meta?.reports_scanned ?? 0);
  const nodeCount = Array.isArray(data?.nodes) ? data.nodes.length : 0;
  const edgeCount = Array.isArray(data?.edges) ? data.edges.length : 0;

  const llmStatusCounts = runSummary?.llm_status_counts || {};
  const llmSuccessCount = Number(llmStatusCounts.success ?? 0);
  const llmSuccessRate =
    typeof runSummary?.llm_success_rate === "number"
      ? Number(runSummary.llm_success_rate)
      : reportsUsed > 0
        ? llmSuccessCount / reportsUsed
        : 0;

  const chartRange = runSummary?.chart_id_range || {};
  const rangeMin = chartRange?.index_min;
  const rangeMax = chartRange?.index_max;
  const rangeLabel =
    Number.isInteger(rangeMin) && Number.isInteger(rangeMax)
      ? `${rangeMin}-${rangeMax}`
      : chartRange?.first && chartRange?.last
        ? `${chartRange.first}..${chartRange.last}`
        : "-";

  const topDatasetTypes =
    Array.isArray(runSummary?.top_dataset_types) && runSummary.top_dataset_types.length > 0
      ? runSummary.top_dataset_types
      : topNodesByPrefix(data, "dataset.type.", 3);
  const topMarks =
    Array.isArray(runSummary?.top_marks) && runSummary.top_marks.length > 0
      ? runSummary.top_marks
      : topNodesByPrefix(data, "mark.add.", 3);

  const llmCallsTotal = Number(runSummary?.llm_calls_total ?? 0);
  const llmCallsReported = Number(runSummary?.llm_calls_reported ?? 0);
  const sampleHint =
    reportsUsed > 0 && reportsUsed === reportsScanned
      ? `Coverage is complete (${reportsUsed}/${reportsScanned}).`
      : `Loaded ${reportsUsed}/${reportsScanned} reports.`;
  const coverageText =
    `${sampleHint} ` +
    `Top dataset types: ${formatTopSummary(topDatasetTypes, "dataset.type.")}. ` +
    `Top marks: ${formatTopSummary(topMarks, "mark.add.")}. ` +
    `LLM status success: ${llmSuccessCount}/${reportsUsed}` +
    (llmCallsReported > 0 ? `, total calls: ${llmCallsTotal}` : "");

  if (elements.runReportsValue) {
    elements.runReportsValue.textContent = `${reportsUsed}/${reportsScanned}`;
  }
  if (elements.runLlmValue) {
    elements.runLlmValue.textContent = formatPct(llmSuccessRate);
  }
  if (elements.runGraphSizeValue) {
    elements.runGraphSizeValue.textContent = `${nodeCount}N / ${edgeCount}E`;
  }
  if (elements.runRangeValue) {
    elements.runRangeValue.textContent = rangeLabel;
  }
  if (elements.runCoverageText) {
    elements.runCoverageText.textContent = coverageText;
  }
}

function resetRunSummary(errorMessage) {
  if (elements.runReportsValue) {
    elements.runReportsValue.textContent = "-";
  }
  if (elements.runLlmValue) {
    elements.runLlmValue.textContent = "-";
  }
  if (elements.runGraphSizeValue) {
    elements.runGraphSizeValue.textContent = "-";
  }
  if (elements.runRangeValue) {
    elements.runRangeValue.textContent = "-";
  }
  if (elements.runCoverageText) {
    elements.runCoverageText.textContent = errorMessage || "Run summary unavailable.";
  }
}

function formatIsoTime(timestamp) {
  if (!timestamp || typeof timestamp !== "string") {
    return "-";
  }
  const dateObj = new Date(timestamp);
  if (Number.isNaN(dateObj.getTime())) {
    return timestamp;
  }
  return dateObj.toLocaleString();
}

function formatCallsDistribution(histogram) {
  if (!histogram || typeof histogram !== "object") {
    return "No call distribution available.";
  }
  const entries = Object.entries(histogram)
    .map(([calls, freq]) => [Number(calls), Number(freq)])
    .filter(([calls, freq]) => Number.isFinite(calls) && Number.isFinite(freq) && freq > 0)
    .sort((a, b) => a[0] - b[0]);
  if (entries.length === 0) {
    return "No call distribution available.";
  }
  return entries.map(([calls, freq]) => `${calls} call(s): ${freq}`).join(" | ");
}

function resetResultsSummary(errorMessage) {
  if (elements.resultRowsValue) {
    elements.resultRowsValue.textContent = "-";
  }
  if (elements.resultChartsValue) {
    elements.resultChartsValue.textContent = "-";
  }
  if (elements.resultSuccessValue) {
    elements.resultSuccessValue.textContent = "-";
  }
  if (elements.resultCallsValue) {
    elements.resultCallsValue.textContent = "-";
  }
  if (elements.resultCallsDistText) {
    elements.resultCallsDistText.textContent = errorMessage || "Results summary unavailable.";
  }
  if (elements.resultRecentList) {
    elements.resultRecentList.innerHTML = "";
    const item = document.createElement("li");
    item.className = "result-recent-item muted";
    item.textContent = errorMessage || "No recent results available.";
    elements.resultRecentList.appendChild(item);
  }
}

function updateResultsSummary(payload) {
  if (!payload || typeof payload !== "object") {
    resetResultsSummary("Invalid results payload.");
    return;
  }

  const rowCount = Number(payload.row_count ?? 0);
  const chartCount = Number(payload.chart_count ?? 0);
  const successRate = Number(payload.llm_success_rate ?? 0);
  const avgCalls = Number(payload.llm_calls_average ?? 0);
  const callsDist = formatCallsDistribution(payload.llm_calls_histogram);

  if (elements.resultRowsValue) {
    elements.resultRowsValue.textContent = String(rowCount);
  }
  if (elements.resultChartsValue) {
    elements.resultChartsValue.textContent = String(chartCount);
  }
  if (elements.resultSuccessValue) {
    elements.resultSuccessValue.textContent = formatPct(successRate);
  }
  if (elements.resultCallsValue) {
    elements.resultCallsValue.textContent = avgCalls > 0 ? avgCalls.toFixed(2) : "0.00";
  }
  if (elements.resultCallsDistText) {
    const loadedAt = formatIsoTime(payload.generated_at);
    elements.resultCallsDistText.textContent = `${callsDist} | loaded at ${loadedAt}`;
  }
  if (elements.resultRecentList) {
    elements.resultRecentList.innerHTML = "";
    const recentRows = Array.isArray(payload.recent_rows) ? payload.recent_rows : [];
    if (recentRows.length === 0) {
      const item = document.createElement("li");
      item.className = "result-recent-item muted";
      item.textContent = "No rows in result JSONL.";
      elements.resultRecentList.appendChild(item);
      return;
    }
    for (const row of recentRows.slice(0, 12)) {
      const chartId = String(row?.chart_id || "-");
      const status = String(row?.llm_status || "unknown");
      const calls = row?.llm_calls_used;
      const callsText = Number.isFinite(Number(calls)) ? `${Number(calls)} call(s)` : "calls n/a";
      const whenText = formatIsoTime(row?.analysis_timestamp);
      const item = document.createElement("li");
      item.className = "result-recent-item";
      item.textContent = `${chartId} | ${status} | ${callsText} | ${whenText}`;
      elements.resultRecentList.appendChild(item);
    }
  }
}

function setRefreshUi(isLoading, buttonText = "Refresh Data") {
  state.isLoading = Boolean(isLoading);
  if (elements.refreshBtn) {
    elements.refreshBtn.disabled = state.isLoading;
    elements.refreshBtn.textContent = buttonText;
  }
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, Math.max(0, ms)));
}

async function requestGraphRebuild() {
  try {
    const response = await fetch("/api/rebuild", {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });

    if (response.status === 404 || response.status === 405) {
      return { supported: false, rebuilt: false, message: "Rebuild API not available." };
    }

    let payload = {};
    try {
      payload = await response.json();
    } catch (_error) {
      payload = {};
    }

    if (!response.ok) {
      const message = payload?.error || payload?.message || `HTTP ${response.status}`;
      throw new Error(`Rebuild failed: ${message}`);
    }

    return {
      supported: true,
      rebuilt: true,
      message: payload?.message || "Graph rebuilt.",
      payload,
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (message.includes("Failed to fetch")) {
      return {
        supported: false,
        rebuilt: false,
        message: "Rebuild API unreachable. Loaded latest graph_data.json only.",
      };
    }
    throw error;
  }
}

async function requestResultsSummary() {
  try {
    const response = await fetch("/api/results-summary", {
      method: "GET",
      cache: "no-store",
    });

    if (response.status === 404 || response.status === 405) {
      return { supported: false, loaded: false, message: "Results API not available." };
    }

    let payload = {};
    try {
      payload = await response.json();
    } catch (_error) {
      payload = {};
    }

    if (!response.ok) {
      const message = payload?.error || payload?.message || `HTTP ${response.status}`;
      throw new Error(`Results summary failed: ${message}`);
    }

    return {
      supported: true,
      loaded: true,
      payload,
      message: payload?.message || "Results summary loaded.",
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (message.includes("Failed to fetch")) {
      return {
        supported: false,
        loaded: false,
        message: "Results API unreachable.",
      };
    }
    throw error;
  }
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function sortByFrequencyThenId(a, b) {
  return b.frequency - a.frequency || a.id.localeCompare(b.id);
}

function truncateToWidth(text, maxWidth) {
  if (maxWidth <= 8) {
    return "";
  }
  if (ctx.measureText(text).width <= maxWidth) {
    return text;
  }

  const suffix = "...";
  if (ctx.measureText(suffix).width > maxWidth) {
    return suffix;
  }

  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    const candidate = `${text.slice(0, mid)}${suffix}`;
    if (ctx.measureText(candidate).width <= maxWidth) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }

  return `${text.slice(0, Math.max(0, lo))}${suffix}`;
}

function getVisibleNodes(data, topN) {
  const allNodes = [...(data.nodes || [])];
  const datasetNodes = allNodes.filter((node) => String(node.id || "").startsWith("dataset.type."));
  const regularNodes = allNodes.filter((node) => !String(node.id || "").startsWith("dataset.type."));

  const sortedRegular = regularNodes.sort(sortByFrequencyThenId);
  const safeTopN = clamp(topN, 1, Math.max(1, sortedRegular.length));

  const merged = [...datasetNodes, ...sortedRegular.slice(0, safeTopN)];
  const byId = new Map();
  for (const node of merged) {
    byId.set(node.id, node);
  }
  return [...byId.values()];
}

function buildColumnLayout(nodes, containerWidth, containerHeight) {
  const margin = { top: 60, right: 240, bottom: 46, left: 56 };

  const levelMap = new Map();
  for (const node of nodes) {
    const level = Number(node.topo_level || 1);
    if (!levelMap.has(level)) {
      levelMap.set(level, []);
    }
    levelMap.get(level).push(node);
  }

  const levels = Array.from(levelMap.keys()).sort((a, b) => a - b);
  for (const level of levels) {
    levelMap.get(level).sort(sortByFrequencyThenId);
  }

  const maxLevel = levels.length > 0 ? Math.max(...levels) : 1;
  const minLevel = levels.length > 0 ? Math.min(...levels) : 1;
  const maxNodesInLevel = Math.max(1, ...levels.map((level) => levelMap.get(level).length));

  const width = Math.max(980, containerWidth);
  const height = Math.max(640, containerHeight);

  const usableWidth = Math.max(120, width - margin.left - margin.right);
  const usableHeight = Math.max(80, height - margin.top - margin.bottom);

  const levelSpan = Math.max(1, maxLevel - minLevel);
  const columnGap = levelSpan > 0 ? usableWidth / levelSpan : usableWidth;
  const positions = new Map();
  const levelToX = new Map();

  for (const level of levels) {
    const colNodes = levelMap.get(level);
    const x = margin.left + (level - minLevel) * columnGap;
    levelToX.set(level, x);
    const count = colNodes.length;
    const slotHeight = usableHeight / Math.max(1, count);

    for (let idx = 0; idx < colNodes.length; idx += 1) {
      const node = colNodes[idx];
      const y = margin.top + slotHeight * (idx + 0.5);
      positions.set(node.id, {
        x,
        y,
        level,
        index: idx,
        slotHeight,
      });
    }
  }

  const rootPosition = {
    x: margin.left - Math.max(18, columnGap * 0.65),
    y: height / 2,
    level: 0,
  };

  return {
    positions,
    levelMap,
    levels,
    maxLevel,
    minLevel,
    width,
    height,
    margin,
    columnGap,
    levelToX,
    rootPosition,
    maxNodesInLevel,
  };
}

function setCanvasSize(width, height) {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
  elements.canvas.width = Math.floor(width * dpr);
  elements.canvas.height = Math.floor(height * dpr);
  elements.canvas.style.width = `${width}px`;
  elements.canvas.style.height = `${height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function edgeOpacity(weight, minWeight, maxWeight) {
  if (maxWeight === minWeight) {
    return 1;
  }
  const t = (weight - minWeight) / Math.max(1e-9, maxWeight - minWeight);
  return state.minEdgeOpacity + (1 - state.minEdgeOpacity) * t;
}

function edgeWidth(weight, maxWeight) {
  const root = Math.sqrt(weight / Math.max(1, maxWeight));
  return 0.8 + root * 4.6;
}

function nodeRadius(freq, maxFrequency) {
  return 6.2 + Math.sqrt(freq / Math.max(1, maxFrequency)) * 13.8;
}

function weightScore(weight, minWeight, maxWeight) {
  if (maxWeight <= minWeight) {
    return 1;
  }
  return clamp((weight - minWeight) / (maxWeight - minWeight), 0, 1);
}

function buildHoverContext(visibleEdges, hoveredNodeId) {
  const empty = {
    active: false,
    hoveredNodeId: null,
    outgoingEdges: [],
    incomingEdges: [],
    parallelEdges: [],
    targetStrength: new Map(), // outgoing targets
    sourceStrength: new Map(), // incoming sources
    parallelStrength: new Map(), // parallel counterparts
    minOutgoingWeight: 1,
    maxOutgoingWeight: 1,
    minIncomingWeight: 1,
    maxIncomingWeight: 1,
    minParallelWeight: 1,
    maxParallelWeight: 1,
  };

  if (!hoveredNodeId) {
    return empty;
  }

  const outgoingEdges = visibleEdges.filter(
    (edge) => edge.source === hoveredNodeId && edge.direction_reason !== "parallel_relation"
  );
  const incomingEdges = visibleEdges.filter(
    (edge) => edge.target === hoveredNodeId && edge.direction_reason !== "parallel_relation"
  );
  const parallelEdges = visibleEdges.filter(
    (edge) =>
      edge.direction_reason === "parallel_relation" &&
      (edge.source === hoveredNodeId || edge.target === hoveredNodeId)
  );
  const outgoingWeights = outgoingEdges
    .map((edge) => Number(edge.weight || 0))
    .filter((value) => Number.isFinite(value) && value > 0);
  const incomingWeights = incomingEdges
    .map((edge) => Number(edge.weight || 0))
    .filter((value) => Number.isFinite(value) && value > 0);
  const parallelWeights = parallelEdges
    .map((edge) => Number(edge.weight || 0))
    .filter((value) => Number.isFinite(value) && value > 0);
  const minOutgoingWeight = outgoingWeights.length ? Math.min(...outgoingWeights) : 1;
  const maxOutgoingWeight = outgoingWeights.length ? Math.max(...outgoingWeights) : 1;
  const minIncomingWeight = incomingWeights.length ? Math.min(...incomingWeights) : 1;
  const maxIncomingWeight = incomingWeights.length ? Math.max(...incomingWeights) : 1;
  const minParallelWeight = parallelWeights.length ? Math.min(...parallelWeights) : 1;
  const maxParallelWeight = parallelWeights.length ? Math.max(...parallelWeights) : 1;

  const targetStrength = new Map();
  for (const edge of outgoingEdges) {
    const target = String(edge.target || "");
    if (!target) {
      continue;
    }
    const score = weightScore(Number(edge.weight || 0), minOutgoingWeight, maxOutgoingWeight);
    const prev = targetStrength.get(target) || 0;
    if (score > prev) {
      targetStrength.set(target, score);
    }
  }

  const sourceStrength = new Map();
  for (const edge of incomingEdges) {
    const source = String(edge.source || "");
    if (!source) {
      continue;
    }
    const score = weightScore(Number(edge.weight || 0), minIncomingWeight, maxIncomingWeight);
    const prev = sourceStrength.get(source) || 0;
    if (score > prev) {
      sourceStrength.set(source, score);
    }
  }

  const parallelStrength = new Map();
  for (const edge of parallelEdges) {
    const source = String(edge.source || "");
    const target = String(edge.target || "");
    const counterpart = source === hoveredNodeId ? target : source;
    if (!counterpart || counterpart === hoveredNodeId) {
      continue;
    }
    const score = weightScore(Number(edge.weight || 0), minParallelWeight, maxParallelWeight);
    const prev = parallelStrength.get(counterpart) || 0;
    if (score > prev) {
      parallelStrength.set(counterpart, score);
    }
  }

  return {
    active: true,
    hoveredNodeId,
    outgoingEdges,
    incomingEdges,
    parallelEdges,
    targetStrength,
    sourceStrength,
    parallelStrength,
    minOutgoingWeight,
    maxOutgoingWeight,
    minIncomingWeight,
    maxIncomingWeight,
    minParallelWeight,
    maxParallelWeight,
  };
}

function buildSelectionContext(visibleNodes, visibleEdges, selectedNodeIds) {
  const empty = {
    active: false,
    selected: new Set(),
    averageScore: new Map(),
    highlightedStrength: new Map(),
    highlightedRank: new Map(),
    topScores: [],
    selectedCount: 0,
    minScore: 1,
    maxScore: 1,
  };

  if (!(selectedNodeIds instanceof Set) || selectedNodeIds.size === 0) {
    return empty;
  }

  const visibleIdSet = new Set(visibleNodes.map((node) => String(node.id || "")));
  const selected = new Set(
    Array.from(selectedNodeIds).filter((nodeId) => visibleIdSet.has(String(nodeId || "")))
  );
  if (selected.size === 0) {
    return empty;
  }

  const adjacency = new Map();
  const upsertEdge = (from, to, weight) => {
    if (!adjacency.has(from)) {
      adjacency.set(from, new Map());
    }
    const bucket = adjacency.get(from);
    const prev = bucket.get(to) || 0;
    if (weight > prev) {
      bucket.set(to, weight);
    }
  };

  for (const edge of visibleEdges) {
    const source = String(edge.source || "");
    const target = String(edge.target || "");
    const weight = Number(edge.weight || 0);
    if (!source || !target || !Number.isFinite(weight) || weight <= 0) {
      continue;
    }
    upsertEdge(source, target, weight);
    upsertEdge(target, source, weight);
  }

  const nodeById = new Map(visibleNodes.map((node) => [String(node.id || ""), node]));
  const selectedCount = selected.size;
  const averageScore = new Map();

  for (const node of visibleNodes) {
    const nodeId = String(node.id || "");
    if (!nodeId || selected.has(nodeId)) {
      continue;
    }

    let weightedTotal = 0;
    for (const selectedId of selected) {
      const weight = adjacency.get(selectedId)?.get(nodeId) || 0;
      weightedTotal += weight;
    }

    const avg = weightedTotal / Math.max(1, selectedCount);
    if (avg > 0) {
      averageScore.set(nodeId, avg);
    }
  }

  const sortedScores = Array.from(averageScore.entries()).sort((a, b) => {
    if (b[1] !== a[1]) {
      return b[1] - a[1];
    }
    const nodeA = nodeById.get(a[0]);
    const nodeB = nodeById.get(b[0]);
    const freqA = Number(nodeA?.frequency || 0);
    const freqB = Number(nodeB?.frequency || 0);
    if (freqB !== freqA) {
      return freqB - freqA;
    }
    return a[0].localeCompare(b[0]);
  });

  const highlightCount = clamp(
    state.selectionHighlightCount,
    1,
    Math.max(1, sortedScores.length)
  );
  const topScores = sortedScores.slice(0, highlightCount);
  const minScore = topScores.length ? Math.min(...topScores.map((entry) => entry[1])) : 1;
  const maxScore = topScores.length ? Math.max(...topScores.map((entry) => entry[1])) : 1;
  const highlightedStrength = new Map();
  const highlightedRank = new Map();

  for (let idx = 0; idx < topScores.length; idx += 1) {
    const [nodeId, score] = topScores[idx];
    highlightedStrength.set(nodeId, weightScore(score, minScore, maxScore));
    highlightedRank.set(nodeId, idx + 1);
  }

  return {
    active: true,
    selected,
    averageScore,
    highlightedStrength,
    highlightedRank,
    topScores,
    selectedCount,
    minScore,
    maxScore,
  };
}

function drawAxes(layout) {
  ctx.save();
  ctx.font = '11px "IBM Plex Sans", sans-serif';
  ctx.fillStyle = "#55708a";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.strokeStyle = "rgba(85,112,138,0.12)";
  ctx.lineWidth = 1;

  for (const level of layout.levels) {
    const x = layout.levelToX.get(level);
    if (typeof x !== "number") {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(x, layout.margin.top - 18);
    ctx.lineTo(x, layout.height - layout.margin.bottom + 6);
    ctx.stroke();
    ctx.fillText(`L${level}`, x, layout.margin.top - 22);
  }

  ctx.restore();
}

function drawEdgesSimple(edges, layout, minWeight, maxWeight, hoverContext, selectionContext) {
  ctx.save();
  const selectionActive = Boolean(selectionContext?.active);
  const selectedIds = selectionActive ? selectionContext.selected : new Set();
  for (const edge of edges) {
    const sourcePos = layout.positions.get(edge.source);
    const targetPos = layout.positions.get(edge.target);
    if (!sourcePos || !targetPos) {
      continue;
    }

    ctx.beginPath();
    ctx.moveTo(sourcePos.x, sourcePos.y);
    ctx.lineTo(targetPos.x, targetPos.y);

    if (hoverContext.active) {
      const isOutgoing = edge.source === hoverContext.hoveredNodeId;
      const isIncoming = edge.target === hoverContext.hoveredNodeId;
      const isParallel = edge.direction_reason === "parallel_relation" && (isOutgoing || isIncoming);
      if (isParallel) {
        const score = weightScore(
          Number(edge.weight || 0),
          hoverContext.minParallelWeight,
          hoverContext.maxParallelWeight
        );
        const opacity = 0.3 + score * 0.7;
        const width = 1.6 + score * 5.8;
        ctx.strokeStyle = `rgba(37, 168, 96, ${opacity.toFixed(4)})`; // parallel: green
        ctx.lineWidth = width;
      } else if (isOutgoing) {
        const score = weightScore(
          Number(edge.weight || 0),
          hoverContext.minOutgoingWeight,
          hoverContext.maxOutgoingWeight
        );
        const opacity = 0.28 + score * 0.72;
        const width = 1.4 + score * 5.6;
        ctx.strokeStyle = `rgba(236, 123, 46, ${opacity.toFixed(4)})`; // outgoing: orange
        ctx.lineWidth = width;
      } else if (isIncoming) {
        const score = weightScore(
          Number(edge.weight || 0),
          hoverContext.minIncomingWeight,
          hoverContext.maxIncomingWeight
        );
        const opacity = 0.28 + score * 0.72;
        const width = 1.4 + score * 5.6;
        ctx.strokeStyle = `rgba(14, 94, 156, ${opacity.toFixed(4)})`; // incoming: blue
        ctx.lineWidth = width;
      } else {
        ctx.strokeStyle = "rgba(123, 145, 164, 0.12)";
        ctx.lineWidth = 0.9;
      }
    } else if (selectionActive) {
      const sourceSelected = selectedIds.has(String(edge.source || ""));
      const targetSelected = selectedIds.has(String(edge.target || ""));
      const touchesSelected = sourceSelected || targetSelected;

      if (touchesSelected) {
        if (sourceSelected && targetSelected) {
          ctx.strokeStyle = "rgba(123, 44, 191, 0.92)";
          ctx.lineWidth = 3.2;
        } else {
          const counterpartId = sourceSelected ? String(edge.target || "") : String(edge.source || "");
          const score = selectionContext.highlightedStrength.get(counterpartId);
          const hasAnyScore = selectionContext.averageScore.has(counterpartId);

          if (typeof score === "number") {
            const opacity = 0.28 + score * 0.72;
            const width = 1.45 + score * 5.1;
            ctx.strokeStyle = `rgba(236, 123, 46, ${opacity.toFixed(4)})`;
            ctx.lineWidth = width;
          } else if (hasAnyScore) {
            ctx.strokeStyle = "rgba(46, 110, 150, 0.36)";
            ctx.lineWidth = 1.5;
          } else {
            ctx.strokeStyle = "rgba(123, 145, 164, 0.16)";
            ctx.lineWidth = 1.0;
          }
        }
      } else {
        ctx.strokeStyle = "rgba(123, 145, 164, 0.09)";
        ctx.lineWidth = 0.78;
      }
    } else {
      const opacity = edgeOpacity(edge.weight, minWeight, maxWeight);
      ctx.strokeStyle = `rgba(45, 112, 150, ${opacity.toFixed(4)})`;
      ctx.lineWidth = edgeWidth(edge.weight, maxWeight) * 0.92;
    }

    ctx.stroke();
  }
  ctx.restore();
}

function drawNodes(nodes, positions, maxFrequency, hoverContext, selectionContext) {
  const drawn = [];
  ctx.save();

  for (const node of nodes) {
    const pos = positions.get(node.id);
    if (!pos) {
      continue;
    }

    const r = nodeRadius(node.frequency, maxFrequency);
    const nodeId = String(node.id || "");
    const selectionActive = Boolean(selectionContext?.active);
    const isSelected = selectionActive && selectionContext.selected.has(nodeId);
    const isHovered = hoverContext.active && nodeId === hoverContext.hoveredNodeId;

    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);

    if (hoverContext.active) {
      if (nodeId === hoverContext.hoveredNodeId) {
        ctx.fillStyle = "rgba(14, 94, 156, 1)";
      } else if (hoverContext.parallelStrength.has(nodeId)) {
        const parScore = hoverContext.parallelStrength.get(nodeId) || 0;
        const alpha = 0.38 + parScore * 0.62;
        ctx.fillStyle = `rgba(37, 168, 96, ${alpha.toFixed(4)})`; // parallel counterpart
      } else if (hoverContext.targetStrength.has(nodeId) && hoverContext.sourceStrength.has(nodeId)) {
        const outScore = hoverContext.targetStrength.get(nodeId) || 0;
        const inScore = hoverContext.sourceStrength.get(nodeId) || 0;
        const score = Math.max(outScore, inScore);
        const alpha = 0.4 + score * 0.6;
        ctx.fillStyle = `rgba(134, 95, 198, ${alpha.toFixed(4)})`; // both directions: purple
      } else if (hoverContext.targetStrength.has(nodeId)) {
        const outScore = hoverContext.targetStrength.get(nodeId) || 0;
        const alpha = 0.38 + outScore * 0.62;
        ctx.fillStyle = `rgba(236, 123, 46, ${alpha.toFixed(4)})`; // outgoing targets
      } else if (hoverContext.sourceStrength.has(nodeId)) {
        const inScore = hoverContext.sourceStrength.get(nodeId) || 0;
        const alpha = 0.38 + inScore * 0.62;
        ctx.fillStyle = `rgba(14, 94, 156, ${alpha.toFixed(4)})`; // incoming sources
      } else {
        ctx.fillStyle = "rgba(168, 182, 196, 0.34)";
      }
    } else if (selectionActive) {
      if (isSelected) {
        ctx.fillStyle = "rgba(123, 44, 191, 0.94)";
      } else if (selectionContext.highlightedStrength.has(nodeId)) {
        const score = selectionContext.highlightedStrength.get(nodeId) || 0;
        const alpha = 0.36 + score * 0.64;
        ctx.fillStyle = `rgba(236, 123, 46, ${alpha.toFixed(4)})`;
      } else if (selectionContext.averageScore.has(nodeId)) {
        ctx.fillStyle = "rgba(74, 121, 160, 0.34)";
      } else {
        ctx.fillStyle = "rgba(168, 182, 196, 0.28)";
      }
    } else {
      if (String(node.id || "").startsWith("dataset.type.")) {
        ctx.fillStyle = "#2f8f46";
      } else {
        ctx.fillStyle = node.is_mark ? "#0e5e9c" : "#ec7b2e";
      }
    }
    ctx.fill();
    if (isSelected) {
      ctx.strokeStyle = "rgba(255,255,255,1)";
      ctx.lineWidth = 2.6;
    } else if (isHovered) {
      ctx.strokeStyle = "rgba(255,255,255,1)";
      ctx.lineWidth = 2.2;
    } else {
      ctx.strokeStyle = "rgba(255,255,255,0.92)";
      ctx.lineWidth = 1.1;
    }
    ctx.stroke();

    drawn.push({
      id: node.id,
      frequency: node.frequency,
      topo_level: node.topo_level,
      x: pos.x,
      y: pos.y,
      r,
    });
  }

  ctx.restore();
  return drawn;
}

function drawLabels(nodes, positions, maxFrequency, layout) {
  if (!state.showLabels) {
    return;
  }
  if (layout.columnGap < 54) {
    return;
  }

  ctx.save();
  ctx.font = '11px "IBM Plex Sans", sans-serif';
  ctx.fillStyle = "#1c3349";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";

  const nextLevelX = (level) => {
    if (layout.levelToX.has(level + 1)) {
      return layout.levelToX.get(level + 1);
    }
    return layout.margin.left + (layout.maxLevel - layout.minLevel + 1) * layout.columnGap;
  };

  for (const node of nodes) {
    const pos = positions.get(node.id);
    if (!pos) {
      continue;
    }

    const r = nodeRadius(node.frequency, maxFrequency);
    const left = pos.x + r + 4;
    const right = nextLevelX(pos.level) - 8;
    const maxLabelWidth = Math.max(12, right - left);
    const label = truncateToWidth(node.id, maxLabelWidth);
    if (!label) {
      continue;
    }

    ctx.fillText(label, left, pos.y, maxLabelWidth);
  }

  ctx.restore();
}

function render() {
  if (!state.data) {
    return;
  }

  const allNodes = state.data.nodes || [];
  const allEdges = state.data.edges || [];

  const containerWidth = Math.max(980, elements.graphCard.clientWidth - 12 || 980);
  const containerHeight = Math.max(640, Math.floor(window.innerHeight * 0.75));

  const visibleNodes = getVisibleNodes(state.data, state.topN);
  const visibleIds = new Set(visibleNodes.map((node) => node.id));
  const selectedVisible = new Set(
    Array.from(state.selectedNodeIds).filter((nodeId) => visibleIds.has(String(nodeId || "")))
  );
  state.selectedNodeIds = selectedVisible;
  const candidateEdges = allEdges.filter((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target));
  const visibleEdges = candidateEdges;
  if (state.hoveredNodeId && !visibleIds.has(state.hoveredNodeId)) {
    state.hoveredNodeId = null;
  }
  const selectionContext = buildSelectionContext(visibleNodes, visibleEdges, state.selectedNodeIds);
  state.selectionContext = selectionContext;
  const hoverContext = buildHoverContext(visibleEdges, state.hoveredNodeId);

  const layout = buildColumnLayout(visibleNodes, containerWidth, containerHeight);
  setCanvasSize(layout.width, layout.height);
  ctx.clearRect(0, 0, layout.width, layout.height);

  const maxWeight = Math.max(1, ...visibleEdges.map((edge) => edge.weight));
  const minWeight = visibleEdges.length > 0 ? Math.min(...visibleEdges.map((edge) => edge.weight)) : 1;
  const maxFrequency = Math.max(1, ...visibleNodes.map((node) => node.frequency));

  drawAxes(layout);
  drawEdgesSimple(visibleEdges, layout, minWeight, maxWeight, hoverContext, selectionContext);
  state.renderNodes = drawNodes(
    visibleNodes,
    layout.positions,
    maxFrequency,
    hoverContext,
    selectionContext
  );
  drawLabels(visibleNodes, layout.positions, maxFrequency, layout);

  const labelsCollapsed = state.showLabels && layout.columnGap < 54;
  const labelNote = labelsCollapsed ? " Labels auto-hidden (dense levels)." : "";
  const levelPolicy = " Level policy: L1 dataset, L2 mark, L3 encode.position, L4 encode.property, L5+ quantile(rest).";
  const hoverNote = hoverContext.active
    ? ` Hover highlights outgoing: ${hoverContext.outgoingEdges.length}, incoming: ${hoverContext.incomingEdges.length}, parallel: ${hoverContext.parallelEdges.length}.`
    : "";
  const selectionNote = selectionContext.active
    ? ` Selection: ${selectionContext.selectedCount} selected, ${selectionContext.highlightedStrength.size} high co-occurrence highlights (average pair weight).`
    : " Click nodes to build selection and highlight high average co-occurrence nodes.";
  elements.statsText.textContent =
    `Showing ${visibleNodes.length}/${allNodes.length} nodes and ${visibleEdges.length}/${allEdges.length} edges.` +
    ` Levels: ${layout.maxLevel}.${labelNote}${hoverNote}${selectionNote}${levelPolicy}`;
}

function clearInfoPanel() {
  elements.tooltip.textContent =
    "Hover a node to inspect details. Click nodes to select them; high average co-occurrence neighbors will be highlighted.";
  elements.tooltip.classList.add("hidden");
}

function showInfoPanel(node) {
  const source = (state.data?.nodes || []).find((item) => item.id === node.id);
  const displayName = source?.display_name || node.id;
  const description = source?.description || "No description available.";
  const selectionContext = state.selectionContext;
  const nodeId = String(node.id || "");
  const isSelected = Boolean(selectionContext?.selected?.has(nodeId));
  const avgScore = Number(selectionContext?.averageScore?.get(nodeId) || 0);
  const rank = selectionContext?.highlightedRank?.get(nodeId) || null;
  const selectionLine = selectionContext?.active
    ? `Selection: ${isSelected ? "selected anchor" : "candidate"} | avg co-occurrence: ${avgScore.toFixed(2)}${
        rank ? ` | highlight rank: #${rank}` : ""
      }`
    : "Selection: none";
  elements.tooltip.textContent =
    `${displayName}\n` +
    `${node.id}\n` +
    `${description}\n` +
    `Frequency: ${node.frequency} | Level: ${node.topo_level}\n` +
    `${selectionLine}`;
  elements.tooltip.classList.remove("hidden");
}

function hitTestNode(x, y) {
  let best = null;
  let bestDist = Infinity;

  for (const node of state.renderNodes) {
    const dx = x - node.x;
    const dy = y - node.y;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist <= node.r + 2 && dist < bestDist) {
      best = node;
      bestDist = dist;
    }
  }

  return best;
}

async function loadData(options = {}) {
  const manual = Boolean(options.manual);
  const requestSeq = state.loadRequestSeq + 1;
  state.loadRequestSeq = requestSeq;
  const startedAt = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
  const minLoadingMs = manual ? 700 : 0;

  try {
    if (manual) {
      setRefreshUi(true, "Refreshing...");
      elements.metaText.textContent = "Refreshing graph data...";
      elements.statsText.textContent = "Refreshing data...";
      const rebuild = await requestGraphRebuild();
      if (rebuild.supported && rebuild.rebuilt) {
        elements.metaText.textContent = "Rebuild complete. Loading graph data...";
      } else {
        elements.metaText.textContent = `${rebuild.message} Loading graph data...`;
      }
    } else {
      setRefreshUi(true, "Loading...");
      elements.metaText.textContent = "Loading graph data...";
    }

    const response = await fetch(`./graph_data.json?t=${Date.now()}`, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    if (requestSeq !== state.loadRequestSeq) {
      return;
    }
    state.data = data;

    const defaults = data.meta?.defaults || {};
    if (!state.initialized) {
      state.topN = Number(defaults.top_n_default || 120);
      state.initialized = true;
      elements.topNInput.value = String(state.topN);
    }

    const generatedAt = data.meta?.generated_at || "unknown";
    const reportsUsed = data.meta?.reports_used ?? 0;
    const reportsScanned = data.meta?.reports_scanned ?? 0;
    const semanticMode = data.meta?.defaults?.semantic_mode || "authoring";
    state.lastRefreshAt = new Date();
    const refreshedAt = formatClock(state.lastRefreshAt);
    elements.metaText.textContent =
      `Generated ${generatedAt} | reports used: ${reportsUsed}/${reportsScanned} | mode: ${semanticMode}` +
      ` | refreshed at ${refreshedAt}`;
    updateRunSummary(data);
    const resultSummary = await requestResultsSummary();
    if (resultSummary.supported && resultSummary.loaded) {
      updateResultsSummary(resultSummary.payload);
    } else {
      resetResultsSummary(resultSummary.message || "Results summary unavailable.");
    }

    clearInfoPanel();
    render();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    elements.metaText.textContent = `Failed to load graph_data.json (${message})`;
    elements.statsText.textContent = "No graph rendered due to data load error.";
    resetRunSummary(`Failed to load run summary (${message}).`);
    resetResultsSummary(`Failed to load results summary (${message}).`);
    console.error("Graph refresh failed:", error);
  } finally {
    const endedAt = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
    const elapsed = endedAt - startedAt;
    if (elapsed < minLoadingMs) {
      await sleep(minLoadingMs - elapsed);
    }
    if (requestSeq === state.loadRequestSeq) {
      setRefreshUi(false, "Refresh Data");
    }
  }
}

function bindEvents() {
  const clearSelection = (rerender = true) => {
    if (state.selectedNodeIds.size === 0) {
      return;
    }
    state.selectedNodeIds = new Set();
    if (rerender) {
      render();
    }
  };

  const setHoveredNode = (nodeId) => {
    const next = nodeId || null;
    if (state.hoveredNodeId === next) {
      return;
    }
    state.hoveredNodeId = next;
    render();
  };

  const applyTopN = () => {
    const maxNodes = state.data?.nodes?.length || 1;
    const next = clamp(Number(elements.topNInput.value || state.topN), 1, Math.max(1, maxNodes));
    state.topN = next;
    elements.topNInput.value = String(next);
    clearInfoPanel();
    render();
  };

  elements.topNInput.addEventListener("change", applyTopN);
  elements.topNInput.addEventListener("input", applyTopN);

  elements.labelToggle.addEventListener("change", () => {
    state.showLabels = Boolean(elements.labelToggle.checked);
    clearInfoPanel();
    render();
  });

  elements.opacityInput.addEventListener("input", () => {
    state.minEdgeOpacity = clamp(Number(elements.opacityInput.value || 0.08), 0.02, 0.5);
    render();
  });

  elements.refreshBtn.addEventListener("click", () => {
    loadData({ manual: true });
  });
  elements.clearSelectionBtn?.addEventListener("click", () => {
    clearSelection(true);
    clearInfoPanel();
  });

  elements.canvas.addEventListener("mousemove", (event) => {
    const rect = elements.canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const hit = hitTestNode(x, y);
    if (!hit) {
      setHoveredNode(null);
      clearInfoPanel();
      return;
    }
    setHoveredNode(hit.id);
    showInfoPanel(hit);
  });

  elements.canvas.addEventListener("mouseleave", () => {
    setHoveredNode(null);
    clearInfoPanel();
  });

  elements.canvas.addEventListener("click", (event) => {
    const rect = elements.canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const hit = hitTestNode(x, y);

    if (!hit) {
      clearSelection(true);
      clearInfoPanel();
      return;
    }

    const nodeId = String(hit.id || "");
    if (!nodeId) {
      return;
    }
    if (state.selectedNodeIds.has(nodeId)) {
      state.selectedNodeIds.delete(nodeId);
    } else {
      state.selectedNodeIds.add(nodeId);
    }
    render();
    showInfoPanel(hit);
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      clearSelection(true);
      clearInfoPanel();
    }
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if (resizeTimer) {
      window.clearTimeout(resizeTimer);
    }
    resizeTimer = window.setTimeout(() => {
      clearInfoPanel();
      render();
    }, 140);
  });
}

bindEvents();
loadData();
