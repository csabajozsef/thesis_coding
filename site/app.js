// Site for thesis_coding. Reads only data/*.json, written by scripts/export_site_data.py from results/.
"use strict";

const INK = "#191919", INK2 = "#555", GRID = "#e6e6e6";
// Okabe-Ito (colour-blind-safe): a fixed colour per method in every chart
const METHOD_COLOURS = {
  mlp: "#E69F00", gcn: "#0072B2", graphsage_sup: "#009E73", label_propagation: "#CC79A7", node2vec: "#D55E00",
  structural_features: "#56B4E9",
};
const CLASS_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7f7f7f"];
const LAYOUT = {
  font: { family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size: 12, color: INK },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff", margin: { l: 60, r: 20, t: 20, b: 50 },
  xaxis: { gridcolor: GRID, zeroline: false }, yaxis: { gridcolor: GRID, zeroline: false },
  legend: { orientation: "h", y: -0.2 },
};
const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d"] };

const load = (name) => fetch(`data/${name}`).then((r) => {
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return r.json();
});
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const el = (id) => document.getElementById(id);
const plotReady = () => new Promise((res) => {
  if (window.Plotly) return res();
  window.addEventListener("load", () => res());
});
const layout = (extra) => ({ ...LAYOUT, ...extra, xaxis: { ...LAYOUT.xaxis, ...(extra.xaxis || {}) },
  yaxis: { ...LAYOUT.yaxis, ...(extra.yaxis || {}) } });

// ---------------------------------------------------------------- results table
function resultsTable(d) {
  const rows = d.cora;
  const labels = [...new Set(rows.map((r) => r.label))];
  const schemes = [...new Set(rows.map((r) => r.split_scheme))];
  const split = Object.fromEntries(rows.map((r) => [r.split_scheme, r.split]));
  const best = Object.fromEntries(schemes.map((s) => [s, Math.max(...rows.filter((r) => r.split_scheme === s)
    .map((r) => r.mean))]));
  let h = `<table><thead><tr><th>Method</th>${schemes.map((s) => `<th class="num">${split[s]}</th>`).join("")}</tr></thead><tbody>`;
  for (const lab of labels) {
    h += `<tr><td>${lab}</td>`;
    for (const s of schemes) {
      const r = rows.find((x) => x.label === lab && x.split_scheme === s);
      const txt = r ? `${fmt(r.mean)} ± ${fmt(r.std)}` : "–";
      h += `<td class="num">${r && r.mean === best[s] ? `<strong>${txt}</strong>` : txt}</td>`;
    }
    h += "</tr>";
  }
  el("results-table").innerHTML = h + "</tbody></table>";
  el("data-commit").textContent = `data exported at commit ${d.meta.git_commit}`;
}

// ---------------------------------------------------------------- p/q walk demo
const PQ = [0.25, 0.5, 1, 2, 4];
function walkDemo(g) {
  const svg = el("walk-svg"), W = 520, H = 420, pad = 24;
  const xs = g.nodes.map((n) => n.x), ys = g.nodes.map((n) => n.y);
  const sx = (x) => pad + ((x - Math.min(...xs)) / (Math.max(...xs) - Math.min(...xs))) * (W - 2 * pad);
  const sy = (y) => pad + ((y - Math.min(...ys)) / (Math.max(...ys) - Math.min(...ys))) * (H - 2 * pad);
  const adj = g.nodes.map(() => new Set());
  for (const [a, b] of g.edges) { adj[a].add(b); adj[b].add(a); }
  const nbrs = adj.map((s) => [...s]);
  const ns = "http://www.w3.org/2000/svg";
  const lines = new Map();
  for (const [a, b] of g.edges) {
    const l = document.createElementNS(ns, "line");
    l.setAttribute("x1", sx(g.nodes[a].x)); l.setAttribute("y1", sy(g.nodes[a].y));
    l.setAttribute("x2", sx(g.nodes[b].x)); l.setAttribute("y2", sy(g.nodes[b].y));
    svg.appendChild(l); lines.set(`${Math.min(a, b)}-${Math.max(a, b)}`, l);
  }
  const circles = g.nodes.map((n) => {
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", sx(n.x)); c.setAttribute("cy", sy(n.y)); c.setAttribute("r", 4 + Math.sqrt(nbrs[n.id].length) * 1.6);
    c.setAttribute("fill", n.club === "Mr. Hi" ? "#257de0" : "#8a8f98");
    const t = document.createElementNS(ns, "title"); t.textContent = `node ${n.id}, degree ${nbrs[n.id].length}`;
    c.appendChild(t); svg.appendChild(c); return c;
  });
  const pq = () => [PQ[+el("p").value], PQ[+el("q").value]];
  const step = (t, v) => {          // node2vec second-order step from v, having come from t (t = -1: first step)
    const [p, q] = pq(), cand = nbrs[v];
    if (t < 0) return cand[Math.floor(Math.random() * cand.length)];
    const w = cand.map((x) => (x === t ? 1 / p : adj[t].has(x) ? 1 : 1 / q));
    let r = Math.random() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < cand.length; i++) { r -= w[i]; if (r <= 0) return cand[i]; }
    return cand[cand.length - 1];
  };
  let prev = -1, cur = 0;
  const draw = () => circles.forEach((c, i) => c.setAttribute("class", i === cur ? "current" : i === prev ? "previous" : ""));
  const move = () => {
    const nxt = step(prev, cur);
    lines.get(`${Math.min(cur, nxt)}-${Math.max(cur, nxt)}`).classList.add("walked");
    prev = cur; cur = nxt; draw();
  };
  const reset = () => { prev = -1; cur = 0; lines.forEach((l) => l.classList.remove("walked")); draw(); };
  for (const id of ["p", "q"]) {
    el(id).addEventListener("input", () => { el(`${id}-out`).textContent = PQ[+el(id).value]; });
  }
  el("step").onclick = move;
  el("run10").onclick = () => { for (let i = 0; i < 10; i++) move(); };
  el("reset").onclick = reset;
  el("run1000").onclick = () => {
    const counts = { return: 0, "same distance": 0, outward: 0 };
    for (let w = 0; w < 1000; w++) {
      let t = -1, v = Math.floor(Math.random() * g.nodes.length);
      for (let s = 0; s < 20; s++) {
        const x = step(t, v);
        if (t >= 0) counts[x === t ? "return" : adj[t].has(x) ? "same distance" : "outward"] += 1;
        t = v; v = x;
      }
    }
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const [p, q] = pq();
    Plotly.react("walk-bars", [{
      type: "bar", x: Object.keys(counts), y: Object.values(counts).map((c) => c / total),
      marker: { color: ["#8a8f98", "#257de0", "#f47230"] }, text: Object.values(counts).map((c) => `${(100 * c / total).toFixed(0)}%`),
      textposition: "outside", hovertemplate: "%{x}: %{y:.1%}<extra></extra>",
    }], layout({ margin: { l: 45, r: 10, t: 28, b: 30 }, yaxis: { tickformat: ".0%", range: [0, 1] },
      title: { text: `p = ${p}, q = ${q}`, font: { size: 12 }, x: 0.02 } }), CONFIG);
  };
  reset();
  el("run1000").onclick();          // show the default (p = q = 1) bars on load
}

// ---------------------------------------------------------------- Cora explorer
function explorer(d) {
  const sel = el("emb-method");
  for (const [k, m] of Object.entries(d.methods)) sel.add(new Option(m.label, k));
  sel.value = "node2vec";
  const names = d.meta.class_names;
  const draw = () => {
    const m = d.methods[sel.value], proj = el("emb-proj").value, by = el("emb-colour").value;
    const xy = m[proj];
    const groups = by === "class"
      ? names.map((n, c) => ({ name: n, idx: d.nodes.filter((p) => p.class === c).map((p) => p.id), colour: CLASS_COLOURS[c] }))
      : [{ name: "correct", idx: d.nodes.filter((p) => m.correct[p.id]).map((p) => p.id), colour: "#b8c4d6" },
         { name: "incorrect", idx: d.nodes.filter((p) => !m.correct[p.id]).map((p) => p.id), colour: "#D55E00" }];
    const traces = groups.map((g) => ({
      type: "scatter", mode: "markers", name: g.name, x: g.idx.map((i) => xy[i][0]), y: g.idx.map((i) => xy[i][1]),
      marker: { size: 5, color: g.colour, opacity: 0.85 },
      customdata: g.idx.map((i) => [i, names[d.nodes[i].class], d.nodes[i].degree, d.nodes[i].split,
        m.correct[i] ? "correct" : "incorrect"]),
      hovertemplate: "paper %{customdata[0]}<br>%{customdata[1]}, degree %{customdata[2]}<br>split: %{customdata[3]}" +
        "<br>LR: %{customdata[4]}<extra></extra>",
    }));
    Plotly.react("emb-plot", traces, layout({ xaxis: { showticklabels: false, title: "" },
      yaxis: { showticklabels: false, title: "" }, legend: { orientation: "v", x: 1.01, y: 1 },
      margin: { l: 10, r: 10, t: 10, b: 10 } }), CONFIG);
    el("emb-caption").textContent = `${m.label}: ${m.dim} dimensions` +
      (m.epoch ? `, training epoch ${m.epoch} (chosen on validation)` : "") +
      `; logistic-regression test accuracy on this seed ${fmt(m.test_accuracy)}. Classes are numbered because ` +
      "the dataset stores them as integers.";
  };
  for (const id of ["emb-method", "emb-proj", "emb-colour"]) el(id).addEventListener("change", draw);
  draw();
}

// ---------------------------------------------------------------- BFS vs DFS heat map
function bfsHeat(d) {
  const rows = d.summary.filter((r) => r.metric === "balanced_accuracy");
  const methods = ["node2vec_q0.25", "node2vec_q1", "node2vec_q4", "structural_features", "graphwave", "majority"];
  const mlabel = { "node2vec_q0.25": "node2vec q = 0.25 (DFS-like)", node2vec_q1: "node2vec q = 1",
    node2vec_q4: "node2vec q = 4 (BFS-like)", structural_features: "structural features", graphwave: "GraphWave",
    majority: "majority class" };
  const graphs = [...new Map(rows.map((r) => [r.dataset, r])).values()]
    .sort((a, b) => (a.kind === b.kind ? b.edge_homophily - a.edge_homophily : a.kind.localeCompare(b.kind)));
  const z = graphs.map((g) => methods.map((m) => (rows.find((r) => r.dataset === g.dataset && r.method === m) || {}).mean));
  const ylab = graphs.map((g) => `${g.dataset} (${g.kind}, h = ${fmt(g.edge_homophily, 2)})`);
  Plotly.react("bfs-heat", [{
    type: "heatmap", z, x: methods.map((m) => mlabel[m]), y: ylab, zmin: 0, zmax: 1,
    colorscale: [[0, "#f7fbff"], [0.25, "#c6dbef"], [0.5, "#6baed6"], [0.75, "#2171b5"], [1, "#08306b"]],  // single hue, light = low
    text: z.map((r) => r.map((v) => fmt(v, 2))), texttemplate: "%{text}", hovertemplate: "%{y}<br>%{x}: %{z:.3f}<extra></extra>",
    colorbar: { title: { text: "balanced<br>accuracy" } },
  }], layout({ margin: { l: 300, r: 20, t: 10, b: 110 }, yaxis: { autorange: "reversed", gridcolor: "#fff" },
    xaxis: { tickangle: -25, gridcolor: "#fff" } }), CONFIG);
}

// ---------------------------------------------------------------- property map
function propertyMap(d) {
  const sweeps = {
    homophily: ["edge_homophily", "edge homophily"], avg_degree: ["avg_degree", "average degree"],
    degree_sigma: ["degree_cv", "degree spread (coefficient of variation)"],
    triangle_frac: ["clustering", "average clustering coefficient"],
    feature_signal: ["feature_separation", "feature informativeness (between / within-class variance)"],
  };
  const mlabel = { mlp: "MLP (features only)", gcn: "GCN", graphsage_sup: "GraphSAGE (supervised)",
    label_propagation: "Label propagation", node2vec: "node2vec", structural_features: "Structural features" };
  const sel = el("prop-select");
  for (const [k, [, lab]] of Object.entries(sweeps)) sel.add(new Option(lab, k));
  const draw = () => {
    const [prop, xlabel] = sweeps[sel.value];
    const rows = d.summary.filter((r) => r.sweep === sel.value);
    const traces = Object.keys(mlabel).map((m) => {
      const r = rows.filter((x) => x.method === m).sort((a, b) => a[prop] - b[prop]);
      return { type: "scatter", mode: "lines+markers", name: mlabel[m], x: r.map((x) => x[prop]), y: r.map((x) => x.mean),
        error_y: { type: "data", array: r.map((x) => x.std), thickness: 1, width: 3, color: METHOD_COLOURS[m] },
        line: { color: METHOD_COLOURS[m], width: 2 }, marker: { size: 6 },
        hovertemplate: `${mlabel[m]}<br>${xlabel}: %{x:.3f}<br>accuracy %{y:.3f}<extra></extra>` };
    });
    Plotly.react("prop-plot", traces, layout({ xaxis: { title: { text: xlabel }, type: sel.value === "avg_degree" ? "log" : "linear" },
      yaxis: { title: { text: "test accuracy" }, range: [0, 1.04] },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.25, y1: 0.25, line: { dash: "dash", color: "#9c9c9c", width: 1 } }],
      annotations: [{ xref: "paper", x: 0.01, y: 0.25, yanchor: "bottom", text: "chance", showarrow: false, font: { color: INK2, size: 11 } }],
    }), CONFIG);
  };
  sel.addEventListener("change", draw);
  draw();
}

function heteroTable(d) {
  const rows = d.summary.filter((r) => r.metric === "accuracy");
  const mlabel = { node2vec: "node2vec + LR", graphsage_unsup: "GraphSAGE unsupervised + LR", mlp: "MLP (features only)",
    gcn: "GCN", graphsage_sup: "GraphSAGE supervised", majority: "majority class" };
  const data = [...new Map(rows.map((r) => [r.dataset, r])).values()].sort((a, b) => b.edge_homophily - a.edge_homophily);
  let h = `<table><thead><tr><th>Method</th>${data.map((x) => `<th class="num">${x.dataset} (h = ${fmt(x.edge_homophily, 2)})</th>`).join("")}</tr></thead><tbody>`;
  for (const [m, lab] of Object.entries(mlabel)) {
    h += `<tr><td>${lab}</td>` + data.map((x) => {
      const r = rows.find((y) => y.dataset === x.dataset && y.method === m);
      return `<td class="num">${r ? `${fmt(r.mean)} ± ${fmt(r.std)}` : "–"}</td>`;
    }).join("") + "</tr>";
  }
  el("hetero-table").innerHTML = h + "</tbody></table>";
}

// ---------------------------------------------------------------- runtime
function runtime(d) {
  const phases = { n2v_skipgram: ["node2vec skip-gram", "#257de0"], n2v_walks: ["node2vec walks", "#f47230"],
    sage_full_epoch: ["GraphSAGE full-batch epoch", "#00b894"], sage_sampled_epoch: ["GraphSAGE sampled epoch", "#f2a600"] };
  const exps = {
    deg5: ["Average degree 5: vary n", (r) => r.experiment === "fixed_degree" && r.avg_degree === 5, "n", "n = |V|"],
    deg20: ["Average degree 20: vary n", (r) => r.experiment === "fixed_degree" && r.avg_degree === 20, "n", "n = |V|"],
    fixn: ["n = 3000: vary density", (r) => r.experiment === "fixed_n", "num_edges", "|E| (undirected edges)"],
    thesis: ["Thesis design, p = 0.1: vary n", (r) => r.experiment === "thesis_fixed_p", "n", "n = |V|"],
  };
  const sel = el("rt-select");
  for (const [k, [lab]] of Object.entries(exps)) sel.add(new Option(lab, k));
  const draw = () => {
    const [, keep, x, xlabel] = exps[sel.value];
    const rows = d.summary.filter(keep);
    const traces = [];
    for (const [ph, [lab, col]] of Object.entries(phases)) {
      const r = rows.filter((y) => y.phase === ph).sort((a, b) => a[x] - b[x]);
      if (!r.length) continue;
      traces.push({ type: "scatter", mode: "lines", x: [...r.map((y) => y[x]), ...r.map((y) => y[x]).reverse()],
        y: [...r.map((y) => y.q3_s), ...r.map((y) => y.q1_s).reverse()], fill: "toself", fillcolor: col + "2e",
        line: { width: 0 }, hoverinfo: "skip", showlegend: false });
      traces.push({ type: "scatter", mode: "lines+markers", name: lab, x: r.map((y) => y[x]), y: r.map((y) => y.median_s),
        line: { color: col, width: 2 }, marker: { size: 6 },
        hovertemplate: `${lab}<br>${xlabel}: %{x}<br>%{y:.3g} s<extra></extra>` });
    }
    Plotly.react("rt-plot", traces, layout({ xaxis: { type: "log", title: { text: xlabel } },
      yaxis: { type: "log", title: { text: "seconds (median of 5)" } } }), CONFIG);
  };
  sel.addEventListener("change", draw);
  draw();
}

// ---------------------------------------------------------------- boot
(async () => {
  const jobs = {
    "results_summary.json": resultsTable, "karate.json": walkDemo, "cora_points.json": explorer,
    "bfs_dfs.json": bfsHeat, "property_map.json": propertyMap, "heterophily.json": heteroTable, "runtime.json": runtime,
  };
  await plotReady();
  await Promise.all(Object.entries(jobs).map(([file, fn]) => load(file).then(fn).catch((e) => {
    console.error(`site: ${file}`, e);
    if (file === "results_summary.json") el("results-table").textContent = `Could not load ${file}.`;
  })));
})();
