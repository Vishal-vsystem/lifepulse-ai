/**
 * LifePulse-AI Browser Multi-Agent AI Engine (CSA1709 Capstone)
 * Faithful JavaScript runtime mirror of ai_engine.py + db.py + ai_server.py
 * so LifePulse-AI runs 100% interactively on static hosting (GitHub Pages)
 * with zero backend server required, while automatically deferring to the
 * Python server when served via ai_server.py on localhost.
 */
(function (global) {
  'use strict';

  const STORAGE_KEY = 'lifepulse_ai_state_v1';

  // ===========================================================================
  // MODULE 1: CITY EMERGENCY CORRIDOR GRAPH & A* HEURISTIC SEARCH AGENT
  // ===========================================================================
  const CITY_NODES = {
    W_RES:     { x: 0.3, y: 3.8, label: 'West Residential',  type: 'junction' },
    S_IND:     { x: 0.4, y: 0.4, label: 'South Industrial',  type: 'junction' },
    AMB_BASE:  { x: 0.9, y: 2.0, label: 'Ambulance Base',    type: 'base' },
    INC_NORTH: { x: 1.6, y: 3.6, label: 'North Tech Park',   type: 'pickup' },
    INC_SOUTH: { x: 1.8, y: 0.6, label: 'Old Market Square', type: 'pickup' },
    J1:        { x: 2.8, y: 3.0, label: 'Central Junction',  type: 'junction' },
    J2:        { x: 2.9, y: 1.5, label: 'South Ring Rd',     type: 'junction' },
    J3:        { x: 4.6, y: 3.4, label: 'Highway Flyover',   type: 'junction' },
    J4:        { x: 4.7, y: 1.9, label: 'Civic Bypass',      type: 'junction' },
    J5:        { x: 6.3, y: 2.8, label: 'East Arterial',     type: 'junction' },
    METRO:     { x: 4.4, y: 0.5, label: 'Metro Cardiac ICU', type: 'hospital' },
    SIMATS:    { x: 6.8, y: 1.1, label: 'Simats Trauma ER',  type: 'hospital' },
    CITY:      { x: 6.1, y: 4.0, label: 'City General ICU',  type: 'hospital' },
    EAST:      { x: 7.9, y: 3.2, label: 'East Corridor ER',  type: 'hospital' },
  };

  const HOSPITAL_NODE_IDS = ['SIMATS', 'METRO', 'EAST', 'CITY'];

  const RAW_ROADS = [
    ['W_RES', 'AMB_BASE', 1.16],
    ['W_RES', 'INC_NORTH', 1.14],
    ['S_IND', 'AMB_BASE', 1.16],
    ['S_IND', 'INC_SOUTH', 1.14],
    ['AMB_BASE', 'INC_NORTH', 1.15],
    ['AMB_BASE', 'INC_SOUTH', 1.14],
    ['AMB_BASE', 'J1', 1.12],
    ['AMB_BASE', 'J2', 1.10],
    ['INC_NORTH', 'J1', 1.12],
    ['INC_SOUTH', 'J2', 1.14],
    ['INC_SOUTH', 'METRO', 1.16],
    ['J1', 'J2', 1.15],
    ['J1', 'J3', 1.10],
    ['J1', 'J4', 1.16],
    ['J2', 'J4', 1.12],
    ['J2', 'METRO', 1.15],
    ['J3', 'J4', 1.14],
    ['J3', 'J5', 1.12],
    ['J3', 'CITY', 1.12],
    ['J4', 'J5', 1.14],
    ['J4', 'METRO', 1.15],
    ['J4', 'SIMATS', 1.12],
    ['J5', 'CITY', 1.15],
    ['J5', 'SIMATS', 1.14],
    ['J5', 'EAST', 1.10],
    ['CITY', 'EAST', 1.14],
    ['SIMATS', 'EAST', 1.18],
  ];

  function roundN(val, decimals) {
    const p = Math.pow(10, decimals);
    return Math.round((val + Number.EPSILON) * p) / p;
  }

  const CITY_EDGES = RAW_ROADS.map(([u, v, winding]) => {
    const euclid = Math.hypot(CITY_NODES[v].x - CITY_NODES[u].x, CITY_NODES[v].y - CITY_NODES[u].y);
    return { id: `${u}-${v}`, u, v, distance_km: roundN(euclid * winding, 2) };
  });

  const TRAFFIC_MULTIPLIERS = { CLEAR: 1.0, HEAVY: 1.8, GRIDLOCK: 2.8, BLOCKED: null };
  const TRAFFIC_CYCLE = ['CLEAR', 'HEAVY', 'GRIDLOCK', 'BLOCKED'];
  const BASE_AMBULANCE_SPEED_KMH = 54.0;

  function edgeStatus(u, v, trafficMap) {
    return trafficMap[`${u}-${v}`] || trafficMap[`${v}-${u}`] || 'CLEAR';
  }

  function heuristicKm(a, b) {
    return Math.hypot(CITY_NODES[b].x - CITY_NODES[a].x, CITY_NODES[b].y - CITY_NODES[a].y);
  }

  function buildAdjacency(trafficMap) {
    const adj = {};
    Object.keys(CITY_NODES).forEach((k) => { adj[k] = []; });
    for (const e of CITY_EDGES) {
      const st = edgeStatus(e.u, e.v, trafficMap);
      const mult = TRAFFIC_MULTIPLIERS[st] !== undefined ? TRAFFIC_MULTIPLIERS[st] : 1.0;
      if (mult === null) continue;
      const eff = roundN(e.distance_km * mult, 3);
      adj[e.u].push({ nxt: e.v, rawW: e.distance_km, effW: eff, st });
      adj[e.v].push({ nxt: e.u, rawW: e.distance_km, effW: eff, st });
    }
    return adj;
  }

  function nowMs() {
    return typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
  }

  function solveBfsBaseline(start, goal, trafficMap) {
    const t0 = nowMs();
    const adj = buildAdjacency(trafficMap);
    const q = [{ node: start, path: [start], rawD: 0, effD: 0 }];
    const visited = new Set([start]);
    let expanded = 0;

    while (q.length) {
      const cur = q.shift();
      expanded += 1;
      if (cur.node === goal) {
        return {
          reachable: true,
          path: cur.path,
          raw_distance_km: roundN(cur.rawD, 2),
          effective_cost_km: roundN(cur.effD, 2),
          eta_min: roundN((cur.effD / BASE_AMBULANCE_SPEED_KMH) * 60.0, 1),
          expanded_nodes: expanded,
          latency_ms: roundN(nowMs() - t0, 3),
        };
      }
      for (const edge of adj[cur.node]) {
        if (!visited.has(edge.nxt)) {
          visited.add(edge.nxt);
          q.push({
            node: edge.nxt,
            path: cur.path.concat(edge.nxt),
            rawD: cur.rawD + edge.rawW,
            effD: cur.effD + edge.effW,
          });
        }
      }
    }
    return {
      reachable: false, path: [], raw_distance_km: 0, effective_cost_km: 0,
      eta_min: 0, expanded_nodes: expanded, latency_ms: roundN(nowMs() - t0, 3),
    };
  }

  function popMin(arr, cmp) {
    let bestIdx = 0;
    for (let i = 1; i < arr.length; i++) {
      if (cmp(arr[i], arr[bestIdx]) < 0) bestIdx = i;
    }
    const item = arr[bestIdx];
    arr.splice(bestIdx, 1);
    return item;
  }

  function solveUcsBaseline(start, goal, trafficMap) {
    const t0 = nowMs();
    const adj = buildAdjacency(trafficMap);
    const pq = [{ effG: 0, rawG: 0, node: start, path: [start] }];
    const bestG = {};
    let expanded = 0;

    while (pq.length) {
      const cur = popMin(pq, (a, b) => a.effG - b.effG || a.rawG - b.rawG || (a.node < b.node ? -1 : 1));
      if (bestG[cur.node] !== undefined && bestG[cur.node] <= cur.effG) continue;
      bestG[cur.node] = cur.effG;
      expanded += 1;
      if (cur.node === goal) {
        return {
          reachable: true,
          path: cur.path,
          raw_distance_km: roundN(cur.rawG, 2),
          effective_cost_km: roundN(cur.effG, 2),
          eta_min: roundN((cur.effG / BASE_AMBULANCE_SPEED_KMH) * 60.0, 1),
          expanded_nodes: expanded,
          latency_ms: roundN(nowMs() - t0, 3),
        };
      }
      for (const edge of adj[cur.node]) {
        const ng = cur.effG + edge.effW;
        if (bestG[edge.nxt] === undefined || ng < bestG[edge.nxt]) {
          pq.push({ effG: ng, rawG: cur.rawG + edge.rawW, node: edge.nxt, path: cur.path.concat(edge.nxt) });
        }
      }
    }
    return {
      reachable: false, path: [], raw_distance_km: 0, effective_cost_km: 0,
      eta_min: 0, expanded_nodes: expanded, latency_ms: roundN(nowMs() - t0, 3),
    };
  }

  function solveAstar(start, goal, trafficMap) {
    if (!CITY_NODES[start]) start = 'AMB_BASE';
    if (!CITY_NODES[goal]) goal = 'SIMATS';

    const t0 = nowMs();
    const adj = buildAdjacency(trafficMap);
    const h0 = heuristicKm(start, goal);
    const pq = [{ f: h0, effG: 0, rawG: 0, node: start, parent: '-', path: [start] }];
    const bestG = {};
    let expanded = 0;
    const trace = [];

    while (pq.length) {
      const cur = popMin(pq, (a, b) => a.f - b.f || a.effG - b.effG || (a.node < b.node ? -1 : 1));
      if (bestG[cur.node] !== undefined && bestG[cur.node] <= cur.effG) continue;
      bestG[cur.node] = cur.effG;
      expanded += 1;
      const hVal = heuristicKm(cur.node, goal);
      const isGoal = cur.node === goal;

      trace.push({
        step: expanded,
        node: cur.node,
        label: CITY_NODES[cur.node].label,
        parent: cur.parent,
        g: roundN(cur.effG, 2),
        h: roundN(hVal, 2),
        f: roundN(cur.effG + hVal, 2),
        status: isGoal ? 'GOAL_REACHED' : 'EXPANDED',
      });

      if (isGoal) {
        const elapsedMs = roundN(nowMs() - t0, 3);
        const etaMin = roundN((cur.effG / BASE_AMBULANCE_SPEED_KMH) * 60.0, 1);
        const bfs = solveBfsBaseline(start, goal, trafficMap);
        const ucs = solveUcsBaseline(start, goal, trafficMap);

        const savedVsUcs = ucs.reachable
          ? roundN(((ucs.expanded_nodes - expanded) / Math.max(1, ucs.expanded_nodes)) * 100.0, 1)
          : 0.0;
        const savedVsBfs = bfs.reachable
          ? roundN(((bfs.expanded_nodes - expanded) / Math.max(1, bfs.expanded_nodes)) * 100.0, 1)
          : 0.0;
        const etaSavedMin = bfs.reachable ? roundN(Math.max(0.0, bfs.eta_min - etaMin), 1) : 0.0;

        return {
          start,
          goal,
          goal_label: CITY_NODES[goal].label,
          reachable: true,
          path: cur.path,
          distance_km: roundN(cur.rawG, 2),
          effective_cost_km: roundN(cur.effG, 2),
          eta_min: etaMin,
          latency_ms: elapsedMs,
          expanded_nodes: expanded,
          trace,
          benchmark: {
            astar_expanded: expanded,
            ucs_expanded: ucs.expanded_nodes,
            bfs_expanded: bfs.expanded_nodes,
            nodes_saved_vs_ucs_pct: Math.max(0.0, savedVsUcs),
            nodes_saved_vs_bfs_pct: Math.max(0.0, savedVsBfs),
            bfs_eta_min: bfs.eta_min,
            eta_saved_vs_bfs_min: etaSavedMin,
            bfs_path: bfs.path,
          },
        };
      }

      for (const edge of adj[cur.node]) {
        const ng = cur.effG + edge.effW;
        if (bestG[edge.nxt] === undefined || ng < bestG[edge.nxt]) {
          const nf = ng + heuristicKm(edge.nxt, goal);
          pq.push({
            f: nf,
            effG: ng,
            rawG: cur.rawG + edge.rawW,
            node: edge.nxt,
            parent: cur.node,
            path: cur.path.concat(edge.nxt),
          });
        }
      }
    }

    return {
      start,
      goal,
      goal_label: CITY_NODES[goal].label,
      reachable: false,
      path: [],
      distance_km: 0.0,
      effective_cost_km: 0.0,
      eta_min: 0.0,
      latency_ms: roundN(nowMs() - t0, 3),
      expanded_nodes: expanded,
      trace,
      benchmark: {
        astar_expanded: expanded,
        ucs_expanded: 0,
        bfs_expanded: 0,
        nodes_saved_vs_ucs_pct: 0.0,
        nodes_saved_vs_bfs_pct: 0.0,
        bfs_eta_min: 0.0,
        eta_saved_vs_bfs_min: 0.0,
        bfs_path: [],
      },
    };
  }

  function computeAllHospitalRoutes(start, trafficMap) {
    const routes = {};
    for (const hid of HOSPITAL_NODE_IDS) {
      routes[hid] = solveAstar(start, hid, trafficMap);
    }
    return routes;
  }

  // ===========================================================================
  // MODULE 2: 30-RULE FORWARD-CHAINING ENGINE + PURE-JS CART DECISION TREE
  // ===========================================================================
  function makeRng(seed) {
    let s = seed >>> 0;
    return function next() {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  class PureJSCART {
    constructor(maxDepth, minSamplesLeaf) {
      this.maxDepth = maxDepth || 4;
      this.minSamplesLeaf = minSamplesLeaf || 5;
      this.root = null;
    }

    gini(labels) {
      const n = labels.length;
      if (!n) return 0;
      const counts = {};
      for (const l of labels) counts[l] = (counts[l] || 0) + 1;
      let sumSq = 0;
      for (const k in counts) {
        const p = counts[k] / n;
        sumSq += p * p;
      }
      return 1.0 - sumSq;
    }

    fitNode(X, y, depth) {
      const counts = {};
      for (const l of y) counts[l] = (counts[l] || 0) + 1;
      let pred = y[0], bestC = -1;
      for (const k in counts) {
        if (counts[k] > bestC) { bestC = counts[k]; pred = Number(k); }
      }
      const conf = roundN((bestC / Math.max(1, y.length)) * 100.0, 1);
      if (depth >= this.maxDepth || Object.keys(counts).length <= 1 || y.length < 2 * this.minSamplesLeaf) {
        return { leaf: true, pred, conf };
      }

      let bestGain = 0;
      let bestSplit = null;
      const parentGini = this.gini(y);
      const n = y.length;
      const nFeat = X[0].length;

      for (let fidx = 0; fidx < nFeat; fidx++) {
        const vals = Array.from(new Set(X.map((r) => r[fidx]))).sort((a, b) => a - b);
        if (vals.length < 2) continue;
        const step = Math.max(1, Math.floor(vals.length / 16));
        for (let i = 0; i < vals.length - 1; i += step) {
          const thresh = (vals[i] + vals[i + 1]) / 2.0;
          const leftIdx = [], rightIdx = [];
          for (let j = 0; j < n; j++) {
            if (X[j][fidx] <= thresh) leftIdx.push(j); else rightIdx.push(j);
          }
          if (leftIdx.length < this.minSamplesLeaf || rightIdx.length < this.minSamplesLeaf) continue;
          const ly = leftIdx.map((j) => y[j]);
          const ry = rightIdx.map((j) => y[j]);
          const g = (ly.length / n) * this.gini(ly) + (ry.length / n) * this.gini(ry);
          const gain = parentGini - g;
          if (gain > bestGain) {
            bestGain = gain;
            bestSplit = { fidx, thresh, leftIdx, rightIdx };
          }
        }
      }

      if (!bestSplit) return { leaf: true, pred, conf };
      return {
        leaf: false,
        feature: bestSplit.fidx,
        threshold: bestSplit.thresh,
        left: this.fitNode(bestSplit.leftIdx.map((j) => X[j]), bestSplit.leftIdx.map((j) => y[j]), depth + 1),
        right: this.fitNode(bestSplit.rightIdx.map((j) => X[j]), bestSplit.rightIdx.map((j) => y[j]), depth + 1),
      };
    }

    fit(X, y) {
      this.root = this.fitNode(X, y, 0);
      return this;
    }

    predictWithPath(row, featureNames) {
      let node = this.root;
      const path = [];
      while (!node.leaf) {
        const fidx = node.feature;
        const thresh = roundN(node.threshold, 1);
        const val = roundN(row[fidx], 1);
        if (row[fidx] <= node.threshold) {
          path.push(`${featureNames[fidx]} (${val}) <= ${thresh}`);
          node = node.left;
        } else {
          path.push(`${featureNames[fidx]} (${val}) > ${thresh}`);
          node = node.right;
        }
      }
      return { pred: node.pred, conf: node.conf, path };
    }
  }

  function trainVitalsEsiClassifier() {
    const rand = makeRng(42);
    const uni = (a, b) => a + rand() * (b - a);
    const X = [], y = [];

    for (let i = 0; i < 120; i++) {
      const mode = Math.floor(rand() * 3);
      let spo2, hr, sbp, temp;
      if (mode === 0) {
        spo2 = uni(76, 89.5); hr = uni(115, 155); sbp = uni(78, 125); temp = uni(36.0, 40.3);
      } else if (mode === 1) {
        spo2 = uni(86, 96); hr = uni(122, 160); sbp = uni(65, 88); temp = uni(35.2, 40.2);
      } else {
        spo2 = uni(84, 93); hr = uni(132, 165); sbp = uni(182, 220); temp = uni(36.5, 39.5);
      }
      X.push([spo2, hr, sbp, temp, uni(22, 85)]);
      y.push(1);
    }
    for (let i = 0; i < 120; i++) {
      X.push([uni(90.0, 94.5), uni(102, 128), uni(92, 178), uni(38.1, 39.8), uni(18, 82)]);
      y.push(2);
    }
    for (let i = 0; i < 120; i++) {
      X.push([uni(95.0, 99.5), uni(62, 99), uni(104, 145), uni(36.3, 38.0), uni(18, 75)]);
      y.push(3);
    }
    return new PureJSCART(4, 5).fit(X, y);
  }

  const ESI_CLASSIFIER = trainVitalsEsiClassifier();
  const ESI_FEATURE_NAMES = ['SpO2 (%)', 'Heart Rate (bpm)', 'Systolic BP (mmHg)', 'Temp (C)', 'Age (yrs)'];
  const ESI_META = {
    1: { label: 'ESI-1 Critical', summary: 'Immediate life-saving resuscitation & ICU priority' },
    2: { label: 'ESI-2 Emergent', summary: 'High-risk clinical condition; rapid intervention required' },
    3: { label: 'ESI-3 Urgent',   summary: 'Clinically stable vitals; structured emergency care' },
  };

  function predictVitalsEsi(vitals, age) {
    const row = [
      Number(vitals.spo2 ?? 95),
      Number(vitals.hr ?? 88),
      Number(vitals.sbp ?? 120),
      Number(vitals.temp ?? 37.2),
      Number(age ?? 45),
    ];
    const { pred, conf, path } = ESI_CLASSIFIER.predictWithPath(row, ESI_FEATURE_NAMES);
    return {
      esi_level: pred,
      esi_label: ESI_META[pred].label,
      esi_summary: ESI_META[pred].summary,
      confidence_pct: conf,
      decision_path: path,
      model_name: 'Pure-JS CART DecisionTree (max_depth=4)',
    };
  }

  const KNOWLEDGE_BASE = [
    { id: 'R01', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Severe Pneumonia', then_text: 'Specialty = Respiratory; Candidate = Amoxicillin-Clavulanate 1.2g IV', severity: 'info' },
    { id: 'R02', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Acute Sepsis', then_text: 'Specialty = Respiratory; Candidate = Piperacillin-Tazobactam 4.5g IV', severity: 'info' },
    { id: 'R03', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Acute Chest Pain (Cardiac)', then_text: 'Specialty = Cardiac; Candidate = Metoprolol (Beta-Blocker) + Aspirin + Nitroglycerin', severity: 'info' },
    { id: 'R04', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Hypertensive Crisis', then_text: 'Specialty = Cardiac; Candidate = Labetalol (Beta-Blocker) IV Infusion', severity: 'info' },
    { id: 'R05', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Severe Trauma / Fracture', then_text: 'Specialty = Trauma; Candidate = Ketorolac (NSAID) 30mg IV + Morphine IV', severity: 'info' },
    { id: 'R06', layer: '1. Clinical Protocol', if_text: 'Diagnosis = Acute Asthma Exacerbation', then_text: 'Specialty = Respiratory; Candidate = Albuterol Nebulizer + Methylprednisolone IV', severity: 'info' },
    { id: 'R07', layer: '1. Vitals Guard', if_text: 'SpO2 < 92%', then_text: 'Flag HypoxiaRisk = True; Require Ventilator-Ready ICU + High-Flow O2', severity: 'warn' },
    { id: 'R08', layer: '1. Vitals Guard', if_text: 'Systolic BP < 90 mmHg', then_text: 'Flag HemodynamicShock = True; Initiate Crystalloid IV Bolus', severity: 'danger' },
    { id: 'R09', layer: '1. Vitals Guard', if_text: 'Systolic BP >= 180 mmHg', then_text: 'Flag SevereHypertension = True; Continuous Arterial BP Monitoring', severity: 'warn' },
    { id: 'R10', layer: '1. Vitals Guard', if_text: 'Temperature >= 38.8 C AND Heart Rate >= 110', then_text: 'Flag SIRS_Fever = True; Early Blood Culture & Sepsis Bundle', severity: 'warn' },
    { id: 'R11', layer: '2. Allergy Guard', if_text: 'Allergy = Penicillin AND Candidate in Penicillin-Class', then_text: 'BLOCK Amoxicillin / Ampicillin / Piperacillin (Anaphylaxis Risk)', severity: 'danger' },
    { id: 'R12', layer: '2. Allergy Guard', if_text: 'Allergy = Penicillin', then_text: 'WARN Beta-Lactam Cross-Reactivity Check (Prefer 3rd-gen Ceftriaxone or Macrolide/Fluoroquinolone)', severity: 'warn' },
    { id: 'R13', layer: '2. Allergy Guard', if_text: 'Allergy = Beta-Blocker/Asthma AND Candidate contains Beta-Blocker', then_text: 'BLOCK Propranolol / Metoprolol / Labetalol (Severe Bronchospasm Risk)', severity: 'danger' },
    { id: 'R14', layer: '2. Allergy Guard', if_text: 'Allergy = Sulfa', then_text: 'BLOCK Sulfamethoxazole-TMP / Sulfa-Diuretics (Stevens-Johnson Risk)', severity: 'danger' },
    { id: 'R15', layer: '2. Allergy Guard', if_text: 'Allergy = NSAID/Aspirin AND Candidate contains NSAID/Aspirin', then_text: 'BLOCK Ibuprofen / Ketorolac / Aspirin (Angioedema & GI Hemorrhage Risk)', severity: 'danger' },
    { id: 'R16', layer: '2. Allergy Guard', if_text: 'Allergy = Opioid AND Candidate contains Opioid', then_text: 'BLOCK Morphine / Fentanyl (Severe Allergic / Respiratory Depression Risk)', severity: 'danger' },
    { id: 'R17', layer: '2. Allergy Guard', if_text: 'Diagnosis = Acute Asthma Exacerbation', then_text: 'BLOCK All Non-Selective Beta-Blockers (Airway Constriction Contraindication)', severity: 'danger' },
    { id: 'R18', layer: '2. Allergy Guard', if_text: 'Allergy = Penicillin AND Allergy = Sulfa', then_text: 'Flag DualAntibioticRestriction = True; Escalate to Carbapenem / Fluoroquinolone', severity: 'warn' },
    { id: 'R19', layer: '3. Drug Interaction', if_text: 'CurrentMed = Warfarin AND (Candidate contains NSAID/Aspirin OR Diagnosis = Severe Trauma / Fracture)', then_text: 'BLOCK Ketorolac / Ibuprofen / High-Dose Aspirin (Major Bleeding Interaction with Warfarin)', severity: 'danger' },
    { id: 'R20', layer: '3. Drug Interaction', if_text: 'CurrentMed = Sildenafil AND Diagnosis = Acute Chest Pain (Cardiac)', then_text: 'BLOCK Nitroglycerin / Nitrates (Fatal Hypotension Interaction with PDE5 Inhibitor)', severity: 'danger' },
    { id: 'R21', layer: '3. Drug Interaction', if_text: 'CurrentMed = Metformin AND HemodynamicShock = True', then_text: 'HOLD Metformin Immediately (Acute Lactic Acidosis Risk in Hypoperfusion)', severity: 'warn' },
    { id: 'R22', layer: '3. Drug Interaction', if_text: 'CurrentMed = ACE-Inhibitor AND Diagnosis = Hypertensive Crisis', then_text: 'WARN Monitor Serum Potassium & Renal Perfusion During IV Titration', severity: 'warn' },
    { id: 'R23', layer: '3. Drug Interaction', if_text: 'CurrentMed = SSRI AND Diagnosis = Severe Trauma / Fracture', then_text: 'BLOCK Tramadol Analgesia (Serotonin Syndrome Risk with SSRI)', severity: 'danger' },
    { id: 'R24', layer: '4. Safe Resolution', if_text: 'Diagnosis = Severe Pneumonia AND Penicillin Blocked', then_text: 'APPROVE Ceftriaxone 1g IV + Azithromycin 500mg IV (or Levofloxacin 750mg if dual-allergy)', severity: 'success' },
    { id: 'R25', layer: '4. Safe Resolution', if_text: 'Diagnosis = Acute Sepsis AND Penicillin Blocked', then_text: 'APPROVE Meropenem 1g IV + Vancomycin 15mg/kg (Broad-Spectrum Non-Penicillin)', severity: 'success' },
    { id: 'R26', layer: '4. Safe Resolution', if_text: 'Diagnosis = Acute Chest Pain (Cardiac) AND (Beta-Blocker Blocked OR Nitroglycerin Blocked)', then_text: 'APPROVE Diltiazem IV (Calcium Blocker) + Clopidogrel / Morphine (Omitting Blocked Agents)', severity: 'success' },
    { id: 'R27', layer: '4. Safe Resolution', if_text: 'Diagnosis = Hypertensive Crisis AND Beta-Blocker Blocked', then_text: 'APPROVE Nicardipine IV Infusion (5 mg/hr titrated) — Bronchospasm-Safe', severity: 'success' },
    { id: 'R28', layer: '4. Safe Resolution', if_text: 'Diagnosis = Severe Trauma / Fracture AND (NSAID Blocked OR Opioid Blocked)', then_text: 'APPROVE Acetaminophen 1g IV + Safe Non-Conflicting Analgesic (Fentanyl or Low-Dose Ketamine)', severity: 'success' },
    { id: 'R29', layer: '4. Safe Resolution', if_text: 'Diagnosis = Acute Asthma Exacerbation', then_text: 'APPROVE Continuous Albuterol + Ipratropium Nebulizer + Methylprednisolone 125mg IV', severity: 'success' },
    { id: 'R30', layer: '4. Safe Resolution', if_text: 'Zero Contraindications & Zero Blocking Interactions', then_text: 'APPROVE Standard First-Line Evidence-Based Protocol (100% Symbolic Verification)', severity: 'success' },
  ];

  function evaluateExpertSystem(patientName, age, diagnosis, allergiesIn, currentMedsIn, vitalsIn) {
    const t0 = nowMs();
    const allergies = (allergiesIn || []).filter((a) => a && a !== 'None');
    const currentMeds = (currentMedsIn || []).filter((m) => m && m !== 'None');
    const vitals = vitalsIn || { spo2: 95, hr: 88, sbp: 120, temp: 37.2 };
    const esi = predictVitalsEsi(vitals, age);

    const facts = {
      patient: patientName || 'Emergency Patient',
      age: parseInt(age || 45, 10),
      diagnosis: diagnosis || 'Severe Pneumonia',
      allergies: new Set(allergies),
      current_meds: new Set(currentMeds),
      specialty: 'General',
      first_line: 'Standard Clinical Guideline',
      hypoxia_risk: false,
      shock_risk: false,
      severe_htn: false,
      sirs_fever: false,
      needs_ventilator: false,
      dual_abx: false,
    };

    const firedRules = [];
    const blockedDrugs = [];
    const warnings = [];
    const fire = (rule_id, layer, matched_fact, action, reason, severity) => {
      firedRules.push({ rule_id, layer, matched_fact, action, reason, severity });
    };

    const diagMap = {
      'Severe Pneumonia': ['R01', 'Respiratory', 'Amoxicillin-Clavulanate 1.2g IV', new Set(['penicillin_class'])],
      'Acute Sepsis': ['R02', 'Respiratory', 'Piperacillin-Tazobactam 4.5g IV', new Set(['penicillin_class'])],
      'Acute Chest Pain (Cardiac)': ['R03', 'Cardiac', 'Metoprolol IV + Aspirin 325mg + Nitroglycerin', new Set(['beta_blocker', 'nsaid_aspirin', 'nitrate'])],
      'Hypertensive Crisis': ['R04', 'Cardiac', 'Labetalol (Beta-Blocker) IV Infusion', new Set(['beta_blocker'])],
      'Severe Trauma / Fracture': ['R05', 'Trauma', 'Ketorolac (NSAID) 30mg IV + Morphine 4mg IV', new Set(['nsaid_aspirin', 'opioid'])],
      'Acute Asthma Exacerbation': ['R06', 'Respiratory', 'Albuterol + Ipratropium Nebulizer + Methylprednisolone IV', new Set(['bronchodilator'])],
    };

    const [rid, spec, firstLine, candTags] = diagMap[facts.diagnosis] || ['R01', 'General', 'Standard Supportive Protocol', new Set()];
    facts.specialty = spec;
    facts.first_line = firstLine;
    fire(rid, '1. Clinical Protocol', `Diagnosis = ${facts.diagnosis}`, `Derive Required Specialty = ${spec} | First-Line Candidate = ${firstLine}`, 'Evidence-based emergency protocol matched to diagnosis', 'info');

    const spo2 = Number(vitals.spo2 ?? 95);
    const sbp = Number(vitals.sbp ?? 120);
    const hr = Number(vitals.hr ?? 88);
    const temp = Number(vitals.temp ?? 37.2);

    if (spo2 < 92) {
      facts.hypoxia_risk = true;
      facts.needs_ventilator = true;
      warnings.push(`Hypoxia Alert (SpO2 ${spo2}%): Ventilator-capable ICU requested in Module 3`);
      fire('R07', '1. Vitals Guard', `SpO2 = ${spo2}% (< 92%)`, 'ASSERT HypoxiaRisk & NeedsVentilator = True', 'Low blood oxygen requires high-flow O2 and ventilator-ready ICU', 'warn');
    }
    if (sbp < 90) {
      facts.shock_risk = true;
      warnings.push(`Hemodynamic Shock Alert (SBP ${sbp} mmHg): Immediate IV crystalloid resuscitation`);
      fire('R08', '1. Vitals Guard', `Systolic BP = ${sbp} mmHg (< 90)`, 'ASSERT HemodynamicShock = True', 'Hypotension indicates shock risk requiring rapid fluid bolus', 'danger');
    }
    if (sbp >= 180) {
      facts.severe_htn = true;
      warnings.push(`Severe Hypertension (SBP ${sbp} mmHg): Continuous arterial titration required`);
      fire('R09', '1. Vitals Guard', `Systolic BP = ${sbp} mmHg (>= 180)`, 'ASSERT SevereHypertension = True', 'End-organ damage risk requires controlled IV antihypertensive', 'warn');
    }
    if (temp >= 38.8 && hr >= 110) {
      facts.sirs_fever = true;
      fire('R10', '1. Vitals Guard', `Temp = ${temp}C & HR = ${hr} bpm`, 'ASSERT SIRS_Fever = True', 'Systemic inflammatory criteria met; prioritize early antimicrobials', 'warn');
    }

    const blockedTags = new Set();

    if (facts.allergies.has('Penicillin')) {
      if (candTags.has('penicillin_class')) {
        blockedTags.add('penicillin_class');
        blockedDrugs.push('Amoxicillin / Ampicillin / Piperacillin');
        fire('R11', '2. Allergy Guard', 'Allergy = Penicillin AND Candidate = Penicillin-Class', 'BLOCK Amoxicillin / Ampicillin / Piperacillin', 'Same beta-lactam penicillin family risks life-threatening anaphylaxis', 'danger');
      }
      warnings.push('Penicillin Allergy: Cross-reactivity check applied for beta-lactam alternatives');
      fire('R12', '2. Allergy Guard', 'Allergy = Penicillin', 'WARN Beta-Lactam Cross-Reactivity Guard Active', 'Monitor 3rd-gen cephalosporins or use non-beta-lactam alternative', 'warn');
    }

    if (facts.allergies.has('Beta-Blocker/Asthma')) {
      if (candTags.has('beta_blocker')) {
        blockedTags.add('beta_blocker');
        blockedDrugs.push('Propranolol / Metoprolol / Labetalol');
        fire('R13', '2. Allergy Guard', 'Allergy/History = Beta-Blocker/Asthma AND Candidate = Beta-Blocker', 'BLOCK Propranolol / Metoprolol / Labetalol', 'Beta-2 receptor blockade triggers severe bronchospasm in asthma', 'danger');
      } else {
        blockedDrugs.push('Non-Selective Beta-Blockers');
        fire('R13', '2. Allergy Guard', 'Allergy/History = Beta-Blocker/Asthma', 'BLOCK Beta-Blocker Class (Preventive)', 'Asthma history contraindicates beta-blocker administration', 'danger');
      }
    }

    if (facts.allergies.has('Sulfa')) {
      blockedTags.add('sulfa');
      blockedDrugs.push('Sulfamethoxazole-TMP / Sulfa Diuretics');
      fire('R14', '2. Allergy Guard', 'Allergy = Sulfa', 'BLOCK Sulfamethoxazole-TMP & Sulfa-Class Agents', 'Documented sulfonamide hypersensitivity risk', 'danger');
    }

    if (facts.allergies.has('NSAID/Aspirin')) {
      blockedTags.add('nsaid_aspirin');
      blockedDrugs.push('Ibuprofen / Ketorolac / Aspirin');
      fire('R15', '2. Allergy Guard', 'Allergy = NSAID/Aspirin', 'BLOCK Ibuprofen / Ketorolac / Aspirin', 'NSAID hypersensitivity risks angioedema, bronchospasm, and GI bleed', 'danger');
    }

    if (facts.allergies.has('Opioid')) {
      blockedTags.add('opioid');
      blockedDrugs.push('Morphine / Fentanyl');
      fire('R16', '2. Allergy Guard', 'Allergy = Opioid', 'BLOCK Morphine / Fentanyl', 'Documented opioid allergy / severe respiratory depression risk', 'danger');
    }

    if (facts.diagnosis === 'Acute Asthma Exacerbation') {
      blockedTags.add('beta_blocker');
      if (!blockedDrugs.includes('Propranolol / Metoprolol / Labetalol') && !blockedDrugs.includes('Non-Selective Beta-Blockers')) {
        blockedDrugs.push('Non-Selective Beta-Blockers');
      }
      fire('R17', '2. Allergy Guard', 'Diagnosis = Acute Asthma Exacerbation', 'BLOCK Non-Selective Beta-Blockers', 'Active bronchospasm strictly contraindicates beta-adrenergic blockade', 'danger');
    }

    if (facts.allergies.has('Penicillin') && facts.allergies.has('Sulfa')) {
      facts.dual_abx = true;
      warnings.push('Dual Antibiotic Restriction (Penicillin + Sulfa): Escalated to Fluoroquinolone/Carbapenem');
      fire('R18', '2. Allergy Guard', 'Allergy = Penicillin AND Allergy = Sulfa', 'ASSERT DualAntibioticRestriction = True', 'Requires non-beta-lactam, non-sulfa broad-spectrum coverage', 'warn');
    }

    if (facts.current_meds.has('Warfarin') && (candTags.has('nsaid_aspirin') || facts.diagnosis === 'Severe Trauma / Fracture')) {
      blockedTags.add('nsaid_aspirin');
      if (!blockedDrugs.includes('Ketorolac / Ibuprofen / Aspirin (Warfarin Interaction)')) {
        blockedDrugs.push('Ketorolac / Ibuprofen / High-Dose Aspirin');
      }
      fire('R19', '3. Drug Interaction', 'CurrentMed = Warfarin AND NSAID/Aspirin Candidate', 'BLOCK NSAIDs / Aspirin (Major Bleeding Interaction)', 'Concurrent anticoagulant + NSAID dramatically elevates hemorrhage risk', 'danger');
    }

    if (facts.current_meds.has('Sildenafil') && facts.diagnosis === 'Acute Chest Pain (Cardiac)') {
      blockedTags.add('nitrate');
      blockedDrugs.push('Nitroglycerin / Nitrates');
      fire('R20', '3. Drug Interaction', 'CurrentMed = Sildenafil AND Diagnosis = Acute Chest Pain', 'BLOCK Nitroglycerin / Nitrates', 'PDE5 inhibitor + organic nitrate causes fatal refractory hypotension', 'danger');
    }

    if (facts.current_meds.has('Metformin') && facts.shock_risk) {
      warnings.push('HOLD Metformin: Hemodynamic shock + Metformin risks lactic acidosis');
      fire('R21', '3. Drug Interaction', 'CurrentMed = Metformin AND HemodynamicShock = True', 'HOLD Metformin Immediately', 'Tissue hypoperfusion impairs lactate clearance', 'warn');
    }

    if (facts.current_meds.has('ACE-Inhibitor') && facts.diagnosis === 'Hypertensive Crisis') {
      warnings.push('ACE-Inhibitor Active: Monitor serum potassium & renal perfusion during IV BP lowering');
      fire('R22', '3. Drug Interaction', 'CurrentMed = ACE-Inhibitor AND Hypertensive Crisis', 'WARN Renal & Potassium Monitoring', 'Prevent acute kidney injury during rapid BP reduction', 'warn');
    }

    if (facts.current_meds.has('SSRI') && facts.diagnosis === 'Severe Trauma / Fracture') {
      blockedDrugs.push('Tramadol');
      fire('R23', '3. Drug Interaction', 'CurrentMed = SSRI AND Trauma Analgesia', 'BLOCK Tramadol', 'Concurrent SSRI + Tramadol risks Serotonin Syndrome', 'danger');
    }

    let approvedProtocol = firstLine;
    let dosageNotes = 'Administer per ACLS/ATLS standard telemetry monitoring.';

    if (facts.diagnosis === 'Severe Pneumonia' && blockedTags.has('penicillin_class')) {
      if (facts.dual_abx) {
        approvedProtocol = 'Levofloxacin 750mg IV (Respiratory Fluoroquinolone)';
        dosageNotes = 'Zero beta-lactam & zero sulfa exposure; monitor QTc interval.';
      } else {
        approvedProtocol = 'Ceftriaxone 1g IV + Azithromycin 500mg IV';
        dosageNotes = 'Safe non-penicillin pneumonia regimen; infuse over 30 min.';
      }
      fire('R24', '4. Safe Resolution', 'Severe Pneumonia + Penicillin Blocked', `APPROVE ${approvedProtocol}`, 'Verified safe antibiotic swap eliminating penicillin allergy conflict', 'success');
    } else if (facts.diagnosis === 'Acute Sepsis' && blockedTags.has('penicillin_class')) {
      approvedProtocol = 'Meropenem 1g IV + Vancomycin 15mg/kg IV';
      dosageNotes = 'Broad-spectrum sepsis coverage within 1 hour + 30 mL/kg crystalloid.';
      fire('R25', '4. Safe Resolution', 'Acute Sepsis + Penicillin Blocked', `APPROVE ${approvedProtocol}`, 'Safe non-penicillin sepsis protocol preserving full antimicrobial potency', 'success');
    } else if (facts.diagnosis === 'Acute Chest Pain (Cardiac)' && (blockedTags.has('beta_blocker') || blockedTags.has('nsaid_aspirin') || blockedTags.has('nitrate'))) {
      const parts = [
        blockedTags.has('beta_blocker') ? 'Diltiazem 0.25mg/kg IV (Calcium Blocker)' : 'Metoprolol 5mg IV',
        blockedTags.has('nsaid_aspirin') ? 'Clopidogrel 300mg PO' : 'Aspirin 325mg Chewable',
        blockedTags.has('nitrate') ? 'Morphine 2mg IV + O2 (Nitrates Omitted)' : 'Sublingual Nitroglycerin 0.4mg',
      ];
      approvedProtocol = parts.join(' + ');
      dosageNotes = '12-lead ECG continuous telemetry; activate Cardiac Cath-Lab alert.';
      fire('R26', '4. Safe Resolution', 'Cardiac Chest Pain + Contraindication Detected', `APPROVE ${approvedProtocol}`, 'All blocked cardiac agents safely replaced without delaying ischemia care', 'success');
    } else if (facts.diagnosis === 'Hypertensive Crisis' && blockedTags.has('beta_blocker')) {
      approvedProtocol = 'Nicardipine IV Infusion (5 mg/hr titrated)';
      dosageNotes = 'Target max 20–25% MAP reduction in first hour; zero bronchospasm risk.';
      fire('R27', '4. Safe Resolution', 'Hypertensive Crisis + Beta-Blocker Blocked', `APPROVE ${approvedProtocol}`, 'Calcium-channel blocker safely lowers BP in asthma patients', 'success');
    } else if (facts.diagnosis === 'Severe Trauma / Fracture' && (blockedTags.has('nsaid_aspirin') || blockedTags.has('opioid'))) {
      const analgesic = blockedTags.has('opioid') ? 'Low-Dose Ketamine 0.3mg/kg IV' : 'Fentanyl 50mcg IV (Titrated)';
      approvedProtocol = `Acetaminophen 1g IV + ${analgesic}`;
      dosageNotes = 'Avoids NSAID bleeding/allergy and maintains hemodynamic stability.';
      fire('R28', '4. Safe Resolution', 'Severe Trauma + Analgesic Conflict', `APPROVE ${approvedProtocol}`, 'Safe multimodal trauma analgesia avoiding blocked drug classes', 'success');
    } else if (facts.diagnosis === 'Acute Asthma Exacerbation') {
      approvedProtocol = 'Continuous Albuterol + Ipratropium Nebulizer + Methylprednisolone 125mg IV';
      dosageNotes = 'Titrate O2 to SpO2 >= 94%; add Magnesium Sulfate 2g IV if severe.';
      fire('R29', '4. Safe Resolution', 'Acute Asthma Exacerbation', `APPROVE ${approvedProtocol}`, 'Bronchodilator + systemic steroid protocol; beta-blockers strictly excluded', 'success');
    } else {
      fire('R30', '4. Safe Resolution', 'Zero Blocking Conflicts Found', `APPROVE ${approvedProtocol}`, 'First-line clinical guideline passed all 30 symbolic safety rules', 'success');
    }

    const cleanBlocked = Array.from(new Set(blockedDrugs));
    const elapsedMs = roundN(nowMs() - t0, 3);

    return {
      patient: facts.patient,
      age: facts.age,
      diagnosis: facts.diagnosis,
      allergies: allergies.length ? allergies : ['None'],
      current_meds: currentMeds.length ? currentMeds : ['None'],
      vitals,
      required_specialty: facts.specialty,
      needs_ventilator: facts.needs_ventilator,
      first_line_candidate: firstLine,
      prohibited: cleanBlocked.length ? cleanBlocked.join(' | ') : 'None (No Conflicts)',
      blocked_drugs: cleanBlocked,
      approved: approvedProtocol,
      dosage_notes: dosageNotes,
      warnings,
      fired_rules: firedRules,
      rules_evaluated: KNOWLEDGE_BASE.length,
      rules_fired_count: firedRules.length,
      inference_ms: elapsedMs,
      esi,
      proof_steps: firedRules.map((r) => `[${r.rule_id} | ${r.layer}] IF (${r.matched_fact}) -> ${r.action} (${r.reason})`),
    };
  }

  // ===========================================================================
  // MODULE 3: MULTI-AGENT SWARM AI (CONTRACT-NET UTILITY BIDDING)
  // ===========================================================================
  function estimateErWaitMin(occupancyPct) {
    if (occupancyPct < 60) return 6.0;
    if (occupancyPct < 75) return roundN(6.0 + (occupancyPct - 60) * 0.6, 1);
    if (occupancyPct < 90) return roundN(15.0 + (occupancyPct - 75) * 1.6, 1);
    return roundN(39.0 + (occupancyPct - 90) * 3.8, 1);
  }

  function runSwarmContractNet(hospitals, allRoutes, requiredSpecialty, esiLevel, needsVentilator, weightsIn) {
    const t0 = nowMs();
    const w = weightsIn || { capacity: 0.40, specialty: 0.35, eta: 0.25 };
    const wSum = Math.max(0.01, Number(w.capacity ?? 0.4) + Number(w.specialty ?? 0.35) + Number(w.eta ?? 0.25));
    const wCap = Number(w.capacity ?? 0.4) / wSum;
    const wSpec = Number(w.specialty ?? 0.35) / wSum;
    const wEta = Number(w.eta ?? 0.25) / wSum;

    const transcript = [{
      sender: 'Swarm Coordinator',
      type: 'CFP',
      message: `Call-for-Proposals Broadcast -> Need Specialty: ${requiredSpecialty} | Acuity: ESI-${esiLevel} | Ventilator: ${needsVentilator ? 'Required' : 'Standard'}`,
    }];

    const agentBids = [];
    for (const h of hospitals) {
      const hid = h.id;
      const route = allRoutes[hid] || { reachable: false, distance_km: 99.0, eta_min: 99.0, path: [] };
      const total = Math.max(1, h.total_beds);
      const occ = h.occupied;
      const free = Math.max(0, total - occ);
      const occPct = roundN((occ / total) * 100.0, 1);

      let eligible = true;
      let ineligibleReason = '';
      if (h.diversion) {
        eligible = false;
        ineligibleReason = 'Hospital on ER Diversion';
      } else if (free <= 0) {
        eligible = false;
        ineligibleReason = 'ICU Full (0 Free Beds)';
      } else if (!route.reachable) {
        eligible = false;
        ineligibleReason = 'All Access Roads Blocked';
      }

      let rawCap = (free / total) * 100.0 * 2.2;
      if (occPct >= 88) rawCap *= 0.45;
      const capScore = roundN(Math.min(100.0, Math.max(0.0, rawCap)), 1);

      let specScore, specTier;
      if (h.primary_specialty === requiredSpecialty) {
        specScore = 95.0; specTier = 'Primary Match';
      } else if ((h.specialties || []).includes(requiredSpecialty)) {
        specScore = 76.0; specTier = 'Secondary Match';
      } else {
        specScore = 35.0; specTier = 'General Fallback';
      }

      if (needsVentilator) {
        if (h.ventilators_free > 0) {
          specScore = Math.min(100.0, specScore + 5.0);
        } else {
          specScore = Math.max(10.0, specScore - 35.0);
          specTier += ' (No Vent)';
        }
      }

      const etaMin = route.reachable ? route.eta_min : 99.0;
      const distKm = route.reachable ? route.distance_km : 99.0;
      const etaScore = route.reachable ? roundN(Math.max(10.0, Math.min(100.0, 108.0 - etaMin * 6.8)), 1) : 0.0;
      const totalBid = eligible ? roundN(wCap * capScore + wSpec * specScore + wEta * etaScore, 1) : 0.0;
      const estWait = estimateErWaitMin(occPct);

      agentBids.push({
        id: hid,
        name: h.name,
        agent_label: h.agent_label,
        primary_specialty: h.primary_specialty,
        specialties: h.specialties,
        total_beds: total,
        occupied: occ,
        free_beds: free,
        occupancy_pct: occPct,
        ventilators_free: h.ventilators_free,
        ventilators_total: h.ventilators_total,
        diversion: !!h.diversion,
        color: h.color,
        reachable: !!route.reachable,
        distance_km: distKm,
        eta_min: etaMin,
        route_path: route.path || [],
        eligible,
        ineligible_reason: ineligibleReason,
        scores: { capacity: capScore, specialty: roundN(specScore, 1), eta: etaScore, total_bid: totalBid },
        specialty_tier: specTier,
        est_wait_min: estWait,
      });

      if (eligible) {
        transcript.push({
          sender: `${h.name} (${h.agent_label})`,
          type: 'BID',
          message: `Submitted Bid ${totalBid}/100 | Free Beds: ${free}/${total} (${occPct}% load) | Specialty: ${specTier} | A* ETA: ${etaMin} min`,
        });
      } else {
        transcript.push({
          sender: `${h.name} (${h.agent_label})`,
          type: 'DECLINE',
          message: `Declined CFP -> ${ineligibleReason}`,
        });
      }
    }

    const eligibleBids = agentBids.filter((b) => b.eligible);
    const winner = eligibleBids.length
      ? eligibleBids.reduce((best, cur) => (cur.scores.total_bid > best.scores.total_bid ? cur : best))
      : null;

    if (winner) {
      transcript.push({
        sender: 'Swarm Consensus',
        type: 'AWARD',
        message: `Awarded Mission to ${winner.name} (Bid ${winner.scores.total_bid}/100, ${winner.specialty_tier}, ${winner.eta_min} min A* ETA). Syncing Route to Module 1.`,
      });
    } else {
      transcript.push({
        sender: 'Swarm Consensus',
        type: 'ALERT',
        message: 'CRITICAL: No eligible hospital available! Clear roadblock or lift hospital diversion.',
      });
    }

    const reachableBids = agentBids.filter((b) => b.reachable && !b.diversion);
    const naiveNearest = reachableBids.length
      ? reachableBids.reduce((best, cur) => (cur.distance_km < best.distance_km ? cur : best))
      : null;

    const effCare = (bid) => {
      const pen = bid.specialty_tier.startsWith('General Fallback') ? 15.0 : 0.0;
      return roundN(bid.eta_min + bid.est_wait_min + pen, 1);
    };

    const swarmTotalTime = winner ? effCare(winner) : 0.0;
    const naiveTotalTime = naiveNearest ? effCare(naiveNearest) : 0.0;
    const waitReductionPct = winner && naiveNearest
      ? roundN(Math.max(0.0, ((naiveTotalTime - swarmTotalTime) / Math.max(1.0, naiveTotalTime)) * 100.0), 1)
      : 0.0;

    return {
      winner_id: winner ? winner.id : null,
      winner_name: winner ? winner.name : 'No Available Hospital',
      winner,
      hospitals: agentBids,
      transcript,
      weights: { capacity: roundN(wCap, 2), specialty: roundN(wSpec, 2), eta: roundN(wEta, 2) },
      coordination_ms: roundN(nowMs() - t0, 3),
      benchmark: {
        swarm_choice: winner ? winner.name : 'None',
        swarm_total_care_min: swarmTotalTime,
        swarm_specialty_match: winner ? winner.specialty_tier : 'None',
        naive_choice: naiveNearest ? naiveNearest.name : 'None',
        naive_total_care_min: naiveTotalTime,
        naive_specialty_match: naiveNearest ? naiveNearest.specialty_tier : 'None',
        time_to_care_gain_pct: waitReductionPct,
      },
    };
  }

  function simulateMassCasualtySurge(hospitals, trafficMap, weights) {
    const surgeCases = [
      { patient: 'Surge Patient A (RTA Polytrauma)', pickup: 'INC_NORTH', specialty: 'Trauma', esi: 1, vent: true },
      { patient: 'Surge Patient B (STEMI Cardiac)',  pickup: 'INC_SOUTH', specialty: 'Cardiac', esi: 1, vent: false },
      { patient: 'Surge Patient C (Acute Hypoxia)',  pickup: 'AMB_BASE',  specialty: 'Respiratory', esi: 2, vent: true },
      { patient: 'Surge Patient D (Crush Trauma)',   pickup: 'INC_NORTH', specialty: 'Trauma', esi: 2, vent: false },
    ];

    const swarmH = hospitals.map((h) => ({ ...h, specialties: [...h.specialties] }));
    const naiveH = hospitals.map((h) => ({ ...h, specialties: [...h.specialties] }));

    const swarmWaits = [], naiveWaits = [];
    let swarmSpecHits = 0, naiveSpecHits = 0;
    const assignments = [];

    for (const c of surgeCases) {
      const routes = computeAllHospitalRoutes(c.pickup, trafficMap);
      const res = runSwarmContractNet(swarmH, routes, c.specialty, c.esi, c.vent, weights);
      const sw = res.winner;
      if (sw) {
        const sh = swarmH.find((x) => x.id === sw.id && x.occupied < x.total_beds);
        if (sh) {
          sh.occupied += 1;
          const occAfter = roundN((sh.occupied / sh.total_beds) * 100.0, 1);
          const hasSpec = sh.primary_specialty === c.specialty || sh.specialties.includes(c.specialty);
          swarmWaits.push(sw.eta_min + estimateErWaitMin(occAfter) + (hasSpec ? 0.0 : 15.0));
          if (hasSpec) swarmSpecHits += 1;
          assignments.push({
            patient: c.patient,
            specialty: c.specialty,
            hospital_id: sh.id,
            hospital_name: sh.name,
            bid_score: sw.scores.total_bid,
            eta_min: sw.eta_min,
            occ_after_pct: occAfter,
          });
        }
      }

      const availNaive = naiveH.filter((nh) => !nh.diversion && nh.occupied < nh.total_beds && routes[nh.id].reachable);
      if (availNaive.length) {
        const nn = availNaive.reduce((best, cur) => (routes[cur.id].distance_km < routes[best.id].distance_km ? cur : best));
        nn.occupied += 1;
        const occN = roundN((nn.occupied / nn.total_beds) * 100.0, 1);
        const hasSpecN = nn.primary_specialty === c.specialty || nn.specialties.includes(c.specialty);
        naiveWaits.push(routes[nn.id].eta_min + estimateErWaitMin(occN) + (hasSpecN ? 0.0 : 15.0));
        if (hasSpecN) naiveSpecHits += 1;
      }
    }

    const swarmPeakOcc = roundN(Math.max(...swarmH.map((h) => (h.occupied / h.total_beds) * 100.0)), 1);
    const naivePeakOcc = roundN(Math.max(...naiveH.map((h) => (h.occupied / h.total_beds) * 100.0)), 1);
    const avgSwarm = roundN(swarmWaits.reduce((a, b) => a + b, 0) / Math.max(1, swarmWaits.length), 1);
    const avgNaive = roundN(naiveWaits.reduce((a, b) => a + b, 0) / Math.max(1, naiveWaits.length), 1);
    const waitSavedPct = roundN(Math.max(0.0, ((avgNaive - avgSwarm) / Math.max(1.0, avgNaive)) * 100.0), 1);

    return {
      updated_hospitals: swarmH,
      assignments,
      summary: {
        patients_dispatched: assignments.length,
        swarm_avg_care_min: avgSwarm,
        naive_avg_care_min: avgNaive,
        wait_reduction_pct: waitSavedPct,
        swarm_peak_occupancy_pct: swarmPeakOcc,
        naive_peak_occupancy_pct: naivePeakOcc,
        swarm_specialty_match_pct: roundN((swarmSpecHits / surgeCases.length) * 100.0, 0),
        naive_specialty_match_pct: roundN((naiveSpecHits / surgeCases.length) * 100.0, 0),
      },
    };
  }

  const EMERGENCY_PRESETS = [
    {
      id: 'pneumonia_penicillin',
      title: 'Severe Pneumonia + Penicillin Allergy',
      tag: 'Respiratory | Allergy Guard',
      patient_name: 'John Doe',
      age: 54,
      diagnosis: 'Severe Pneumonia',
      allergies: ['Penicillin'],
      current_meds: ['None'],
      vitals: { spo2: 91, hr: 114, sbp: 108, temp: 39.2 },
      pickup_node: 'AMB_BASE',
    },
    {
      id: 'cardiac_asthma_sildenafil',
      title: 'Acute Chest Pain + Asthma + Sildenafil',
      tag: 'Cardiac ESI-1 | Dual Rule Block',
      patient_name: 'Arjun Kumar',
      age: 58,
      diagnosis: 'Acute Chest Pain (Cardiac)',
      allergies: ['Beta-Blocker/Asthma'],
      current_meds: ['Sildenafil'],
      vitals: { spo2: 89, hr: 132, sbp: 168, temp: 37.1 },
      pickup_node: 'INC_SOUTH',
    },
    {
      id: 'trauma_warfarin_opioid',
      title: 'Road Trauma + Warfarin + Opioid Allergy',
      tag: 'Trauma ESI-1 | Drug Interaction',
      patient_name: 'Meera Nair',
      age: 41,
      diagnosis: 'Severe Trauma / Fracture',
      allergies: ['Opioid'],
      current_meds: ['Warfarin'],
      vitals: { spo2: 93, hr: 126, sbp: 84, temp: 36.8 },
      pickup_node: 'INC_NORTH',
    },
    {
      id: 'sepsis_dual_allergy',
      title: 'Acute Sepsis + Penicillin & Sulfa Allergy',
      tag: 'Critical Sepsis | Shock Guard',
      patient_name: 'Karthik Raj',
      age: 66,
      diagnosis: 'Acute Sepsis',
      allergies: ['Penicillin', 'Sulfa'],
      current_meds: ['Metformin'],
      vitals: { spo2: 88, hr: 136, sbp: 82, temp: 39.6 },
      pickup_node: 'AMB_BASE',
    },
  ];

  // ===========================================================================
  // LOCALSTORAGE PERSISTENCE LAYER (MIRROR OF db.py)
  // ===========================================================================
  function fmtTime() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  }

  function fmtDateTime() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${fmtTime()}`;
  }

  function makeDefaultDb() {
    const ts = fmtTime();
    return {
      hospitals: [
        { id: 'SIMATS', name: 'Simats Trauma ER',  agent_label: 'Hospital AI Agent 1', primary_specialty: 'Trauma',      specialties: ['Trauma', 'Respiratory', 'General'],          total_beds: 24, occupied: 18, ventilators_free: 6, ventilators_total: 8,  diversion: false, color: '#10b981' },
        { id: 'METRO',  name: 'Metro Cardiac ICU', agent_label: 'Hospital AI Agent 2', primary_specialty: 'Cardiac',     specialties: ['Cardiac', 'General'],                        total_beds: 18, occupied: 12, ventilators_free: 5, ventilators_total: 6,  diversion: false, color: '#06b6d4' },
        { id: 'EAST',   name: 'East Corridor ER',  agent_label: 'Hospital AI Agent 3', primary_specialty: 'Respiratory', specialties: ['Respiratory', 'Trauma', 'General'],          total_beds: 20, occupied: 13, ventilators_free: 7, ventilators_total: 9,  diversion: false, color: '#a855f7' },
        { id: 'CITY',   name: 'City General ICU',  agent_label: 'Hospital AI Agent 4', primary_specialty: 'General',     specialties: ['General', 'Cardiac', 'Respiratory', 'Trauma'], total_beds: 30, occupied: 21, ventilators_free: 8, ventilators_total: 10, diversion: false, color: '#f59e0b' },
      ],
      traffic_map: { 'J1-J3': 'BLOCKED', 'J4-J5': 'HEAVY' },
      active_mission: {
        patient_name: 'John Doe',
        age: 54,
        diagnosis: 'Severe Pneumonia',
        allergies: ['Penicillin'],
        current_meds: ['None'],
        vitals: { spo2: 91, hr: 114, sbp: 108, temp: 39.2 },
        pickup_node: 'AMB_BASE',
        target_hospital: 'EAST',
        auto_sync_swarm: true,
        weights: { capacity: 0.40, specialty: 0.35, eta: 0.25 },
      },
      ai_logs: [
        { id: 4, ts, module: 'M3',  level: 'success', message: 'Swarm Contract-Net Protocol selected East Corridor ER (Respiratory match + 65% ICU load + optimal ETA).' },
        { id: 3, ts, module: 'M2',  level: 'warn',    message: 'Expert System matched Penicillin allergy rule -> Blocked Amoxicillin -> Approved Ceftriaxone 1g IV + Azithromycin.' },
        { id: 2, ts, module: 'M1',  level: 'success', message: 'A* Search Agent computed live traffic-aware routes to all 4 hospitals (blocked J1-J3 avoided).' },
        { id: 1, ts, module: 'SYS', level: 'info',    message: 'LifePulse-AI Browser AI Engine initialized with 4 Hospital AI Agents and 14-node, 27-road city network.' },
      ],
      missions: [],
      next_log_id: 5,
      last_surge: null,
    };
  }

  let MEM_DB = null;

  function loadDb() {
    if (MEM_DB) return MEM_DB;
    try {
      const raw = global.localStorage && global.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        MEM_DB = JSON.parse(raw);
        return MEM_DB;
      }
    } catch (_) {}
    MEM_DB = makeDefaultDb();
    saveDb();
    return MEM_DB;
  }

  function saveDb() {
    try {
      if (global.localStorage) global.localStorage.setItem(STORAGE_KEY, JSON.stringify(MEM_DB));
    } catch (_) {}
  }

  function addLog(module, level, message) {
    const db = loadDb();
    db.ai_logs.unshift({ id: db.next_log_id++, ts: fmtTime(), module, level, message });
    if (db.ai_logs.length > 60) db.ai_logs.length = 60;
    saveDb();
  }

  function buildFullState() {
    const db = loadDb();
    const mission = db.active_mission;
    const pickup = CITY_NODES[mission.pickup_node] ? mission.pickup_node : 'AMB_BASE';

    const folRes = evaluateExpertSystem(
      mission.patient_name,
      mission.age,
      mission.diagnosis,
      mission.allergies,
      mission.current_meds,
      mission.vitals
    );

    const allRoutes = computeAllHospitalRoutes(pickup, db.traffic_map);
    const swarmRes = runSwarmContractNet(
      db.hospitals,
      allRoutes,
      folRes.required_specialty,
      folRes.esi.esi_level,
      folRes.needs_ventilator,
      mission.weights
    );

    const autoSync = !!mission.auto_sync_swarm;
    let activeGoal;
    if (autoSync && swarmRes.winner_id) {
      activeGoal = swarmRes.winner_id;
    } else {
      activeGoal = HOSPITAL_NODE_IDS.includes(mission.target_hospital)
        ? mission.target_hospital
        : (swarmRes.winner_id || 'SIMATS');
    }

    const blockedEdges = Object.entries(db.traffic_map).filter(([, st]) => st === 'BLOCKED').map(([id]) => id);
    const congestedEdges = Object.entries(db.traffic_map).filter(([, st]) => st === 'HEAVY' || st === 'GRIDLOCK').map(([id]) => id);

    return {
      project: {
        title: 'LifePulse-AI: Multi-Agent Clinical Triage & Emergency Response System',
        subtitle: 'Explainable Search, Clinical Rule-Safety & Cooperative Hospital Swarm Platform',
        course: 'CSA1709 - Artificial Intelligence',
        institution: 'Saveetha Institute of Medical and Technical Sciences (SIMATS)',
        guide: 'Dr. T Herlin',
      },
      active_mission: {
        ...mission,
        pickup_node: pickup,
        target_hospital: activeGoal,
        auto_sync_swarm: autoSync,
      },
      nodes: CITY_NODES,
      edges: CITY_EDGES,
      traffic_map: { ...db.traffic_map },
      blocked_edges: blockedEdges,
      congested_edges: congestedEdges,
      astar_result: allRoutes[activeGoal],
      all_hospital_routes: allRoutes,
      fol_result: folRes,
      swarm_result: swarmRes,
      swarm_hospitals: swarmRes.hospitals,
      last_surge: db.last_surge,
      ai_logs: db.ai_logs.slice(0, 30),
      missions_history: db.missions.slice(0, 25),
      presets: EMERGENCY_PRESETS,
      kb_count: KNOWLEDGE_BASE.length,
    };
  }

  // ===========================================================================
  // LOCAL API ROUTER (MIRROR OF ai_server.py ENDPOINTS)
  // ===========================================================================
  function handleGet(pathAndQuery) {
    const [p, qsStr] = pathAndQuery.split('?');
    const params = new URLSearchParams(qsStr || '');

    if (p === '/api/ai/state') return buildFullState();

    if (p === '/api/ai/rules') {
      const q = (params.get('q') || '').trim().toLowerCase();
      const rules = q
        ? KNOWLEDGE_BASE.filter((r) =>
            r.id.toLowerCase().includes(q) ||
            r.layer.toLowerCase().includes(q) ||
            r.if_text.toLowerCase().includes(q) ||
            r.then_text.toLowerCase().includes(q)
          )
        : KNOWLEDGE_BASE;
      return { total: KNOWLEDGE_BASE.length, filtered: rules.length, rules };
    }

    if (p === '/api/ai/history') {
      const db = loadDb();
      const q = (params.get('q') || '').trim().toLowerCase();
      const missions = q
        ? db.missions.filter((m) =>
            m.patient_name.toLowerCase().includes(q) ||
            m.diagnosis.toLowerCase().includes(q) ||
            m.assigned_hospital_name.toLowerCase().includes(q) ||
            m.mission_code.toLowerCase().includes(q)
          )
        : db.missions;
      return { missions: missions.slice(0, 50) };
    }

    throw new Error(`Unknown GET endpoint: ${p}`);
  }

  function handlePost(path, payload) {
    const db = loadDb();
    payload = payload || {};

    if (path === '/api/ai/astar') {
      const m = db.active_mission;
      if (payload.toggle_edge) {
        const eid = payload.toggle_edge;
        let canon = eid;
        for (const e of CITY_EDGES) {
          if (eid === `${e.u}-${e.v}` || eid === `${e.v}-${e.u}`) { canon = e.id; break; }
        }
        const cur = db.traffic_map[canon] || 'CLEAR';
        const nxt = (payload.set_status && TRAFFIC_CYCLE.includes(payload.set_status))
          ? payload.set_status
          : TRAFFIC_CYCLE[(TRAFFIC_CYCLE.indexOf(cur) + 1) % TRAFFIC_CYCLE.length];
        if (nxt === 'CLEAR') delete db.traffic_map[canon]; else db.traffic_map[canon] = nxt;
        saveDb();
        addLog('M1', nxt !== 'CLEAR' ? 'warn' : 'info', `Road ${canon} traffic state changed: ${cur} -> ${nxt}. Re-running A* Search.`);
      }

      if (payload.clear_traffic) {
        db.traffic_map = {};
        saveDb();
        addLog('M1', 'info', 'Cleared all roadblocks & traffic congestion across 14-node, 27-road city network.');
      }

      if (payload.pickup_node && CITY_NODES[payload.pickup_node]) {
        m.pickup_node = payload.pickup_node;
        saveDb();
        addLog('M1', 'info', `Incident pickup location set to ${CITY_NODES[m.pickup_node].label} (${m.pickup_node}).`);
      }

      if (payload.target_hospital && HOSPITAL_NODE_IDS.includes(payload.target_hospital)) {
        m.target_hospital = payload.target_hospital;
        m.auto_sync_swarm = false;
        saveDb();
      }

      if (payload.auto_sync_swarm !== undefined) {
        m.auto_sync_swarm = !!payload.auto_sync_swarm;
        saveDb();
      }

      const st = buildFullState();
      const ast = st.astar_result;
      if (ast.reachable) {
        addLog('M1', 'success', `A* Optimal Route to ${ast.goal_label}: ${ast.path.join(' -> ')} (${ast.distance_km} km, ETA ${ast.eta_min} min, expanded ${ast.expanded_nodes} nodes vs BFS ${ast.benchmark.bfs_expanded}).`);
      } else {
        addLog('M1', 'danger', `NO REACHABLE ROUTE to ${ast.goal_label}! Clear a blocked road segment.`);
      }
      return buildFullState();
    }

    if (path === '/api/ai/fol') {
      const m = db.active_mission;
      if (payload.patient !== undefined || payload.patient_name !== undefined) {
        m.patient_name = String(payload.patient_name || payload.patient || 'Emergency Patient').trim();
      }
      if (payload.age !== undefined) m.age = Math.max(1, Math.min(115, parseInt(payload.age, 10) || 45));
      if (payload.diagnosis !== undefined) m.diagnosis = payload.diagnosis;
      if (payload.allergies !== undefined) m.allergies = payload.allergies;
      else if (payload.allergy !== undefined) m.allergies = payload.allergy !== 'None' ? [payload.allergy] : [];
      if (payload.current_meds !== undefined) m.current_meds = payload.current_meds;
      if (payload.vitals && typeof payload.vitals === 'object') m.vitals = { ...m.vitals, ...payload.vitals };
      saveDb();

      const st = buildFullState();
      const fol = st.fol_result;
      addLog('M2', fol.blocked_drugs.length ? 'warn' : 'success', `Forward-Chaining (${fol.rules_fired_count} rules fired) for ${fol.patient} [${fol.esi.esi_label}]: Blocked [${fol.prohibited}] -> Approved [${fol.approved}]. Specialty=${fol.required_specialty}.`);
      return buildFullState();
    }

    if (path === '/api/ai/mission') {
      const m = db.active_mission;
      if (payload.preset_id) {
        const preset = EMERGENCY_PRESETS.find((pr) => pr.id === payload.preset_id);
        if (preset) {
          Object.assign(m, {
            patient_name: preset.patient_name,
            age: preset.age,
            diagnosis: preset.diagnosis,
            allergies: [...preset.allergies],
            current_meds: [...preset.current_meds],
            vitals: { ...preset.vitals },
            pickup_node: preset.pickup_node,
            auto_sync_swarm: true,
          });
          saveDb();
          addLog('SYS', 'info', `Loaded Emergency Case: ${preset.title} (${preset.patient_name}, ${preset.age}y) at ${CITY_NODES[preset.pickup_node].label}. All 3 AI Modules synchronized.`);
          return buildFullState();
        }
      }
      for (const k of ['patient_name', 'age', 'diagnosis', 'allergies', 'current_meds', 'vitals', 'pickup_node', 'auto_sync_swarm']) {
        if (payload[k] !== undefined) m[k] = payload[k];
      }
      saveDb();
      addLog('SYS', 'info', `Updated Active Emergency Mission for ${m.patient_name}. Re-evaluated M1, M2, and M3.`);
      return buildFullState();
    }

    if (path === '/api/ai/swarm') {
      const st = buildFullState();
      const winner = st.swarm_result.winner;
      if (!winner) {
        addLog('M3', 'danger', 'Swarm Admission failed: No eligible hospital available.');
        return st;
      }
      const h = db.hospitals.find((x) => x.id === winner.id);
      if (h) {
        h.occupied = Math.min(h.total_beds, h.occupied + 1);
        if (st.fol_result.needs_ventilator && h.ventilators_free > 0) h.ventilators_free -= 1;
      }
      const route = st.all_hospital_routes[winner.id];
      const fol = st.fol_result;
      const code = `LP-2026-${String(db.missions.length + 1).padStart(3, '0')}`;
      db.missions.unshift({
        id: db.missions.length + 1,
        mission_code: code,
        created_at: fmtDateTime(),
        patient_name: fol.patient,
        age: fol.age,
        diagnosis: fol.diagnosis,
        allergies: fol.allergies,
        current_meds: fol.current_meds,
        vitals: fol.vitals,
        pickup_node: st.active_mission.pickup_node,
        assigned_hospital: winner.id,
        assigned_hospital_name: winner.name,
        route_path: route.path,
        distance_km: route.distance_km,
        eta_min: route.eta_min,
        esi_level: fol.esi.esi_level,
        required_specialty: fol.required_specialty,
        blocked_drugs: fol.blocked_drugs,
        approved_protocol: fol.approved,
        swarm_bid_score: winner.scores.total_bid,
        status: 'DISPATCHED & RESERVED',
      });
      saveDb();
      addLog('M3', 'success', `Mission ${code} Dispatched -> ${winner.name} reserved ICU bed (${h.occupied}/${h.total_beds}) | Bid ${winner.scores.total_bid}/100 | A* ETA ${route.eta_min} min.`);
      return buildFullState();
    }

    if (path === '/api/ai/swarm/weights') {
      const m = db.active_mission;
      m.weights = {
        capacity: Number(payload.capacity ?? 0.40),
        specialty: Number(payload.specialty ?? 0.35),
        eta: Number(payload.eta ?? 0.25),
      };
      saveDb();
      addLog('M3', 'info', `Updated Swarm Bidding Weights -> Capacity: ${Math.round(m.weights.capacity * 100)}%, Specialty: ${Math.round(m.weights.specialty * 100)}%, ETA: ${Math.round(m.weights.eta * 100)}%.`);
      return buildFullState();
    }

    if (path === '/api/ai/swarm/hospital') {
      const h = db.hospitals.find((x) => x.id === payload.hospital_id);
      if (h) {
        if (payload.action === 'discharge') {
          h.occupied = Math.max(0, h.occupied - 1);
          h.ventilators_free = Math.min(h.ventilators_total, h.ventilators_free + 1);
          saveDb();
          addLog('M3', 'info', `${h.name} discharged 1 ICU patient -> Free beds increased to ${h.total_beds - h.occupied}.`);
        } else if (payload.action === 'toggle_diversion') {
          h.diversion = !h.diversion;
          saveDb();
          addLog('M3', h.diversion ? 'warn' : 'success', `${h.name} ER Diversion ${h.diversion ? 'ACTIVATED (excluded from Swarm bids)' : 'CLEARED (rejoined Swarm)'}.`);
        }
      }
      return buildFullState();
    }

    if (path === '/api/ai/swarm/surge') {
      const surge = simulateMassCasualtySurge(db.hospitals, db.traffic_map, db.active_mission.weights);
      db.last_surge = surge;
      for (const uh of surge.updated_hospitals) {
        const h = db.hospitals.find((x) => x.id === uh.id);
        if (h) h.occupied = Math.min(h.total_beds, uh.occupied);
      }
      saveDb();
      const sm = surge.summary;
      addLog('M3', 'success', `4-Patient Mass-Casualty Surge Balanced: Swarm Avg Time-to-Care ${sm.swarm_avg_care_min}m vs Naive ${sm.naive_avg_care_min}m (${sm.wait_reduction_pct}% faster) | Peak ICU ${sm.swarm_peak_occupancy_pct}% vs ${sm.naive_peak_occupancy_pct}%.`);
      return buildFullState();
    }

    if (path === '/api/ai/reset') {
      MEM_DB = makeDefaultDb();
      saveDb();
      return buildFullState();
    }

    throw new Error(`Unknown POST endpoint: ${path}`);
  }

  function buildExport(fmt) {
    const state = buildFullState();
    if (fmt === 'csv') {
      const csvEsc = (v) => {
        const s = String(v == null ? '' : v);
        return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
      };
      const rows = [
        ['MissionCode', 'Timestamp', 'Patient', 'Age', 'Diagnosis', 'ESI', 'Specialty', 'AssignedHospital', 'Route', 'DistanceKm', 'EtaMin', 'SwarmBid', 'BlockedDrugs', 'ApprovedProtocol'],
        ...(state.missions_history || []).map((m) => [
          m.mission_code,
          m.created_at,
          m.patient_name,
          m.age,
          m.diagnosis,
          `ESI-${m.esi_level}`,
          m.required_specialty,
          m.assigned_hospital_name,
          (m.route_path || []).join(' -> '),
          m.distance_km,
          m.eta_min,
          m.swarm_bid_score,
          (m.blocked_drugs || []).join('; ') || 'None',
          m.approved_protocol,
        ]),
      ];
      return {
        filename: 'LifePulse_AI_Missions.csv',
        mime: 'text/csv;charset=utf-8',
        content: rows.map((r) => r.map(csvEsc).join(',')).join('\r\n'),
      };
    }
    return {
      filename: 'LifePulse_AI_Clinical_Dossier.json',
      mime: 'application/json;charset=utf-8',
      content: JSON.stringify(state, null, 2),
    };
  }

  global.LifePulseBrowserEngine = {
    handleGet,
    handlePost,
    buildExport,
  };
})(typeof window !== 'undefined' ? window : globalThis);
