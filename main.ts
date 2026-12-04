// Nonogram solver — line propagation + probing + guided backtracking.
// One run answers every instance in the input dir. All budgets are counted
// in work (propagations), never in wall-clock time, so two runs of the same
// input write byte-identical outputs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---- line automaton -------------------------------------------------------
// For one line (array of cell states) and its clue blocks, compute for every
// cell whether it can be filled / can be empty over all placements that
// respect the known cells. Returns null on contradiction, else an array of
// per-cell masks (1 = can be filled, 2 = can be empty).
// State sets are plain arrays of state ids; the forward pass tracks
// membership with a stamp array so a line call allocates almost nothing.
const stampF = new Int32Array(16384);
let callSeq = 0;
function lineMasks(cells, blocks) {
  const n = cells.length, k = blocks.length;
  callSeq++;
  if (callSeq > 8000000) { stampF.fill(0); callSeq = 1; }
  const base = callSeq * 256;
  const F = new Array(n + 1), B = new Array(n + 1);
  let cur = [0];
  stampF[0] = base;
  F[0] = cur;
  for (let i = 0; i < n; i++) {
    const nxt = [], c = cells[i], tok = base + i + 1;
    for (let j = 0; j < cur.length; j++) {
      const s = cur[j], bi = (s / 128) | 0, run = s % 128;
      if (c !== FILLED) {
        let t = -1;
        if (run === 0) t = bi * 128;
        else if (bi < k && run === blocks[bi]) t = (bi + 1) * 128;
        if (t >= 0 && stampF[t] !== tok) { stampF[t] = tok; nxt.push(t); }
      }
      if (c !== EMPTY) {
        let t = -1;
        if (run === 0) { if (bi < k) t = bi * 128 + 1; }
        else if (bi < k && run < blocks[bi]) t = bi * 128 + run + 1;
        if (t >= 0 && stampF[t] !== tok) { stampF[t] = tok; nxt.push(t); }
      }
    }
    if (nxt.length === 0) return null;
    F[i + 1] = nxt;
    cur = nxt;
  }
  const bn = [];
  for (const s of F[n]) {
    const bi = (s / 128) | 0, run = s % 128;
    if ((bi === k && run === 0) || (k > 0 && bi === k - 1 && run === blocks[k - 1])) bn.push(s);
  }
  if (bn.length === 0) return null;
  B[n] = bn;
  for (let i = n - 1; i >= 0; i--) {
    const setNext = new Set(B[i + 1]), lst = [], c = cells[i];
    for (const s of F[i]) {
      const bi = (s / 128) | 0, run = s % 128;
      let ok = false;
      if (c !== FILLED) {
        let t = -1;
        if (run === 0) t = bi * 128;
        else if (bi < k && run === blocks[bi]) t = (bi + 1) * 128;
        if (t >= 0 && setNext.has(t)) ok = true;
      }
      if (!ok && c !== EMPTY) {
        let t = -1;
        if (run === 0) { if (bi < k) t = bi * 128 + 1; }
        else if (bi < k && run < blocks[bi]) t = bi * 128 + run + 1;
        if (t >= 0 && setNext.has(t)) ok = true;
      }
      if (ok) lst.push(s);
    }
    if (lst.length === 0) return null;
    B[i] = lst;
  }
  const masks = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const c = cells[i], setNext = new Set(B[i + 1]);
    for (const s of B[i]) {
      const bi = (s / 128) | 0, run = s % 128;
      if (c !== FILLED) {
        let t = -1;
        if (run === 0) t = bi * 128;
        else if (bi < k && run === blocks[bi]) t = (bi + 1) * 128;
        if (t >= 0 && setNext.has(t)) masks[i] |= 2;
      }
      if (c !== EMPTY) {
        let t = -1;
        if (run === 0) { if (bi < k) t = bi * 128 + 1; }
        else if (bi < k && run < blocks[bi]) t = bi * 128 + run + 1;
        if (t >= 0 && setNext.has(t)) masks[i] |= 1;
      }
      if (masks[i] === 3) break;
    }
    if (masks[i] === 0) return null;
  }
  return masks;
}

// Memoized lineMasks: during search and probing the same line states recur
// constantly. Key = clue + cell states; the flush threshold is a count, so
// behavior stays deterministic.
function cachedMasks(cells, blocks, cache) {
  let key = blocks.join(',') + '|';
  for (let i = 0; i < cells.length; i++) key += cells[i];
  if (cache.has(key)) return cache.get(key);
  const masks = lineMasks(cells, blocks);
  if (cache.size > 200000) cache.clear();
  cache.set(key, masks);
  return masks;
}

// ---- propagation ----------------------------------------------------------
// Grid stored flat, width W, height H. Lines: rows 0..H-1, cols H..H+W-1.
// Runs line solving to a fixed point; returns 'solved' | 'stuck' | 'contra'.
function propagate(g, W, H, rowClues, colClues, dirty, cache) {
  const lineCells = (li) => {
    const out = [];
    if (li < H) { const r = li; for (let c = 0; c < W; c++) out.push(g[r * W + c]); }
    else { const c = li - H; for (let r = 0; r < H; r++) out.push(g[r * W + c]); }
    return out;
  };
  while (dirty.size > 0) {
    const li = dirty.values().next().value;
    dirty.delete(li);
    const isRow = li < H;
    const cells = lineCells(li);
    const masks = cachedMasks(cells, isRow ? rowClues[li] : colClues[li - H], cache);
    if (masks === null) return 'contra';
    const len = isRow ? W : H;
    for (let i = 0; i < len; i++) {
      const idx = isRow ? li * W + i : i * W + (li - H);
      if (g[idx] === UNKNOWN && masks[i] !== 3) {
        g[idx] = masks[i] === 1 ? FILLED : EMPTY;
        dirty.add(isRow ? H + i : i); // only the crossing line gains new info
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allDirty(W, H) {
  const s = new Set();
  for (let i = 0; i < W + H; i++) s.add(i);
  return s;
}

function countUnknown(g) {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) n++;
  return n;
}

// Candidate cells for probing/branching: unknown cells on the frontier
// (next to a known cell), ordered by fewest unknowns in their row + column.
function frontierCells(g, W, H, cap) {
  const rowUnk = new Array(H).fill(0), colUnk = new Array(W).fill(0);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (g[r * W + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; }
  const out = [];
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const idx = r * W + c;
      if (g[idx] !== UNKNOWN) continue;
      const near =
        (r > 0 && g[idx - W] !== UNKNOWN) || (r < H - 1 && g[idx + W] !== UNKNOWN) ||
        (c > 0 && g[idx - 1] !== UNKNOWN) || (c < W - 1 && g[idx + 1] !== UNKNOWN);
      if (near) out.push([rowUnk[r] + colUnk[c], idx]);
    }
  }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return out.slice(0, cap).map((p) => p[1]);
}

// A priori fill probability of a cell from its two lines:
// (blocks still to place) / (unknowns), averaged over row and column.
function fillProb(g, W, H, rowClues, colClues, idx) {
  const r = (idx / W) | 0, c = idx % W;
  const est = (lineIdx, isRow) => {
    const clue = isRow ? rowClues[lineIdx] : colClues[lineIdx];
    let need = 0;
    for (const b of clue) need += b;
    let filled = 0, unk = 0;
    const len = isRow ? W : H;
    for (let i = 0; i < len; i++) {
      const v = isRow ? g[lineIdx * W + i] : g[i * W + lineIdx];
      if (v === FILLED) filled++;
      else if (v === UNKNOWN) unk++;
    }
    return unk === 0 ? 0.5 : (need - filled) / unk;
  };
  return (est(r, true) + est(c, false)) / 2;
}

// ---- probing --------------------------------------------------------------
// One probing round over the given candidate cells. For each cell both
// values are tried on a copy and propagated. Outcomes used by the caller:
//  - 'solved': a probe reached a full solution (grid in .grid)
//  - 'forced': at least one cell value is proven (grid = input + proofs,
//    already propagated); caller continues without branching
//  - 'branch': nothing proven; .cell/.value/.grid describe the probe that
//    resolved the most cells, to try first; the caller branches on it
//  - 'contra': the input grid itself is contradictory (cannot happen when
//    the caller propagated first)
//  - 'dry': budget ran out mid-round
function probeRound(g, W, H, rowClues, colClues, cache, budget, cap, candidates) {
  let best = null; // {idx, value, grid, unk}
  const agreements = new Int8Array(g.length).fill(-1); // -1 none, else agreed value
  let agreedInit = false;
  for (const idx of candidates) {
    if (budget.used >= budget.cap) return { kind: 'dry' };
    const r = (idx / W) | 0, c = idx % W;
    const results = [];
    for (const v of [FILLED, EMPTY]) {
      budget.used++;
      const trial = Int8Array.from(g);
      trial[idx] = v;
      const st = propagate(trial, W, H, rowClues, colClues, new Set([r, H + c]), cache);
      results.push({ v, st, grid: trial });
      if (st === 'solved') return { kind: 'solved', grid: trial };
    }
    const [a, b] = results;
    if (a.st === 'contra' && b.st === 'contra') return { kind: 'contra' };
    if (a.st === 'contra' || b.st === 'contra') {
      const good = a.st === 'contra' ? b : a;
      const out = Int8Array.from(good.grid);
      const st = propagate(out, W, H, rowClues, colClues, allDirty(W, H), cache);
      if (st === 'solved') return { kind: 'solved', grid: out };
      return { kind: 'forced', grid: out };
    }
    // Neither contradicts: cells both branches agree on are forced.
    if (!agreedInit) { agreements.fill(-1); agreedInit = true; }
    for (let i = 0; i < g.length; i++) {
      if (a.grid[i] !== b.grid[i]) agreements[i] = -2;
      else if (agreements[i] === -1) agreements[i] = a.grid[i];
    }
    const unk = countUnknown(a.grid);
    if (best === null || unk < best.unk) best = { idx, value: a.v, grid: a.grid, unk };
    const unkB = countUnknown(b.grid);
    if (unkB < best.unk) best = { idx, value: b.v, grid: b.grid, unk: unkB };
  }
  if (agreedInit) {
    let any = false;
    const out = Int8Array.from(g);
    for (let i = 0; i < g.length; i++) {
      if (out[i] === UNKNOWN && (agreements[i] === FILLED || agreements[i] === EMPTY)) { out[i] = agreements[i]; any = true; }
    }
    if (any) {
      const st = propagate(out, W, H, rowClues, colClues, allDirty(W, H), cache);
      if (st === 'solved') return { kind: 'solved', grid: out };
      if (st === 'stuck') return { kind: 'forced', grid: out };
      return { kind: 'contra' };
    }
  }
  if (best !== null) return { kind: 'branch', cell: best.idx, value: best.value, grid: best.grid };
  return { kind: 'dry' };
}

// ---- search ---------------------------------------------------------------
// Recursive: propagate, probe, branch on the best probe (or, when probing
// is not affordable, on the most constrained frontier cell with the more
// likely value first). Budget counts propagations.
function search(g, W, H, rowClues, colClues, cache, budget, probeCap) {
  let st = propagate(g, W, H, rowClues, colClues, allDirty(W, H), cache);
  if (st === 'solved') return g;
  if (st === 'contra') return null;
  let cur = g;
  while (budget.used < budget.cap) {
    const unk = countUnknown(cur);
    if (unk > 12 && budget.used < budget.cap) {
      const candidates = frontierCells(cur, W, H, probeCap);
      if (candidates.length === 0) break;
      const res = probeRound(cur, W, H, rowClues, colClues, cache, budget, probeCap, candidates);
      if (res.kind === 'solved') return res.grid;
      if (res.kind === 'contra') return null;
      if (res.kind === 'forced') { cur = res.grid; continue; }
      if (res.kind === 'branch') {
        // Try the best probe's grid first; on failure retry with the
        // probed cell set to the opposite value.
        const sub = search(res.grid, W, H, rowClues, colClues, cache, budget, probeCap);
        if (sub !== null) return sub;
        if (budget.used >= budget.cap) return cur;
        const alt = Int8Array.from(cur);
        alt[res.cell] = res.value === FILLED ? EMPTY : FILLED;
        const r = (res.cell / W) | 0, c = res.cell % W;
        const stAlt = propagate(alt, W, H, rowClues, colClues, new Set([r, H + c]), cache);
        if (stAlt === 'solved') return alt;
        if (stAlt === 'contra') return null;
        cur = alt;
        continue;
      }
      break; // 'dry'
    }
    break;
  }
  // Plain DFS fallback / finish: branch on the most constrained cell.
  const stack = [cur];
  while (stack.length > 0) {
    if (budget.used >= budget.cap) return cur;
    const node = stack.pop();
    budget.used++;
    const candidates = frontierCells(node, W, H, 1);
    let cell = candidates.length > 0 ? candidates[0] : -1;
    if (cell < 0) {
      for (let i = 0; i < node.length; i++) if (node[i] === UNKNOWN) { cell = i; break; }
    }
    if (cell < 0) return node;
    const p = fillProb(node, W, H, rowClues, colClues, cell);
    const order = p >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    const r = (cell / W) | 0, c = cell % W;
    for (let t = order.length - 1; t >= 0; t--) {
      const next = Int8Array.from(node);
      next[cell] = order[t];
      const s2 = propagate(next, W, H, rowClues, colClues, new Set([r, H + c]), cache);
      if (s2 === 'solved') return next;
      if (s2 === 'stuck') stack.push(next);
    }
  }
  return cur;
}

function solvePuzzle(W, H, rowClues, colClues, budgetCap, probeCap) {
  const cache = new Map();
  const budget = { used: 0, cap: budgetCap };
  const g = new Int8Array(W * H);
  const out = search(g, W, H, rowClues, colClues, cache, budget, probeCap);
  return out === null ? g : out;
}

// Verify a completed grid against the clues (cheap safety net).
function cluesOfLine(line) {
  const out = [];
  let run = 0;
  for (const v of line) {
    if (v === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function verify(g, W, H, rowClues, colClues) {
  for (let r = 0; r < H; r++) {
    const line = [];
    for (let c = 0; c < W; c++) line.push(g[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== rowClues[r].length || cl.some((v, i) => v !== rowClues[r][i])) return false;
  }
  for (let c = 0; c < W; c++) {
    const line = [];
    for (let r = 0; r < H; r++) line.push(g[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== colClues[c].length || cl.some((v, i) => v !== colClues[c][i])) return false;
  }
  return true;
}

// ---- main -----------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function capsFor(side) {
  if (side <= 25) return { budget: 3000, probes: 200 };
  if (side <= 30) return { budget: 6000, probes: 300 };
  if (side <= 50) return { budget: 30000, probes: 500 };
  return { budget: 25000, probes: 300 };
}

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [W, H] = lines[0].split(' ').map(Number);
  const parseClue = (s) => (s.trim() === '0' || s.trim() === '' ? [] : s.trim().split(' ').map(Number));
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  const caps = capsFor(Math.max(W, H));
  const solved = solvePuzzle(W, H, rowClues, colClues, caps.budget, caps.probes);
  const rows = [];
  for (let r = 0; r < H; r++) {
    let row = '';
    for (let c = 0; c < W; c++) row += solved[r * W + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
