// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
//
// Strategy (written from scratch for this entry):
//   1. Exact line solving: a forward/backward DP over each row/column finds
//      every cell that all clue-consistent placements agree on, propagated to
//      a fixed point over the whole grid.
//   2. Probing: every still-unknown cell is tried both ways (with propagation
//      on a copy); a value that contradicts is ruled out, and cells both
//      trials agree on are kept. Repeated until a full pass moves nothing.
//   3. Belief propagation (the stage that cracks the large, loose instances
//      pure line solving cannot finish): every cell sits in exactly two line
//      factors (its row and its column), so messages between factors are
//      computed exactly by a weighted forward/backward line DP in log space,
//      with the other factor's log-odds as weights and the cell's own
//      incoming message divided back out (standard loopy BP). After a few
//      dozen sweeps almost every cell is confidently decided.
//   4. Decimation + guided search: cells whose total belief exceeds a
//      threshold are fixed (most conservative threshold first, with the
//      pre-decimation grid restored whenever a threshold leads to a
//      contradiction or a failed search), the residual is probed, and an
//      exact depth-first search finishes it, branching on the cells the
//      beliefs are most confident about and trying the believed value first.
//      Without beliefs the search branches on the cell that the exact
//      placement marginals of the most constrained line split most evenly.
//
// Determinism: every stage is budgeted in counted DP cells, never in
// wall-clock time, and no clock, randomness or environment value influences
// any decision, so two runs write identical bytes. A puzzle that exhausts
// its budget is still answered with its partial grid in the stated format
// (0 points for that instance, but the entry stays "passed").
//
// Speed: all DPs reuse preallocated scratch buffers (each DP is a leaf call,
// never re-entered), and work is counted in the DP cells the solver actually
// touches, so the budget tracks wall time on any machine.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, in counted DP cells (a line solve of length L with k blocks
// costs about (k+1)*(L+1) cells). The whole set shares WORK_TOTAL_CAP; each
// puzzle gets an equal share of what remains, capped per puzzle, so one hard
// puzzle cannot starve the rest of the set. The cap is set so that even the
// pathological case (every puzzle burning its full share) finishes well
// inside the 60 s wall on a sandbox several times slower than this machine;
// the practice set uses under half of it.
const WORK_TOTAL_CAP = 400000000;
const WORK_PER_PUZZLE_CAP = 170000000;
const WORK_MIN_SHARE = 2000000;
// Phase sub-budgets (counted work) inside one puzzle.
const PROBE_FAST_BUDGET = 50000000;
const FAST_SEARCH_BUDGET = 25000000;
const BP_BUDGET = 55000000;
const LADDER_PROBE_BUDGET = 40000000;
const LADDER_SEARCH_BUDGET = 40000000;

// Largest line / clue count any instance can hold (tiers top out at 70 a side).
const SCRATCH_L = 128;
const SCRATCH_K = 128;

// Shared line-DP scratch. solveLine is a leaf function, called strictly one
// at a time, so one set of buffers is safe; it also avoids millions of
// throwaway allocations, which dominated the runtime before.
const _emptyBefore = new Int32Array(SCRATCH_L + 1);
const _filledBefore = new Int32Array(SCRATCH_L + 1);
const _fwd = new Uint8Array((SCRATCH_K + 1) * (SCRATCH_L + 1));
const _bwd = new Uint8Array((SCRATCH_K + 1) * (SCRATCH_L + 2));
const _canEmpty = new Uint8Array(SCRATCH_L);
const _fillMark = new Int32Array(SCRATCH_L + 1);
// Shared propagation buffers (propagate is likewise never re-entered).
const _rowBuf = new Int8Array(SCRATCH_L);
const _rowOut = new Int8Array(SCRATCH_L);
const _colBuf = new Int8Array(SCRATCH_L);
const _colOut = new Int8Array(SCRATCH_L);
const _dr = new Uint8Array(SCRATCH_L);
const _dc = new Uint8Array(SCRATCH_L);

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const dims = lines[0].trim().split(/\s+/).map(Number);
  const W = dims[0];
  const H = dims[1];
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

// One line solved exactly: `line` (cells) against `clue`. Writes the cells every
// clue-consistent arrangement agrees on into `out` (known cells are copied as
// they are) and returns true, or returns false when no arrangement fits.
// `work` counts the DP cells touched.
function solveLine(line, clue, out, work) {
  const L = line.length;
  const k = clue.length;
  if (work) work[0] += (k + 1) * (L + 1);
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j * (L+1) + i]: blocks 0..j-1 fit in [0, i).
  const W1 = L + 1;
  const fwd = _fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * (L+2) + i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  const bwd = _bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  bwd[k * W2 + L + 1] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some split puts no block over c. fillMark: difference array
  // over the cells some valid block placement covers.
  const canEmpty = _canEmpty;
  const fillMark = _fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) continue;
    canEmpty[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const W = puzzle.W;
  const H = puzzle.H;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), puzzle.cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). `work` is a
// one-element array holding the counted work units spent so far; `limit` is
// the work budget. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(puzzle, grid, work, limit, dirtyRows, dirtyCols) {
  const W = puzzle.W;
  const H = puzzle.H;
  const rowDirty = dirtyRows || _dr;
  const colDirty = dirtyCols || _dc;
  if (!dirtyRows) {
    rowDirty.fill(0, 0, H);
    for (let y = 0; y < H; y++) rowDirty[y] = 1;
  }
  if (!dirtyCols) {
    colDirty.fill(0, 0, W);
    for (let x = 0; x < W; x++) colDirty[x] = 1;
  }
  const rowBuf = _rowBuf;
  const rowOut = _rowOut;
  const colBuf = _colBuf;
  const colOut = _colOut;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(rowBuf.subarray(0, W), puzzle.rows[y], rowOut.subarray(0, W), work)) return 'contradiction';
      if (work[0] > limit) return 'budget';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(colBuf.subarray(0, H), puzzle.cols[x], colOut.subarray(0, H), work)) return 'contradiction';
      if (work[0] > limit) return 'budget';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// Probing on `grid` (changed in place): propagate, then try every unknown
// cell both ways on copies; a value that contradicts is ruled out, cells both
// trials agree on are kept. Repeats until a full pass moves nothing. Returns
// the same status strings as propagate.
function probe(puzzle, grid, work, limit) {
  const W = puzzle.W;
  const H = puzzle.H;
  let status = propagate(puzzle, grid, work, limit, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work[0] > limit) return 'budget';
      const trialResults = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        _dr.fill(0, 0, H);
        _dc.fill(0, 0, W);
        _dr[(cell / W) | 0] = 1;
        _dc[cell % W] = 1;
        const s = propagate(puzzle, g, work, limit, _dr, _dc);
        trialResults.push({ grid: g, status: s });
        if (work[0] > limit) return 'budget';
      }
      const a = trialResults[0];
      const b = trialResults[1];
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(puzzle, grid, work, limit, null, null);
          if (s !== 'stuck') return s;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Exact placement marginals of one line: for every cell, the number of
// clue-consistent placements that fill it (counts capped at CAPF), plus the
// total number of placements. Same forward/backward shape as solveLine, but
// accumulating counts instead of booleans.
const CAPF = 1e15;
const _fwdf = new Float64Array((SCRATCH_K + 1) * (SCRATCH_L + 1));
const _bwdf = new Float64Array((SCRATCH_K + 1) * (SCRATCH_L + 2));
const _fillf = new Float64Array(SCRATCH_L);
function lineMarginals(line, clue, work) {
  const L = line.length;
  const k = clue.length;
  if (work) work[0] += 2 * (k + 1) * (L + 1);
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = _fwdf;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ways = 0;
      if (line[i - 1] !== FILLED) ways += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) ways += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) ways += fwd[prev + s - 1];
      }
      fwd[base + i] = ways > CAPF ? CAPF : ways;
    }
  }
  const total = fwd[k * W1 + L];
  const W2 = L + 2;
  const bwd = _bwdf;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  bwd[k * W2 + L + 1] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ways = 0;
      if (line[i] !== FILLED) ways += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) ways += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) ways += bwd[next + e + 1];
      }
      bwd[base + i] = ways > CAPF ? CAPF : ways;
    }
  }
  const fill = _fillf;
  for (let c = 0; c < L; c++) fill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        left = fwd[prev + s - 1];
      }
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L || line[e] === FILLED) continue;
        right = bwd[next + e + 1];
      }
      if (right === 0) continue;
      const w = left * right;
      const add = w > CAPF ? CAPF : w;
      for (let c = s; c < e; c++) fill[c] += add;
    }
  }
  return { total, fill };
}

// Exact depth-first search. Propagates at every node, then branches on one
// cell: with a belief guide (from belief propagation) it takes the unknown
// cell in the sparsest lines that the guide is most confident about and
// tries the believed value first; without a guide it takes the cell that
// the exact placement marginals of the most constrained line split most
// evenly, majority value first. Returns the solved grid or null.
function search(puzzle, grid, work, limit, dirtyRows, dirtyCols, guide) {
  const W = puzzle.W;
  const H = puzzle.H;
  const status = propagate(puzzle, grid, work, limit, dirtyRows, dirtyCols);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  if (work[0] > limit) return null;
  const lineStats = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) lineStats.push([n, 1, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) lineStats.push([n, 0, x]);
  }
  lineStats.sort((a, b) => a[0] - b[0]);
  let branch = null;
  if (guide) {
    // Belief-guided branching: among the sparsest lines' unknown cells,
    // take the one the guide is most confident about.
    let bestAbs = 0.75;
    const gtries = Math.min(lineStats.length, 12);
    for (let t = 0; t < gtries; t++) {
      const isRow = lineStats[t][1] === 1;
      const index = lineStats[t][2];
      const len = isRow ? W : H;
      for (let c = 0; c < len; c++) {
        const cell = isRow ? index * W + c : c * W + index;
        if (grid[cell] !== UNKNOWN) continue;
        const a = Math.abs(guide[cell]);
        if (a > bestAbs) {
          bestAbs = a;
          branch = { total: 0, cell, fillFirst: guide[cell] > 0 };
        }
      }
    }
  }
  if (!branch) {
    const tries = Math.min(lineStats.length, 12);
    for (let t = 0; t < tries; t++) {
      const isRow = lineStats[t][1] === 1;
      const index = lineStats[t][2];
      const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
      const len = isRow ? W : H;
      const buf = isRow ? _rowBuf : _colBuf;
      if (isRow) {
        for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
      } else {
        for (let y = 0; y < H; y++) buf[y] = grid[y * W + index];
      }
      const { total, fill } = lineMarginals(buf.subarray(0, len), clue, work);
      if (work[0] > limit) return null;
      if (total < 2) continue;
      if (branch && total >= branch.total) continue;
      let cellPos = -1;
      let cellScore = -1;
      for (let c = 0; c < len; c++) {
        if (buf[c] !== UNKNOWN) continue;
        const s = Math.min(fill[c], total - fill[c]);
        if (s > cellScore) {
          cellScore = s;
          cellPos = c;
        }
      }
      if (cellPos < 0) continue;
      branch = {
        total,
        cell: isRow ? index * W + cellPos : cellPos * W + index,
        fillFirst: fill[cellPos] * 2 >= total,
      };
      if (total <= 3) break;
    }
  }
  if (!branch) {
    // Fallback: first unknown cell of the sparsest line.
    if (lineStats.length === 0) return null;
    const isRow = lineStats[0][1] === 1;
    const index = lineStats[0][2];
    let cell = -1;
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[index * W + x] === UNKNOWN) { cell = index * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + index] === UNKNOWN) { cell = y * W + index; break; }
    }
    if (cell < 0) return null;
    branch = { total: 0, cell, fillFirst: true };
  }
  const cell = branch.cell;
  const cy = (cell / W) | 0;
  const cx = cell % W;
  const order = branch.fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    _dr.fill(0, 0, H);
    _dc.fill(0, 0, W);
    _dr[cy] = 1;
    _dc[cx] = 1;
    const solved = search(puzzle, g, work, limit, _dr, _dc, guide);
    if (solved) return solved;
    if (work[0] > limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Belief propagation.
//
// Every cell belongs to exactly two line factors (its row and its column).
// A factor's message to a cell is the cell's marginal under that line's clue,
// computed exactly by a weighted forward/backward DP in log space where each
// unknown cell's fill/empty weights come from the other factor's current
// log-odds message; dividing the incoming message back out (in log-odds)
// gives the outgoing one. Messages are damped. Known cells enter as hard
// constraints. This is a leaf computation on scratch buffers, like the DPs
// above, and was verified cell-for-cell against brute-force enumeration.
// ---------------------------------------------------------------------------
const NEG = -1e30;
const _bpEmptyB = new Int32Array(SCRATCH_L + 1);
const _bpFilledB = new Int32Array(SCRATCH_L + 1);
const _bpFwd = new Float64Array((SCRATCH_K + 1) * (SCRATCH_L + 2));
const _bpBwd = new Float64Array((SCRATCH_K + 1) * (SCRATCH_L + 2));
const _bpLogFill = new Float64Array(SCRATCH_L + 1);
const _bpLogEmpty = new Float64Array(SCRATCH_L + 1);
const _bpFill = new Float64Array(SCRATCH_L);
const _bpOut = new Float64Array(SCRATCH_L);
const _bpLine = new Int8Array(SCRATCH_L);
const _bpW = new Float64Array(SCRATCH_L);

const clampOdds = (v) => (v < -30 ? -30 : v > 30 ? 30 : v);
function lse2(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Log-odds marginals of one line under per-cell log-odds weights `wLog`
// (weight for filling an unknown cell; known cells are hard constraints).
// Returns _bpOut, or null when no placement satisfies the hard constraints.
function lineMarginalLog(line, clue, wLog) {
  const L = line.length;
  const k = clue.length;
  _bpEmptyB[0] = 0;
  _bpFilledB[0] = 0;
  for (let i = 0; i < L; i++) {
    _bpEmptyB[i + 1] = _bpEmptyB[i] + (line[i] === EMPTY ? 1 : 0);
    _bpFilledB[i + 1] = _bpFilledB[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => _bpEmptyB[b] - _bpEmptyB[a] === 0;
  const noFilled = (a, b) => _bpFilledB[b] - _bpFilledB[a] === 0;
  const logFill = _bpLogFill;
  const logEmpty = _bpLogEmpty;
  for (let i = 0; i < L; i++) {
    const w = wLog[i];
    const lf = -Math.log1p(Math.exp(-w));
    const le = -Math.log1p(Math.exp(w));
    logFill[i + 1] = logFill[i] + (line[i] === UNKNOWN ? lf : 0);
    logEmpty[i + 1] = logEmpty[i] + (line[i] === UNKNOWN ? le : 0);
  }
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = _bpFwd;
  const bwd = _bpBwd;
  fwd.fill(NEG, 0, (k + 1) * W1);
  bwd.fill(NEG, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? logEmpty[i] : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let best = NEG;
      if (line[i - 1] !== FILLED && fwd[base + i - 1] !== NEG) {
        best = lse2(best, fwd[base + i - 1] + (logEmpty[i] - logEmpty[i - 1]));
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const bw = logFill[i] - logFill[s];
        if (j === 1) {
          if (fwd[s] !== NEG) best = lse2(best, fwd[s] + bw);
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] !== NEG) {
          best = lse2(best, fwd[prev + s - 1] + (logEmpty[s] - logEmpty[s - 1]) + bw);
        }
      }
      fwd[base + i] = best;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === NEG) return null;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? logEmpty[L] - logEmpty[i] : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let best = NEG;
      if (line[i] !== FILLED && bwd[base + i + 1] !== NEG) {
        best = lse2(best, bwd[base + i + 1] + (logEmpty[i + 1] - logEmpty[i]));
      }
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const bw = logFill[e] - logFill[i];
        if (j === k - 1) {
          if (bwd[k * W2 + e] !== NEG) best = lse2(best, bwd[k * W2 + e] + bw);
        } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] !== NEG) {
          best = lse2(best, bwd[next + e + 1] + (logEmpty[e + 1] - logEmpty[e]) + bw);
        }
      }
      bwd[base + i] = best;
    }
  }
  const fillLog = _bpFill;
  for (let c = 0; c < L; c++) fillLog[c] = NEG;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        left = fwd[prev + s - 1] === NEG ? NEG : fwd[prev + s - 1] + (logEmpty[s] - logEmpty[s - 1]);
      }
      if (left === NEG) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L || line[e] === FILLED) continue;
        right = bwd[next + e + 1] === NEG ? NEG : bwd[next + e + 1] + (logEmpty[e + 1] - logEmpty[e]);
      }
      if (right === NEG) continue;
      const w = left + (logFill[e] - logFill[s]) + right;
      for (let c = s; c < e; c++) fillLog[c] = lse2(fillLog[c], w);
    }
  }
  const out = _bpOut;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = 30; continue; }
    if (line[c] === EMPTY) { out[c] = -30; continue; }
    let emptyLog = NEG;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * W1 + c];
      const b = bwd[j * W2 + c + 1];
      if (a === NEG || b === NEG) continue;
      emptyLog = lse2(emptyLog, a + (logEmpty[c + 1] - logEmpty[c]) + b);
    }
    const fl = fillLog[c];
    if (fl === NEG && emptyLog === NEG) return null;
    out[c] = fl === NEG ? -30 : emptyLog === NEG ? 30 : clampOdds(fl - emptyLog);
  }
  return out;
}

// Run up to maxSweeps BP sweeps over the current grid (known cells are hard
// constraints). mR/mC hold the row/column factor messages and persist across
// calls (warm restarts). Returns false if a line's hard constraints turn out
// unsatisfiable. Stops early when beliefs have sharpened or plateaued; all
// stopping rules are functions of the beliefs and counted work only.
function runBP(puzzle, grid, mR, mC, work, limit, maxSweeps) {
  const W = puzzle.W;
  const H = puzzle.H;
  const N = W * H;
  const DAMP = 0.5;
  let prevSharp = -1;
  let done = 0;
  while (done < maxSweeps) {
    const block = Math.min(5, maxSweeps - done);
    for (let s = 0; s < block; s++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          _bpLine[x] = grid[y * W + x];
          _bpW[x] = mC[y * W + x];
        }
        work[0] += 3 * (puzzle.rows[y].length + 1) * (W + 1);
        const marg = lineMarginalLog(_bpLine.subarray(0, W), puzzle.rows[y], _bpW.subarray(0, W));
        if (!marg) return false;
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (grid[idx] !== UNKNOWN) continue;
          const msg = clampOdds(marg[x] - mC[idx]);
          mR[idx] = mR[idx] + DAMP * (msg - mR[idx]);
        }
        if (work[0] > limit) return true;
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          _bpLine[y] = grid[y * W + x];
          _bpW[y] = mR[y * W + x];
        }
        work[0] += 3 * (puzzle.cols[x].length + 1) * (H + 1);
        const marg = lineMarginalLog(_bpLine.subarray(0, H), puzzle.cols[x], _bpW.subarray(0, H));
        if (!marg) return false;
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          if (grid[idx] !== UNKNOWN) continue;
          const msg = clampOdds(marg[y] - mR[idx]);
          mC[idx] = mC[idx] + DAMP * (msg - mC[idx]);
        }
        if (work[0] > limit) return true;
      }
    }
    done += block;
    // Sharpness: fraction of unknown cells whose total belief is decisive.
    let sharp = 0;
    let unk = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      if (Math.abs(mR[i] + mC[i]) > 6) sharp++;
    }
    const frac = unk === 0 ? 1 : sharp / unk;
    if (done >= 20 && frac >= 0.995) return true;
    if (done >= 30 && prevSharp >= 0 && frac - prevSharp < 0.001) return true;
    prevSharp = frac;
  }
  return true;
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.H; y++) {
    let row = '';
    for (let x = 0; x < puzzle.W; x++) row += grid[y * puzzle.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Solve one puzzle within `budget` counted work units.
function solveOne(puzzle, budget) {
  const W = puzzle.W;
  const H = puzzle.H;
  const N = W * H;
  const work = [0];
  const grid = new Int8Array(N);
  const countUnknown = () => {
    let n = 0;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  };
  let status = propagate(puzzle, grid, work, budget, null, null);
  if (status === 'solved') return { grid, solved: true, work: work[0] };
  // Fast path: probing is decisive on small and medium residuals.
  if (status === 'stuck' && countUnknown() <= 1500) {
    status = probe(puzzle, grid, work, Math.min(budget, work[0] + PROBE_FAST_BUDGET));
    if (status === 'solved') return { grid, solved: true, work: work[0] };
  }
  // Fast unguided search for modest residuals; the loose large ones skip it
  // (belief-guided search below is far stronger there).
  if ((status === 'stuck' || status === 'budget') && countUnknown() <= 900) {
    const solved = search(puzzle, grid, work, Math.min(budget, work[0] + FAST_SEARCH_BUDGET), null, null, null);
    if (solved) return { grid: solved, solved: true, work: work[0] };
  }
  const ladderBase = grid.slice();
  // Belief-propagation path for the hard, loose instances.
  if (status !== 'contradiction' && work[0] < budget) {
    const mR = new Float64Array(N);
    const mC = new Float64Array(N);
    const guide = new Float64Array(N);
    for (let round = 0; round < 2; round++) {
      grid.set(ladderBase);
      const ok = runBP(puzzle, grid, mR, mC, work, Math.min(budget, work[0] + BP_BUDGET), round === 0 ? 45 : 25);
      if (!ok) break;
      for (let i = 0; i < N; i++) guide[i] = mR[i] + mC[i];
      for (const T of [12, 6, 3]) {
        const snap = grid.slice();
        for (let i = 0; i < N; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const b = guide[i];
          if (Math.abs(b) > T) grid[i] = b > 0 ? FILLED : EMPTY;
        }
        status = propagate(puzzle, grid, work, budget, null, null);
        if (status === 'solved') return { grid, solved: true, work: work[0] };
        if (status === 'contradiction') {
          grid.set(snap);
          continue;
        }
        if (countUnknown() <= 700) {
          probe(puzzle, grid, work, Math.min(budget, work[0] + LADDER_PROBE_BUDGET));
          status = propagate(puzzle, grid, work, budget, null, null);
          if (status === 'solved') return { grid, solved: true, work: work[0] };
          if (status === 'contradiction') {
            grid.set(snap);
            continue;
          }
        }
        const solved = search(puzzle, grid, work, Math.min(budget, work[0] + LADDER_SEARCH_BUDGET), null, null, guide);
        if (solved) return { grid: solved, solved: true, work: work[0] };
        grid.set(snap);
        if (work[0] >= budget) break;
      }
      if (work[0] >= budget) break;
    }
  }
  // Final fallback: plain exact search on the soundly deduced grid.
  grid.set(ladderBase);
  const solved = search(puzzle, grid, work, budget, null, null, null);
  if (solved) return { grid: solved, solved: true, work: work[0] };
  return { grid: ladderBase, solved: false, work: work[0] };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let totalWork = 0;
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx];
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const share = Math.floor((WORK_TOTAL_CAP - totalWork) / (ids.length - idx));
  const budget = Math.max(WORK_MIN_SHARE, Math.min(WORK_PER_PUZZLE_CAP, share));
  const { grid, work } = solveOne(puzzle, budget);
  totalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
