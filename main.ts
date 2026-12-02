// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
//
// Strategy (written from scratch for this entry):
//   1. Exact line solving: a forward/backward DP over each row/column finds every
//      cell that all clue-consistent placements agree on. Propagated to a fixed
//      point over the whole grid.
//   2. Probing: every still-unknown cell is tried both ways (with propagation on a
//      copy); a value that contradicts is ruled out, and cells both trials agree
//      on are kept. Repeated until a full pass moves nothing.
//   3. Depth-first search: branch on the whole line with the fewest consistent
//      placements (2..CAP), trying each placement in turn; if no line is that
//      constrained, branch on one cell of the most-constrained line. FILLED is
//      tried before EMPTY at every branch, so the search is fully deterministic.
//
// Determinism: the search is budgeted in counted cell operations, never in
// wall-clock time, and no clock, randomness or environment value influences any
// decision, so two runs write identical bytes. A puzzle that exhausts its budget
// is still answered with its partial grid in the stated format (0 points for
// that instance, but the entry stays "passed").
//
// Speed: the line DP reuses one set of scratch buffers (the DP is a leaf call,
// never re-entered), and work is counted in the DP cells the solver actually
// touches, so the budget tracks wall time on any machine.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, in counted DP cells (a line solve of length L with k blocks
// costs about (k+1)*(L+1) cells; a placement-enumeration step costs the cells
// it scans). Calibrated on the practice set: the whole set's worst case stays
// far inside the 60 s wall even on a slower sandbox, and no single puzzle may
// take more than WORK_PER_PUZZLE_CAP, so one hard puzzle cannot starve the
// rest of the set.
const WORK_PER_CELL = 60000;
const WORK_BASE = 20000000;
const WORK_PER_PUZZLE_CAP = 120000000;
const WORK_TOTAL_CAP = 300000000;
const PLACEMENT_CAP = 64;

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
// trials agree on are kept. Repeats until a full pass moves nothing.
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

// Enumerate the consistent placements of one line (as arrays of block starts),
// up to `cap` placements; returns null when there are more than `cap`.
// `work` counts the cells the enumeration scans.
function enumeratePlacements(line, clue, cap, work) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  let over = false;
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const starts = new Int32Array(k);
  const rec = (j, pos) => {
    if (over) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (work) work[0]++;
        if (line[i] === FILLED) return;
      }
      out.push(Array.from(starts));
      if (out.length > cap) over = true;
      return;
    }
    const len = clue[j];
    const last = L - minLen[j];
    for (let s = pos; s <= last; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) {
        if (work) work[0]++;
        if (line[i] === FILLED) { bad = true; break; }
      }
      if (bad) break;
      for (let i = s; i < s + len; i++) {
        if (work) work[0]++;
        if (line[i] === EMPTY) { bad = true; break; }
      }
      if (bad) continue;
      if (j + 1 < k && line[s + len] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

// Apply one placement (block starts) to a line's cells in `grid`.
function applyPlacement(grid, W, isRow, index, clue, starts) {
  if (isRow) {
    const y = index;
    for (let x = 0; x < W; x++) grid[y * W + x] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let i = 0; i < clue[j]; i++) grid[y * W + starts[j] + i] = FILLED;
    }
  } else {
    const x = index;
    const H = grid.length / W;
    for (let y = 0; y < H; y++) grid[y * W + x] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let i = 0; i < clue[j]; i++) grid[(starts[j] + i) * W + x] = FILLED;
    }
  }
}

// Depth-first search. Returns a solved grid, or null when the tree is
// exhausted (no solution down this branch) or the work budget ran out.
function search(puzzle, grid, work, limit) {
  const W = puzzle.W;
  const H = puzzle.H;
  const status = propagate(puzzle, grid, work, limit, null, null);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  if (work[0] > limit) return null;
  // Branch on the line with the fewest consistent placements (2..CAP): try
  // the most-constrained lines first, and stop looking once a line with at
  // most 3 placements turns up.
  let best = null;
  const rowBuf = _rowBuf;
  const colBuf = _colBuf;
  const consider = (isRow, index, buf, len, clue) => {
    let unknown = 0;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        buf[x] = grid[index * W + x];
        if (buf[x] === UNKNOWN) unknown++;
      }
    } else {
      for (let y = 0; y < H; y++) {
        buf[y] = grid[y * W + index];
        if (buf[y] === UNKNOWN) unknown++;
      }
    }
    if (unknown === 0) return false;
    const placements = enumeratePlacements(buf.subarray(0, len), clue, PLACEMENT_CAP, work);
    if (placements && placements.length >= 2) {
      if (!best || placements.length < best.placements.length) {
        best = { isRow, index, clue, placements };
        return placements.length <= 3;
      }
    }
    return work[0] > limit;
  };
  const rowOrder = [];
  const colOrder = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) rowOrder.push([n, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) colOrder.push([n, x]);
  }
  rowOrder.sort((a, b) => a[0] - b[0]);
  colOrder.sort((a, b) => a[0] - b[0]);
  for (const [, y] of rowOrder) {
    if (consider(true, y, rowBuf, W, puzzle.rows[y])) break;
    if (work[0] > limit) return null;
  }
  if (!best || best.placements.length > 3) {
    for (const [, x] of colOrder) {
      if (consider(false, x, colBuf, H, puzzle.cols[x])) break;
      if (work[0] > limit) return null;
    }
  }
  if (best) {
    for (const starts of best.placements) {
      const g = grid.slice();
      applyPlacement(g, W, best.isRow, best.index, best.clue, starts);
      const solved = search(puzzle, g, work, limit);
      if (solved) return solved;
      if (work[0] > limit) return null;
    }
    return null;
  }
  // No line is branchable by placement: branch on one cell of the line with
  // the fewest unknown cells, FILLED first.
  let cell = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      cell = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      cell = first;
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const solved = search(puzzle, g, work, limit);
    if (solved) return solved;
    if (work[0] > limit) return null;
  }
  return null;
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

function solveOne(puzzle, budget) {
  const work = [0];
  const grid = new Int8Array(puzzle.W * puzzle.H);
  let status = propagate(puzzle, grid, work, budget, null, null);
  if (status === 'solved') return { grid, solved: true, work: work[0] };
  if (status === 'stuck') status = probe(puzzle, grid, work, budget);
  if (status === 'solved') return { grid, solved: true, work: work[0] };
  if (status === 'stuck' || status === 'budget') {
    const solved = search(puzzle, grid, work, budget);
    if (solved) return { grid: solved, solved: true, work: work[0] };
  }
  return { grid, solved: false, work: work[0] };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let totalWork = 0;
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const cells = puzzle.W * puzzle.H;
  const budget = Math.min(
    WORK_BASE + WORK_PER_CELL * cells,
    WORK_PER_PUZZLE_CAP,
    WORK_TOTAL_CAP - totalWork,
  );
  const { grid, solved, work } = solveOne(puzzle, Math.max(budget, 1000));
  totalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
