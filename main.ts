// Nonogram solver.
//
// Pipeline per puzzle: exact line analysis by dynamic programming, driven
// to a fixed point (propagation); then probing rounds — tentatively set an
// unknown cell, propagate both ways, and keep what both branches agree on
// (plus the forced value when one branch contradicts); then a depth-first
// search with propagation over whatever ambiguous core remains.
//
// Deterministic by construction: no clock is ever read. Every loop is
// bounded by counters of work (line analyses, probes, search nodes), so two
// runs on the same set produce byte-identical output, and the whole set
// stays well inside the wall budget even on a slower machine.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((s) => s.trim().length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]!));
  return { width, height, rows, cols };
}

// Work counter: every line analysis anywhere in the run adds one. Budgets
// below are expressed in these units (and in probes / search nodes), never
// in time.
let workUsed = 0;

// Analyse one line against its clue. Returns ok=false when no placement of
// the blocks is consistent with the known cells; otherwise `out` holds, per
// cell, FILLED/EMPTY when every consistent placement agrees, else UNKNOWN.
// F[pos][j] / G[pos][j] are the forward/backward feasibility tables: the
// prefix [0, pos) / suffix [pos, n) can hold the first j / the last m-j
// blocks, with cell pos-1 (if any) a separator.
export function analyzeLine(
  cells: Int8Array,
  clue: number[],
): { ok: boolean; out: Int8Array } {
  workUsed++;
  const n = cells.length;
  const m = clue.length;
  const out = new Int8Array(n);
  // Prefix counts of known-empty cells, for O(1) "span contains an empty".
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++)
    emptyPref[i + 1] = emptyPref[i]! + (cells[i] === EMPTY ? 1 : 0);
  const spanHasEmpty = (a: number, b: number): boolean =>
    emptyPref[b]! - emptyPref[a]! > 0;

  const W = m + 1;
  const F = new Uint8Array((n + 2) * W);
  const G = new Uint8Array((n + 2) * W);
  F[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= m; j++) {
      if (!F[pos * W + j]) continue;
      if (pos < n && cells[pos] !== FILLED) F[(pos + 1) * W + j] = 1;
      if (j < m) {
        const end = pos + clue[j]!;
        if (
          end <= n &&
          !spanHasEmpty(pos, end) &&
          (end === n || cells[end] !== FILLED)
        ) {
          F[(end + 1) * W + (j + 1)] = 1;
        }
      }
    }
  }
  G[n * W + m] = 1;
  G[(n + 1) * W + m] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = 0; j <= m; j++) {
      let v = 0;
      if (cells[pos] !== FILLED && G[(pos + 1) * W + j]) v = 1;
      if (!v && j < m) {
        const end = pos + clue[j]!;
        if (
          end <= n &&
          !spanHasEmpty(pos, end) &&
          (end === n || cells[end] !== FILLED) &&
          G[(end + 1) * W + (j + 1)]
        ) {
          v = 1;
        }
      }
      G[pos * W + j] = v!;
    }
  }
  if (!F[n * W + m] && !F[(n + 1) * W + m]) return { ok: false, out };

  // Which cells can some consistent placement cover? Mark every placeable
  // block span with a difference array: block j at [s, end) is placeable
  // when the prefix before it and the suffix after its separator check out.
  const cover = new Int32Array(n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!F[s * W + j]) continue;
      const end = s + len;
      if (spanHasEmpty(s, end)) continue;
      if (end < n && cells[end] === FILLED) continue;
      if (!G[(end + 1) * W + (j + 1)]) continue;
      cover[s]!++;
      cover[end]!--;
    }
  }

  let covered = 0;
  for (let c = 0; c < n; c++) {
    covered += cover[c]!;
    const canFill = covered > 0;
    // Cell c can be empty when some split j has the first j blocks placed
    // in [0, c] with cell c as the separator after them (state F[c + 1][j])
    // and the remaining blocks in [c + 1, n) (state G[c + 1][j]).
    let canEmpty = false;
    if (cells[c] !== FILLED) {
      for (let j = 0; j <= m; j++) {
        if (F[(c + 1) * W + j] && G[(c + 1) * W + j]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return { ok: false, out };
    out[c] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : UNKNOWN;
  }
  return { ok: true, out };
}

// Propagate line deductions to a fixed point. Mutates grid; false on
// contradiction. `seeds` limits the initial work queue to those line ids
// (rows 0..height-1, then columns height..height+width-1); omit for all.
function propagate(p: Puzzle, grid: Int8Array, seeds?: number[]): boolean {
  const { width: Wd, height: Ht } = p;
  const inQ = new Uint8Array(Ht + Wd);
  const queue: number[] = [];
  const push = (id: number): void => {
    if (!inQ[id]) {
      queue.push(id);
      inQ[id] = 1;
    }
  };
  if (seeds) {
    for (const id of seeds) push(id);
  } else {
    for (let r = 0; r < Ht; r++) push(r);
    for (let c = 0; c < Wd; c++) push(Ht + c);
  }
  const buf = new Int8Array(Math.max(Wd, Ht));
  while (queue.length > 0) {
    const id = queue.pop()!;
    inQ[id] = 0;
    const isRow = id < Ht;
    const idx = isRow ? id : id - Ht;
    const n = isRow ? Wd : Ht;
    const clue = isRow ? p.rows[idx]! : p.cols[idx]!;
    for (let i = 0; i < n; i++)
      buf[i] = isRow ? grid[idx * Wd + i]! : grid[i * Wd + idx]!;
    const res = analyzeLine(buf.subarray(0, n), clue);
    if (!res.ok) return false;
    for (let i = 0; i < n; i++) {
      const want = res.out[i]!;
      if (want === UNKNOWN) continue;
      const at = isRow ? idx * Wd + i : i * Wd + idx;
      if (grid[at] === UNKNOWN) {
        grid[at] = want;
        push(isRow ? Ht + i : i);
      } else if (grid[at] !== want) {
        return false;
      }
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (const v of grid) if (v === UNKNOWN) n++;
  return n;
}

// One probing pass: for each unknown cell (row-major), propagate both of
// its values on copies of the grid. A branch that contradicts fixes the
// cell to the other value; cells both branches agree on are forced too.
// Returns how many cells this pass fixed. Stops early once `probeCap`
// probes were spent.
function probePass(
  p: Puzzle,
  grid: Int8Array,
  probeCap: number,
  spent: { probes: number },
): number {
  const W = p.width;
  const H = p.height;
  let fixed = 0;
  for (let idx = 0; idx < grid.length; idx++) {
    if (grid[idx] !== UNKNOWN) continue;
    if (spent.probes >= probeCap) break;
    spent.probes++;
    const r = Math.floor(idx / W);
    const c = idx % W;
    const g1 = grid.slice();
    g1[idx] = FILLED;
    const ok1 = propagate(p, g1, [r, H + c]);
    const g2 = grid.slice();
    g2[idx] = EMPTY;
    const ok2 = propagate(p, g2, [r, H + c]);
    if (!ok1 && !ok2) return fixed; // inconsistent state; caller falls back
    if (!ok1 || !ok2) {
      grid[idx] = !ok1 ? EMPTY : FILLED;
      propagate(p, grid, [r, H + c]);
      fixed++;
      continue;
    }
    const seeds = new Set<number>();
    let changed = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g2[i]) {
        grid[i] = g1[i]!;
        seeds.add(Math.floor(i / W));
        seeds.add(H + (i % W));
        changed++;
      }
    }
    if (changed > 0) {
      propagate(p, grid, [...seeds]);
      fixed += changed;
    }
  }
  return fixed;
}

class BudgetOut extends Error {}

// Depth-first search with propagation over the remaining ambiguous core.
// Branches on the unknown cell whose row and column hold the fewest
// unknowns left: a wrong guess there contradicts soonest.
function dfsFinish(
  p: Puzzle,
  grid: Int8Array,
  nodeBudget: number,
): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const st = { nodes: 0 };
  const rec = (g: Int8Array): Int8Array | null => {
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let r = 0; r < H; r++)
      for (let c = 0; c < W; c++)
        if (g[r * W + c] === UNKNOWN) {
          rowU[r]!++;
          colU[c]!++;
        }
    let best = -1;
    let bestScore = Infinity;
    for (let r = 0; r < H; r++) {
      if (rowU[r] === 0) continue;
      for (let c = 0; c < W; c++) {
        if (g[r * W + c] !== UNKNOWN) continue;
        const s = rowU[r]! + colU[c]!;
        if (s < bestScore) {
          bestScore = s;
          best = r * W + c;
        }
      }
    }
    if (best === -1) return g;
    if (++st.nodes > nodeBudget) throw new BudgetOut();
    const r = Math.floor(best / W);
    const c = best % W;
    for (const v of [FILLED, EMPTY]) {
      const next = g.slice();
      next[best] = v;
      if (propagate(p, next, [r, H + c])) {
        const res = rec(next);
        if (res) return res;
      }
    }
    return null;
  };
  try {
    return rec(grid);
  } catch (e) {
    if (e instanceof BudgetOut) return null;
    throw e;
  }
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const runs = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const v of cells) {
      if (v === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < p.height; r++) {
    const line: number[] = [];
    for (let c = 0; c < p.width; c++) line.push(grid[r * p.width + c]!);
    if (!same(runs(line), p.rows[r]!)) return false;
  }
  for (let c = 0; c < p.width; c++) {
    const line: number[] = [];
    for (let r = 0; r < p.height; r++) line.push(grid[r * p.width + c]!);
    if (!same(runs(line), p.cols[c]!)) return false;
  }
  return true;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const area = p.width * p.height;
  const grid = new Int8Array(area);
  if (!propagate(p, grid)) return grid.fill(EMPTY);
  // Set-level safety valve: once the run's total line analyses pass the
  // ceiling, later puzzles settle for propagation alone, so the set as a
  // whole can never approach the wall even on a much slower machine.
  const rich = workUsed < 2_000_000;
  // Probing rounds. A pass that fixes very little on a still-huge unknown
  // set is a bad buy, so stop probing then and leave the work to the search.
  const spent = { probes: 0 };
  const probeCap = rich ? 6 * area : 0;
  while (countUnknown(grid) > 0 && spent.probes < probeCap) {
    const before = countUnknown(grid);
    const fixed = probePass(p, grid, probeCap, spent);
    if (fixed === 0) break;
    if (before > 800 && fixed < Math.max(2, Math.floor(before / 200))) break;
  }
  if (countUnknown(grid) === 0) {
    if (verify(p, grid)) return grid;
  } else if (rich) {
    // A large remaining core is beyond this search; only spend real effort
    // when probing has already shrunk the puzzle to a tractable core.
    const unk = countUnknown(grid);
    const dfsBudget = unk <= 400 ? 60000 : unk <= 800 ? 8000 : 0;
    const solved = dfsBudget > 0 ? dfsFinish(p, grid, dfsBudget) : null;
    if (solved && verify(p, solved)) return solved;
  }
  // Best effort: propagate once more and fill the rest empty, so the
  // instance is at least answered in format.
  const partial = new Int8Array(area);
  propagate(p, partial);
  for (let i = 0; i < partial.length; i++)
    if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return partial;
}

const isMain =
  process.argv[1] !== undefined &&
  import.meta.url === new URL('file://' + process.argv[1]).href;
if (isMain) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(p);
    const lines: string[] = [];
    for (let r = 0; r < p.height; r++) {
      let s = '';
      for (let c = 0; c < p.width; c++)
        s += grid[r * p.width + c] === FILLED ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}
