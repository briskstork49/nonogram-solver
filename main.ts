// Nonogram solver: exact line analysis by dynamic programming, constraint
// propagation to a fixed point, then depth-first search with propagation.
// Deterministic: the search is bounded by node budgets counted in work, never
// by the clock, so two runs on the same set give byte-identical output.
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

class BudgetOut extends Error {}

interface SearchState {
  nodes: number;
  budget: number;
}

// Pick the unknown cell whose row and column hold the fewest unknowns left:
// it is the most constrained, so a wrong guess contradicts soonest.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: Wd, height: Ht } = p;
  const rowU = new Int32Array(Ht);
  const colU = new Int32Array(Wd);
  for (let r = 0; r < Ht; r++)
    for (let c = 0; c < Wd; c++)
      if (grid[r * Wd + c] === UNKNOWN) {
        rowU[r]!++;
        colU[c]!++;
      }
  let best = -1;
  let bestScore = Infinity;
  for (let r = 0; r < Ht; r++) {
    if (rowU[r] === 0) continue;
    for (let c = 0; c < Wd; c++) {
      if (grid[r * Wd + c] !== UNKNOWN) continue;
      const score = rowU[r]! + colU[c]!;
      if (score < bestScore) {
        bestScore = score;
        best = r * Wd + c;
      }
    }
  }
  return best;
}

function search(p: Puzzle, grid: Int8Array, st: SearchState): Int8Array | null {
  const branch = branchCell(p, grid);
  if (branch === -1) return grid;
  if (++st.nodes > st.budget) throw new BudgetOut();
  const r = Math.floor(branch / p.width);
  const c = branch % p.width;
  for (const v of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[branch] = v;
    if (propagate(p, next, [r, p.height + c])) {
      const solved = search(p, next, st);
      if (solved) return solved;
    }
  }
  return null;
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

function solvePuzzle(p: Puzzle, budget: number): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const st: SearchState = { nodes: 0, budget };
  try {
    if (propagate(p, grid)) {
      const solved = search(p, grid, st);
      if (solved && verify(p, solved)) return solved;
    }
  } catch (e) {
    if (!(e instanceof BudgetOut)) throw e;
  }
  // Best effort: propagate once more and fill the rest empty so the instance
  // is at least answered in format.
  const partial = new Int8Array(p.width * p.height);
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
    const area = p.width * p.height;
    const budget = 3000 + area * 10;
    const grid = solvePuzzle(p, budget);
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
