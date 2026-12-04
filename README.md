# Nonogram Solver

A nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty
(https://make.fun/bounty/nonogram-solver-01-run-20261202).

One run of `node main.ts` (Node 22) answers every instance in the input
directory: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` in the stated `#`/`.` grid format.

## Approach

- **Line solving by automaton DP.** For each row and column, a finite
  automaton over the clue's block placements is run forward and backward;
  cells that take the same value in every surviving placement are forced.
  Propagation iterates to a fixed point, re-solving only lines that cross a
  changed cell, with a memo cache over line states.
- **Probing.** When line logic stalls, candidate cells are probed with both
  values, each propagated: a contradiction proves the opposite value, and
  cells both branches agree on are forced too. The probe that resolves the
  most cells guides the branch when nothing is proven.
- **Guided backtracking.** Remaining ambiguity is searched depth-first,
  branching on frontier cells in the most constrained lines, trying the
  a-priori more likely value first (remaining blocks over unknown cells).
- **Deterministic budgets.** All search is budgeted in counted work
  (propagations), never by the wall clock, so two runs of the same input
  produce byte-identical outputs.

MIT licensed.
