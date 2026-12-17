# Futoshiki Blitz -- fastest inequality-grid solver.
#
# Grading runs this file once per test: the batch sits in the only
# /input/*.in file and the answer belongs in /output/<same id>.out.
# Run by hand with no /input file it falls back to stdin -> stdout,
# which is how the brief's sample command is checked locally.
#
# Search design, tuned on generated minimal-clue puzzles:
#   * each cell's candidates are a bitmask (bit v-1 means value v);
#   * a stack propagates, to a fixed point, singleton elimination in
#     the row/column and inequality bound trimming (a < b forces b
#     above a's minimum and a below b's maximum);
#   * after that, hidden singles are placed: a value that fits in a
#     single cell of some row or column goes there, then propagation
#     resumes;
#   * branching picks a fewest-candidates cell, breaking ties toward
#     the cell touched by the most inequalities, and tries values
#     from the end the inequalities favour (a cell that must stay
#     below several neighbours tries large values first).

import os
import sys

sys.setrecursionlimit(10000)

_GEOMETRY = {}


def geometry(n):
    """Peers (same row or column) and units (rows, then columns)."""
    cached = _GEOMETRY.get(n)
    if cached is None:
        peers = []
        for cell in range(n * n):
            r, c = divmod(cell, n)
            row = [r * n + j for j in range(n) if j != c]
            col = [j * n + c for j in range(n) if j != r]
            peers.append(tuple(row + col))
        units = tuple(
            [tuple(r * n + j for j in range(n)) for r in range(n)]
            + [tuple(j * n + c for j in range(n)) for c in range(n)]
        )
        cached = (tuple(peers), units)
        _GEOMETRY[n] = cached
    return cached


def solve_puzzle(n, givens, clues):
    """clues: (smaller, larger) cell pairs. Returns flat solved grid."""
    cells = n * n
    everything = (1 << n) - 1
    peers, units = geometry(n)

    # Adjacency in both directions, frozen to tuples once built;
    # a cell's weight (its inequality degree) breaks branching ties.
    above_lists = [[] for _ in range(cells)]   # above[a] must exceed a
    below_lists = [[] for _ in range(cells)]   # below[b] must stay under b
    for small, large in clues:
        above_lists[small].append(large)
        below_lists[large].append(small)
    above = [tuple(entries) for entries in above_lists]
    below = [tuple(entries) for entries in below_lists]
    weight = [len(above[cell]) + len(below[cell]) for cell in range(cells)]

    mask = [everything] * cells
    seeded = []
    for cell, value in enumerate(givens):
        if value:
            mask[cell] = 1 << (value - 1)
            seeded.append(cell)

    def cascade(dom, stack):
        """Singleton + inequality deductions until nothing shrinks."""
        while stack:
            cell = stack.pop()
            here = dom[cell]
            if not here:
                return False
            if here & (here - 1) == 0:
                for peer in peers[cell]:
                    if dom[peer] & here:
                        dom[peer] &= ~here
                        if not dom[peer]:
                            return False
                        stack.append(peer)
            if above[cell]:
                floor = (here & -here).bit_length()   # smallest candidate
                allowed = (everything << floor) & everything
                for other in above[cell]:
                    if dom[other] & ~allowed:
                        dom[other] &= allowed
                        if not dom[other]:
                            return False
                        stack.append(other)
            if below[cell]:
                ceiling = here.bit_length()           # largest candidate
                allowed = (1 << (ceiling - 1)) - 1
                for other in below[cell]:
                    if dom[other] & ~allowed:
                        dom[other] &= allowed
                        if not dom[other]:
                            return False
                        stack.append(other)
        return True

    def place_hidden(dom):
        """One hidden-single sweep; changed cells, or None on conflict."""
        touched = []
        for unit in units:
            seen_once = seen_twice = settled = 0
            for cell in unit:
                cand = dom[cell]
                if cand & (cand - 1) == 0:
                    settled |= cand
                seen_twice |= seen_once & cand
                seen_once |= cand
            if seen_once != everything:
                return None
            forced = seen_once & ~seen_twice & ~settled
            while forced:
                bit = forced & -forced
                forced ^= bit
                for cell in unit:
                    if dom[cell] & bit:
                        if dom[cell] != bit:
                            dom[cell] = bit
                            touched.append(cell)
                        break
        return touched

    def descend(dom):
        while True:
            touched = place_hidden(dom)
            if touched is None:
                return None
            if not touched:
                break
            if not cascade(dom, touched):
                return None
        branch, branch_size, branch_weight, branch_mask = -1, 99, -1, 0
        for cell in range(cells):
            size = dom[cell].bit_count()
            if size > 1 and (size < branch_size
                             or (size == branch_size
                                 and weight[cell] > branch_weight)):
                branch, branch_size = cell, size
                branch_weight, branch_mask = weight[cell], dom[cell]
        if branch < 0:
            return dom
        options = []
        rest = branch_mask
        while rest:
            bit = rest & -rest
            options.append(bit)
            rest ^= bit
        if len(below[branch]) > len(above[branch]):
            options.reverse()
        for bit in options:
            child = dom[:]
            child[branch] = bit
            if cascade(child, [branch]):
                done = descend(child)
                if done is not None:
                    return done
        return None

    if cascade(mask, seeded):
        done = descend(mask)
        if done is not None:
            return [cand.bit_length() for cand in done]
    return list(givens)


def solve_batch(raw):
    """Whole input file (T puzzles) -> whole output text."""
    stream = iter(map(int, raw.split()))
    puzzles = next(stream)
    out_lines = []
    for _ in range(puzzles):
        n = next(stream)
        clue_count = next(stream)
        givens = [next(stream) for _ in range(n * n)]
        clues = []
        for _ in range(clue_count):
            r1, c1, r2, c2 = (next(stream) for _ in range(4))
            clues.append((r1 * n + c1, r2 * n + c2))
        grid = solve_puzzle(n, givens, clues)
        for r in range(n):
            out_lines.append(" ".join(str(v) for v in grid[r * n:(r + 1) * n]))
    return "\n".join(out_lines) + "\n"


def main():
    try:
        incoming = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        incoming = []
    if not incoming:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))
        return
    os.makedirs("/output", exist_ok=True)
    for filename in incoming:
        with open("/input/" + filename, "rb") as source:
            answer = solve_batch(source.read())
        with open("/output/" + filename[:-3] + ".out", "w") as target:
            target.write(answer)


if __name__ == "__main__":
    main()
