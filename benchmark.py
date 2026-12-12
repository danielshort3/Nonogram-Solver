"""CPU evaluation on 5x5 puzzles with exactly one solution."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import groupby, product
import json
from math import sqrt

import numpy as np
import torch

from checkpoint import CHECKPOINT, SHA256, read_checkpoint
from policy import Policy


def runs(line):
    return tuple(len(list(g)) for bit, g in groupby(line) if bit)


LINES = defaultdict(list)
for line in product((0, 1), repeat=5):
    LINES[runs(line)].append(line)


def clues(grid):
    return tuple(map(runs, grid)), tuple(map(runs, zip(*grid)))


def solve(rows, cols):
    """Enumerate legal rows, pruning any prefix incompatible with a column."""
    prefixes = [{line[:i] for line in LINES[c] for i in range(1, 6)} for c in cols]

    def extend(grid):
        if len(grid) == 5:
            yield grid
            return
        for line in LINES[rows[len(grid)]]:
            candidate = grid + (line,)
            if all(col in allowed for col, allowed in zip(zip(*candidate), prefixes)):
                yield from extend(candidate)

    return extend(())


def propagate(rows, cols):
    """Infer only cells shared by all remaining legal lines, without search."""
    board = np.full((5, 5), -1, dtype=int)
    while True:
        before = board.copy()
        for matrix, axis in ((board, rows), (board.T, cols)):
            for line, clue in zip(matrix, axis):
                legal = np.array(LINES[clue])
                possible = legal[np.all((line == -1) | (line == legal), axis=1)]
                if not len(possible):
                    raise ValueError("Inconsistent clues")
                certain = (possible == possible[0]).all(axis=0)
                line[certain] = possible[0, certain]
        if np.array_equal(board, before):
            return board


def sample(n, seed):
    rng = np.random.default_rng(seed)
    accepted = []
    seen = set()
    attempts = 0
    while len(accepted) < n:
        attempts += 1
        answer = rng.integers(2, size=(5, 5), dtype=np.uint8)
        problem = clues(answer)
        if problem in seen:
            continue
        seen.add(problem)
        solutions = solve(*problem)
        first = next(solutions)
        if next(solutions, None) is None:
            assert np.array_equal(first, answer)
            accepted.append((problem, first))
    return accepted, attempts


@torch.inference_mode()
def predict(model, problems):
    # Each line has at most three runs. Zero is padding, including empty lines.
    tokens = torch.tensor([[[*line, *([0] * (3 - len(line)))] for line in r + c]
                           for r, c in problems]).view(-1, 2, 15)
    rows = model.row_trans(tokens[:, 0])
    columns = model.col_trans(tokens[:, 1])
    states = torch.full((len(problems), 25), -1.0)
    for _ in range(25):
        actions = model.choose(states, rows, columns)
        states[torch.arange(len(states)), actions // 2] = (actions % 2).float()
    return states.view(-1, 5, 5).numpy().astype(np.uint8)


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    offset = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    center = p + z * z / (2 * n)
    return [round(max(0.0, min(1.0, (center + d) / (1 + z * z / n))), 8) for d in (-offset, offset)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boards", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.boards <= 10000:
        parser.error("Choose 1 to 10000 boards.")
    torch.set_num_threads(2)
    if sha256(CHECKPOINT.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected benchmark checkpoint")
    model = Policy()
    model.load_state_dict(read_checkpoint()["model_state_dict"], strict=True)
    model.eval()
    boards, attempted = sample(args.boards, args.seed)
    problems, solutions = zip(*boards)
    pred = predict(model, problems)
    truth = np.array(solutions, dtype=np.uint8)
    deductions = np.stack([propagate(*problem) for problem in problems])
    assert np.all((deductions == -1) | (deductions == truth))
    complete = int(np.all(deductions == truth, axis=(1, 2)).sum())
    games = np.all(pred == truth, axis=(1, 2))
    solved = int(games.sum())
    assert all(bool(ok) == (clues(p) == c) for ok, p, c in zip(games, pred, problems))
    print(json.dumps({
        "seed": args.seed, "candidates": attempted, "unique_puzzles": len(boards),
        "solutions_sha256": sha256(truth.tobytes()).hexdigest(),
        "checkpoint_sha256": SHA256, "torch": str(torch.__version__), "numpy": np.__version__,
        "policy": "greedy, no repeats, 25 moves, no feedback",
        "policy_solved": solved, "policy_wilson_95": wilson(solved, len(boards)),
        "correct_cells": int((pred == truth).sum()), "cells": int(truth.size),
        "line_propagation_solved": complete, "propagation_wilson_95": wilson(complete, len(boards)),
        "exact_solver_solved": len(boards), "exact_wilson_95": wilson(len(boards), len(boards))
    }, indent=2))


if __name__ == "__main__":
    main()
