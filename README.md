# Nonogram Solver

Can a learned policy solve a puzzle using only clues and its own guesses? The episode-52,000 checkpoint solved **0 of 1,000** distinct, uniquely solvable 5 × 5 boards when it had to commit to every move. It got 12,373 of 25,000 individual cells right (49.49%). Simple row and column deductions solved **986 of the same 1,000 puzzles** without guessing. I would start with those deductions and use exact search for the remaining boards.

## Reproduce the benchmark

Use Python 3.13 with NumPy 2.x and a current CPU build of PyTorch. The recorded run used NumPy 2.5.4 and PyTorch 2.15.0. No training or downloads are needed once the packages and repository are present.

```bash
python benchmark.py --seed 42 --boards 1000
python -m unittest -v
```

The [recorded result](benchmark.json) includes hashes for the [checkpoint](models/checkpoint_52000.pth) and ordered solution grids. [The evaluator](benchmark.py) generated 1,368 binary boards with equal probabilities for filled and empty cells. It deduplicated clue sets and retained the first 1,000 with exactly one solution. The original training grids were not logged, so overlap with historical training cannot be ruled out.

| Method | Full boards solved | 95% Wilson interval |
|---|---:|---:|
| Greedy policy | 0 / 1,000 | 0%–0.383% |
| Row and column deductions | 986 / 1,000 | 97.664%–99.164% |
| Exact row search | 1,000 / 1,000 | 99.617%–100% |

The [policy](policy.py) combines a convolutional board encoder with two clue transformers. At each step it chooses the highest-scoring legal cell and value, masking cells it has already filled. It receives no correctness feedback. A solve requires matching every clue after 25 choices. The interval describes board-level sampling uncertainty for this fixed policy and generator. It does not cover training variation or larger puzzles.

The deduction baseline checks every consistent pattern for one row or column at a time. It fills a cell only when all remaining patterns agree and stops when a full pass changes nothing. This leaves 14 boards incomplete.

The exact solver enumerates rows allowed by the run lengths. It abandons a partial grid as soon as a column prefix cannot lead to a legal column. The same search certifies uniqueness, making its perfect score a construction check. This comparison does not measure speed.

## Why the earlier demonstration could look successful

The [training notebook](nonogram_solver.ipynb) rewards guesses and reveals the correct cell to the agent after each first guess. Its historical trace illustrates that training environment. Reaching the move limit alone cannot establish an independent solve. The CPU benchmark uses the trained weights but withholds those corrections.

The [desktop viewer](gui_solver.py) now uses the same greedy decoding as the benchmark and keeps incorrect guesses on the board. It checks the finished grid against the clues before displaying success. Run `python gui_solver.py` with Tk and ttkbootstrap installed. The viewer's interactive random generator can produce ambiguous clues. Use the benchmark for certified single-solution boards.

The [checkpoint reader](checkpoint.py) always uses restricted weights-only loading. Only the exact published digest enables the NumPy scalar types required by its historic reward lists. New notebook checkpoints save those lists as Python floats.
