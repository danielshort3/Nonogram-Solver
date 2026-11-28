# Nonogram Solver

This repository contains a project aimed at solving Nonogram puzzles using a reinforcement learning approach. The project uses a deep learning model to predict the next moves in the Nonogram puzzle and includes helper functions for generating puzzles, calculating clues, and updating puzzle states.

## Quick start

Open the [solver notebook](./nonogram_solver.ipynb) on GitHub. **Testing Main Execution** contains a saved example, including its clues and the agent's moves.

To generate a new puzzle on CPU, open the notebook in a Python kernel with NumPy. Run `import numpy as np` in a cell, then run the function definition under **Nonogram Generation**. Use this example in the next cell.

```python
np.random.seed(7)
boards, row_clues, column_clues, _ = generate_unique_nonogram(5, 1, set())
print(boards[0].shape, row_clues[0][0], column_clues[0][0])
```

The output is `(5, 5) [1, 1, 1] [2]` for the board shape, first row clue and first column clue. The generator deduplicates completed grids. Different grids can share a clue set.

## Table of Contents

- [Introduction](#introduction)
- [Pre-trained Model](#pre-trained-model)
- [Solving Puzzles](#solving-puzzles)
- [Quick start](#quick-start)

## Introduction

This project aims to solve Nonogram puzzles using a reinforcement learning approach. The process involves generating unique Nonogram puzzles, training a model to solve them, and evaluating the model's performance. The project includes various helper functions for generating puzzles, calculating clues, saving and loading checkpoints, and more.

## Pre-trained Model

The repository includes the following pre-trained model:
- A model trained to solve Nonogram puzzles using a combination of convolutional neural networks (CNN) and transformers for handling clues.

The training checkpoint is [models/checkpoint_52000.pth](./models/checkpoint_52000.pth). The notebook's loader expects both model and optimizer state.

## Solving Puzzles

The Nonogram agent is trained using the Policy Gradient method. It selects actions based on the current state and clues, and the environment updates the puzzle state accordingly. The agent is rewarded based on the correctness of its guesses.

The notebook's **Main Execution** starts a 100,000-episode training run. **Testing Main Execution** uses the earlier model and environment definitions and loads a checkpoint from `models/`. The full notebook imports PyTorch, NumPy, tqdm and TensorBoard.

The separate [desktop solver](./gui_solver.py) starts with `python gui_solver.py` from the repository root and requires Tk, ttkbootstrap, NumPy and PyTorch. Its loader uses unrestricted pickle deserialization. Only run it with a checkpoint you trust.
