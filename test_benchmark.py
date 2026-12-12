import unittest

import numpy as np
import torch

from benchmark import clues, predict, propagate, sample, solve, wilson
from checkpoint import read_checkpoint
from policy import Policy


class BenchmarkTest(unittest.TestCase):
    def test_ambiguous_and_unique(self):
        # Five singletons per axis permit all 5! permutations.
        singletons = ((1,),) * 5
        self.assertEqual(len(list(solve(singletons, singletons))), 120)
        self.assertEqual(len(list(solve(((),) * 5, ((),) * 5))), 1)
        self.assertTrue((propagate(singletons, singletons) == -1).all())
        self.assertTrue((propagate(((),) * 5, ((),) * 5) == 0).all())
        games, _ = sample(32, 42)
        self.assertEqual(len(set(games)), 32)
        self.assertEqual(sample(32, 42)[0], games)
        for puzzle, expected in games:
            self.assertEqual(list(solve(*puzzle)), [expected])
            self.assertEqual(clues(expected), puzzle)

    def test_policy_uses_only_clues(self):
        torch.set_num_threads(2)
        net = Policy()
        net.load_state_dict(read_checkpoint()["model_state_dict"], strict=True)
        puzzles = [p for p, _ in sample(8, 42)[0]]
        boards = predict(net.eval(), puzzles)
        self.assertEqual(boards.shape, (8, 5, 5))
        self.assertTrue(np.isin(boards, [0, 1]).all())
        np.testing.assert_array_equal(boards, predict(net, puzzles))

    def test_zero_and_all_success_intervals(self):
        self.assertEqual(wilson(0, 1000), [0, 0.00382676])
        self.assertEqual(wilson(1000, 1000), [0.99617324, 1])
