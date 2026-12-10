"""The model-independent attack (Stage A + Stage B) on a tiny random Cola DLM."""
import unittest

import numpy as np

from elf_inversion.backbone.knowledge import AttackerKnowledge
from elf_inversion.backbone.solver import SolverConfig
from elf_inversion.models.cola.testing import tiny_cola_adapter
from elf_inversion.pipeline import invert_prompt
from elf_inversion.tokens.attack import AttackConfig

SOLVER = SolverConfig(restarts=3, max_iterations=100, residual_atol=1e-4, residual_rtol=1e-5)
SEARCH = AttackConfig(k=9, max_iterations=3, stopping_loss_tolerance=1e-8)


class ColaPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_cola_adapter(std=0.2)

    def test_runs_end_to_end(self):
        # A prompt longer than a block (prefix 4 + 1 pinned row) at a later Euler step. Plumbing:
        # the tiny random model need not be identifiable, so only the fit and the scoring are checked.
        result = invert_prompt([3, 7, 2, 11, 5], self.adapter, observation_layer=2, step=8, solver=SOLVER,
                               search=SEARCH, start_tokens=[5, 5, 5, 5, 5])
        self.assertEqual(result.stage_a.method, "levenberg_marquardt")
        self.assertTrue(np.isfinite(result.stage_a.absolute_residual))
        self.assertEqual(result.evaluation["true_time"], 0.5)
        self.assertEqual(len(result.tokens), 5)
        self.assertIn("prompt_code_error", result.evaluation)

    def test_unknown_time_runs_end_to_end(self):
        result = invert_prompt([4, 7], self.adapter, observation_layer=1, step=8, solver=SolverConfig(restarts=1),
                               search=SEARCH, start_tokens=[5, 5], knowledge=AttackerKnowledge(knows_time=False))
        self.assertTrue(np.isfinite(result.stage_a.absolute_residual))
        self.assertTrue(0 < result.evaluation["recovered_time"] < 1)


if __name__ == "__main__":
    unittest.main()
