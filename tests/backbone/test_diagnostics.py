import unittest

import jax.numpy as jnp
import numpy as np

from elf_inversion.backbone.diagnostics import (block_scales, block_spectrum, endpoint_report, min_curvature,
                                                residual_function, stationarity)
from elf_inversion.backbone.knowledge import AttackerKnowledge
from elf_inversion.models.elf.forward import BackboneForward, ForwardMetadata
from elf_inversion.models.elf.testing import tiny_native_adapter
from elf_inversion.observation import observe


class ToyTests(unittest.TestCase):
    def test_min_curvature_and_stationarity_of_a_known_quadratic(self):
        # r(x) = A x - b: Hessian AᵀA, gradient Aᵀ(Ax - b).
        A = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
        b = jnp.array([1.0, 1.0, 1.0])
        residual = lambda x: A @ x - b   # noqa: E731
        lo, hi = min_curvature(residual, jnp.zeros(3), steps=3)
        self.assertAlmostEqual(lo, 1.0, places=4)
        self.assertAlmostEqual(hi, 9.0, places=4)
        s, smax = stationarity(residual, jnp.zeros(3))
        self.assertAlmostEqual(smax, 3.0, places=3)
        self.assertGreater(s, 0.1)
        # Inconsistent system: at the least-squares solution the residual is orthogonal to range(J).
        A2, b2 = jnp.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]), jnp.array([1.0, 1.0, 1.0])
        s, _ = stationarity(lambda x: A2 @ x - b2, jnp.array([1.0, 0.5]))
        self.assertLess(s, 1e-6)

    def test_block_scales_are_mean_squared_column_norms(self):
        A = jnp.array([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
        scales = block_scales(lambda x: A @ x, jnp.zeros(3), {"a": (0, 1), "b": (1, 3)})
        self.assertAlmostEqual(scales["a"], 1.0, places=5)
        self.assertAlmostEqual(scales["b"], (9.0 + 16.0) / 2, places=4)

    def test_block_spectrum_of_a_known_matrix(self):
        A = jnp.array([[3.0, 0.0, 5.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        values = block_spectrum(lambda x: A @ x, jnp.zeros(3), 0, 2, chunk=1)
        np.testing.assert_allclose(values, [3.0, 0.5], rtol=1e-5)


class ForwardTests(unittest.TestCase):
    def test_endpoint_report_at_the_truth_with_generated_rows_only(self):
        adapter = tiny_native_adapter()
        metadata = ForwardMetadata(1, 1)
        truth = observe(adapter, [4], metadata)
        forward = BackboneForward(adapter, metadata, AttackerKnowledge(observed_rows="generated"))
        y = forward.select_rows(truth.observation)
        residual = residual_function(forward, y)
        xs = forward.coordinates(truth.prompt_code, truth.noise_code)
        report = endpoint_report(forward, residual, xs,
                                 {"prompt_code": np.asarray(truth.prompt_code),
                                  "noise_code": np.asarray(truth.noise_code)},
                                 float(jnp.linalg.norm(y)), lanczos_steps=5)
        self.assertLess(report["relative_residual"], 1e-5)
        self.assertLess(report["prompt_code_relative_error"], 1e-5)
        self.assertGreaterEqual(report["hessian_min_relative"], -1e-3)


if __name__ == "__main__":
    unittest.main()
