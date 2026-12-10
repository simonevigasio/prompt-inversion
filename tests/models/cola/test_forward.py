"""Cola DLM's JAX forward map and VAE encoder against upstream's PyTorch models, on a tiny random Cola."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import torch

from elf_inversion.backbone.interface import ForwardMap
from elf_inversion.backbone.knowledge import AttackerKnowledge
from elf_inversion.models.cola.forward import (BackboneForward, ForwardMetadata, dit_hidden, generated_rows,
                                               model_timestep)
from elf_inversion.models.cola.setup import BackboneSetup
from elf_inversion.models.cola.testing import tiny_cola_adapter
from elf_inversion.models.interface import VictimModel
from elf_inversion.observation import generate, observe
from elf_inversion.tokens.interface import TokenModel


def torch_hidden(adapter, x, timesteps, layer):
    """Upstream DiT over one sample's rows x (positions 0 ... L-1), state after ``layer`` blocks."""
    captured = []
    block = adapter.dit.blocks[layer - 1]
    hook = block.register_forward_hook(lambda module, args, output: captured.append(output))
    shape = torch.tensor([[len(x)]])
    try:
        with torch.no_grad():
            adapter.dit(txt=torch.as_tensor(np.asarray(x)), txt_shape=shape, txt_q_shape=shape,
                        timestep=torch.as_tensor(np.asarray(timesteps)))
    finally:
        hook.remove()
    return captured[0].numpy()


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_cola_adapter(prompt_length=2)

    def test_interfaces(self):
        self.assertIsInstance(self.adapter, VictimModel)
        self.assertIsInstance(self.adapter, TokenModel)
        self.assertIsInstance(BackboneForward(self.adapter, ForwardMetadata(2, 1)), ForwardMap)

    def test_dit_matches_upstream(self):
        # Two blocks of 4 rows with mixed per-row times: block-causal mask, RoPE, adaLN, gates.
        a = self.adapter
        rng = np.random.default_rng(0)
        x = rng.normal(size=(8, a.latent_dim)).astype(np.float32)
        timesteps = np.array([0, 0, 0, 0, 0, 0, 937.5, 937.5], np.float32)
        for layer in (1, 2, 3):
            with self.subTest(layer=layer):
                expected = torch_hidden(a, x, timesteps, layer)
                np.testing.assert_allclose(dit_hidden(a.dit_params, a.dit_config, jnp.asarray(x), timesteps, layer),
                                           expected, atol=1e-5 * np.abs(expected).max(), rtol=1e-4)

    def test_vae_encoder_matches_upstream(self):
        a = self.adapter.with_prompt_length(5)
        ids = [3, 7, 2, 11, 5]
        with torch.no_grad():
            expected = a.vae.encode([torch.as_tensor(ids)]).latents_list[0].numpy()
        np.testing.assert_allclose(a.encode_token_ids(a.prepare_token_ids(ids))[0], expected, atol=1e-5, rtol=1e-4)

    def test_native_forward_equivalence(self):
        # Prompts with no prefix (2), a prefix and pinned rows (5), and only a prefix (4); blocks of 4.
        for tokens in ([4, 7], [3, 7, 2, 11, 5], [9, 3, 6, 2]):
            a = self.adapter.with_prompt_length(len(tokens))
            for layer in (0, 1, 3):
                for step in (0, 8, 14):
                    with self.subTest(prompt_length=len(tokens), layer=layer, step=step):
                        metadata = a.metadata(len(tokens), layer, step=step)
                        f = BackboneForward(a, metadata)
                        truth = observe(a, tokens, metadata)
                        self.assertEqual(truth.observation.shape, f.observation_shape)
                        self.assertEqual(truth.noise_code.shape[1], generated_rows(len(tokens), a.block_size))
                        coordinates = f.coordinates(truth.prompt_code, truth.noise_code)
                        # The tolerance of observation.generate: float32 reordering scales with the tensor.
                        scale = np.abs(truth.observation).max()
                        np.testing.assert_allclose(jax.jit(f)(coordinates), truth.observation, atol=1e-5 * scale,
                                                   rtol=1e-4)
                        # Stage A's prompt code is exactly Stage B's target: the prompt's VAE latents.
                        target = a.encode_token_ids(a.prepare_token_ids(tokens))
                        np.testing.assert_allclose(target, truth.prompt_code, atol=1e-5, rtol=1e-4)

    def test_noise_follows_the_seed_and_the_trajectory_moves(self):
        a = self.adapter.with_prompt_length(5)
        tokens = [3, 7, 2, 11, 5]
        first = observe(a, tokens, a.metadata(5, 1, step=0), noise_seed=1)
        again = observe(a, tokens, a.metadata(5, 1, step=0), noise_seed=1)
        other = observe(a, tokens, a.metadata(5, 1, step=0), noise_seed=2)
        later = observe(a, tokens, a.metadata(5, 1, step=8), noise_seed=1)
        np.testing.assert_array_equal(first.observation, again.observation)
        self.assertFalse(np.allclose(first.noise_code, other.noise_code))
        self.assertFalse(np.allclose(first.noise_code, later.noise_code))
        np.testing.assert_array_equal(first.prompt_code, later.prompt_code)

    def test_generate_checks_the_forward_map(self):
        a = self.adapter
        observation, resized = generate(a, np.array([3, 7, 2, 11, 5]), observation_layer=3, step=8)
        self.assertEqual(resized.prompt_length, 5)
        self.assertEqual(observation.model, "cola")
        self.assertEqual(observation.metadata.time, 0.5)
        # generate itself rejects anything above 1e-5 of the largest value (the tiny model's are ~100s).
        self.assertLess(observation.generator["forward_equivalence"]["maximum_absolute_error"],
                        1e-5 * np.abs(observation.hidden_state).max())

    def test_unknown_time_is_the_last_coordinate(self):
        a = self.adapter.with_prompt_length(5)
        metadata = a.metadata(5, 2, step=8)
        known = BackboneForward(a, metadata)
        unknown = BackboneForward(a, metadata, AttackerKnowledge(knows_time=False))
        x = known.initialize(0)
        self.assertEqual(unknown.size, known.size + 1)
        np.testing.assert_allclose(unknown(jnp.append(x, jax.scipy.special.logit(0.5))), known(x), atol=1e-5)
        self.assertEqual(float(model_timestep(0.5)), 500.0)
        with self.assertRaises(ValueError):
            BackboneForward(a, a.metadata(5, 2, step=0), AttackerKnowledge(knows_time=False))

    def test_generated_rows_are_optional_to_observe(self):
        a = self.adapter.with_prompt_length(5)
        f = BackboneForward(a, a.metadata(5, 1, step=0), AttackerKnowledge(observed_rows="generated"))
        self.assertEqual(f.observation_shape, (1, 3, a.hidden_size))

    def test_weights_are_jit_arguments_not_constants(self):
        # jax.jit compiles closed-over arrays in as constants (7.3 GB for the real DiT); the solver,
        # generate's check and Stage B pass the declared parameters as arguments instead.
        from elf_inversion.backbone.interface import parameterized
        from elf_inversion.backbone.solver import SolverConfig, _damped_gauss_newton_step
        from elf_inversion.tokens.attack import _Evaluator

        def largest_constant(closed):
            return max((np.size(c) for c in closed.consts), default=0)

        a = self.adapter.with_prompt_length(5)
        f = BackboneForward(a, a.metadata(5, 3, step=8))
        parameters, apply = parameterized(f)
        x = f.initialize(0)
        y = f(x)
        weights = max(np.size(w) for w in jax.tree_util.tree_leaves(parameters))
        residual = lambda p, z: (apply(p, z) - y).reshape(-1)
        step = _damped_gauss_newton_step(residual, SolverConfig())
        for name, closed in (("forward", jax.make_jaxpr(apply)(parameters, x)),
                             ("residual", jax.make_jaxpr(residual)(parameters, x)),
                             ("lm step", jax.make_jaxpr(step)(parameters, x, 1e-3))):
            with self.subTest(name):
                self.assertLess(largest_constant(closed), weights)
        tokens = [3, 7, 2, 11, 5]
        layout = a.prepare_token_ids(tokens)
        evaluator = _Evaluator(a, a.encode_token_ids(layout), layout, "prompt_code")
        ids = jnp.asarray([tokens, tokens])
        stage_b_weights = max(np.size(w) for w in jax.tree_util.tree_leaves(evaluator.parameters))
        for name, closed in (("losses", jax.make_jaxpr(evaluator._losses)(evaluator.parameters, ids)),
                             ("gradient", jax.make_jaxpr(evaluator._gradient)(evaluator.parameters, ids[:1]))):
            with self.subTest(name):
                self.assertLess(largest_constant(closed), stage_b_weights)
        # Bound to its own weights, the model computes exactly what it computes unbound.
        np.testing.assert_array_equal(a.bind(a.parameters).encode_token_ids(layout), a.encode_token_ids(layout))
        np.testing.assert_array_equal(f.apply(parameters, x), f(x))

    def test_only_the_checkpoint_is_supported(self):
        BackboneSetup()
        with self.assertRaises(ValueError):
            BackboneSetup(weights="random", init="normal")


if __name__ == "__main__":
    unittest.main()
