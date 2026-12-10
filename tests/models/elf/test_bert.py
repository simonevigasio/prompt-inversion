"""BERT as ELF's text encoder (models/elf/bert.py), offline with tiny random weights."""
import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import flax.core
import jax
import jax.numpy as jnp
import numpy as np
from transformers import BertConfig, FlaxBertModel

from elf_inversion.models.elf.adapter import ELFAdapter, native_modules, read_settings
from elf_inversion.models.elf.bert import BertEncoderConfig, BertTextEncoder

jax.config.update("jax_default_matmul_precision", "highest")


def tiny_bert():
    config = BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=16)
    model = FlaxBertModel(config, seed=3, add_pooling_layer=False)
    return model, BertTextEncoder(BertEncoderConfig.from_transformers(config))


class TinyTokenizer:
    """BERT-like special IDs: [PAD] 0, [CLS] 1, [SEP] 2; no EOS."""
    pad_token_id, eos_token_id = 0, None
    all_special_ids = [0, 1, 2]
    vocab_size = 32

    def __len__(self):
        return self.vocab_size


class BertEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.encoder = tiny_bert()
        cls.variables = {"params": cls.model.params}
        cls.ids = jnp.array([[3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14]])

    def test_matches_flax_bert_with_a_2d_mask(self):
        mask = jnp.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
        expected = self.model(self.ids, attention_mask=mask, token_type_ids=jnp.zeros_like(self.ids)).last_hidden_state
        actual = self.encoder.apply(self.variables, input_ids=self.ids, attention_mask=mask)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_a_3d_mask_equal_on_every_row_is_the_2d_mask(self):
        mask = jnp.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]])
        rows = jnp.broadcast_to(mask[:, None, :], (2, 6, 6))
        np.testing.assert_array_equal(self.encoder.apply(self.variables, input_ids=self.ids, attention_mask=rows),
                                      self.encoder.apply(self.variables, input_ids=self.ids, attention_mask=mask))

    def test_embeddings_path_equals_token_path(self):
        mask = jnp.ones((2, 6))
        embeddings = self.encoder.embedding_table(self.model.params)[self.ids]
        np.testing.assert_array_equal(self.encoder.apply_embeddings(self.variables, embeddings, mask),
                                      self.encoder.apply(self.variables, input_ids=self.ids, attention_mask=mask))

    def test_rejects_more_positions_than_bert_has(self):
        with self.assertRaises(ValueError):
            self.encoder.apply(self.variables, input_ids=jnp.ones((1, 17), jnp.int32), attention_mask=jnp.ones((1, 17)))


def tiny_bert_adapter():
    settings = read_settings()
    native = native_modules(settings["elf_root"], settings["elf_commit"])
    cfg = native["config"].Config()
    cfg.max_length, cfg.max_input_length, cfg.bottleneck_dim = 12, 8, 5
    cfg.latent_mean, cfg.latent_std, cfg.pad_token = 0.0, 0.5, "pad"
    bert, encoder = tiny_bert()
    model = native["model"].ELF(text_encoder_dim=16, max_length=12, hidden_size=16, depth=1,
                                num_heads=2, bottleneck_dim=5, vocab_size=32)
    mp = flax.core.unfreeze(model.init(jax.random.PRNGKey(2), jnp.ones((1, 12, 32)), jnp.ones((1,)),
                                       self_cond_cfg_scale=jnp.ones((1,)))["params"])
    mp["self_cond_proj"]["bias"] = jnp.linspace(-0.4, 0.7, 16)
    return ELFAdapter(native=native, config=cfg, tokenizer=TinyTokenizer(), encoder=encoder,
                      encoder_params=bert.params, prompt_length=4, filler_token_ids=[2],
                      model=model, model_params=mp)


class BertAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_bert_adapter()
        cls.batch = cls.adapter.prepare_token_ids([[3, 4, 5, 6], [6, 7, 8, 9]])

    def test_pads_with_pad_and_uses_the_bert_embedding_table(self):
        a = self.adapter
        self.assertIsNone(a.stack)
        self.assertEqual(a.pad_token_id, 0)
        np.testing.assert_array_equal(self.batch.input_ids[0], [3, 4, 5, 6, 2] + [0] * 7)
        self.assertEqual(a.embedding_table.shape, (32, 16))

    def test_token_ids_and_supplied_embeddings(self):
        a, batch = self.adapter, self.batch
        for representation in ("encoder_state", "prompt_code"):
            np.testing.assert_allclose(a.encode_embeddings(a.input_embeddings(batch), batch, representation),
                                       a.encode_token_ids(batch, representation), atol=1e-6, rtol=1e-6)

    def test_prompt_rows_see_only_the_prompt(self):
        a, batch = self.adapter, self.batch
        prompt_only = a.encoder.apply({"params": a.encoder_params}, input_ids=batch.input_ids[:, :a.prompt_length],
                                      attention_mask=jnp.ones((2, a.prompt_length)))
        expected = (prompt_only - a.config.latent_mean) / a.config.latent_std
        np.testing.assert_allclose(a.encode_token_ids(batch), expected, atol=1e-5, rtol=1e-5)

    def test_projected_code_inside_native_sampler(self):
        a, batch = self.adapter, self.batch
        np.testing.assert_allclose(a.project(a.encode_token_ids(batch)), a.reference_projected(batch),
                                   atol=3e-5, rtol=3e-5)

    def test_embedding_gradients(self):
        a, batch = self.adapter, self.batch
        x = a.input_embeddings(batch)
        target = a.encode_token_ids(batch, "prompt_code") + 0.1
        grad = jax.grad(lambda e: a.reconstruction_loss(e, batch, target, "prompt_code"))(x)
        self.assertTrue(np.isfinite(np.asarray(grad)).all())
        self.assertGreater(float(jnp.linalg.norm(grad)), 0)
        np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(batch.editable_mask)], 0)


if __name__ == "__main__":
    unittest.main()
