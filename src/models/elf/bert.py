"""A pretrained BERT as ELF's text encoder, in place of the T5 encoder.

No ELF checkpoint was trained on BERT, so this encoder only goes with a random denoiser
(``BackboneSetup(weights="random")``). It is written in JAX here rather than taken from
``transformers.FlaxBertModel`` because ELF's encoder attention mask is 3-D
([batch, query, key]: prompt rows see only prompt rows), which FlaxBertModel cannot take.
The parameters are FlaxBertModel's, and with a mask that is the same for every query row the
two give the same states (tests/models/elf/test_bert.py).

``BertTextEncoder`` offers what ``ELFAdapter`` uses of the native T5 encoder module
(``config.d_model``, ``config.vocab_size``, ``apply``), plus ``embedding_table`` and
``apply_embeddings`` for Stage B's input-embedding path.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class BertEncoderConfig:
    """The fields of a transformers BertConfig the encoder needs; d_model is its hidden_size."""
    vocab_size: int
    d_model: int
    num_layers: int
    num_heads: int
    max_position_embeddings: int
    layer_norm_eps: float
    hidden_act: str = "gelu"

    @classmethod
    def from_transformers(cls, config) -> "BertEncoderConfig":
        if config.hidden_act != "gelu" or getattr(config, "position_embedding_type", "absolute") != "absolute":
            raise ValueError("Only BERT with exact GELU and absolute position embeddings is supported")
        return cls(vocab_size=config.vocab_size, d_model=config.hidden_size,
                   num_layers=config.num_hidden_layers, num_heads=config.num_attention_heads,
                   max_position_embeddings=config.max_position_embeddings,
                   layer_norm_eps=config.layer_norm_eps, hidden_act=config.hidden_act)


def _dense(params, x):
    return x @ params["kernel"] + params["bias"]


def _layer_norm(params, x, eps):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(variance + eps) * params["scale"] + params["bias"]


class BertTextEncoder:
    """BERT's encoder over [batch, length] token IDs or input embeddings, with a 2-D or 3-D mask."""

    kind = "bert"

    def __init__(self, config: BertEncoderConfig):
        self.config = config

    @staticmethod
    def embedding_table(params):
        return params["embeddings"]["word_embeddings"]["embedding"]

    def apply(self, variables, input_ids, attention_mask, deterministic=True):
        """Last hidden state, as the native T5 encoder's ``apply`` (no dropout: inference only)."""
        params = variables["params"]
        return self.apply_embeddings(variables, self.embedding_table(params)[input_ids], attention_mask)

    def apply_embeddings(self, variables, inputs_embeds, attention_mask):
        """Last hidden state from word embeddings; BERT adds position and type-0 embeddings."""
        params, c = variables["params"], self.config
        length = inputs_embeds.shape[1]
        if length > c.max_position_embeddings:
            raise ValueError(f"BERT takes at most {c.max_position_embeddings} positions, not {length}")
        embeddings = params["embeddings"]
        h = (inputs_embeds + embeddings["position_embeddings"]["embedding"][:length]
             + embeddings["token_type_embeddings"]["embedding"][0])
        h = _layer_norm(embeddings["LayerNorm"], h, c.layer_norm_eps)
        mask = jnp.asarray(attention_mask, h.dtype)
        if mask.ndim == 2:  # [batch, key]: the same for every query
            mask = jnp.broadcast_to(mask[:, None, :], (*mask.shape[:1], length, length))
        # FlaxBertModel's additive mask: 0 where attended, the dtype's minimum elsewhere.
        bias = jnp.where(mask[:, None] > 0, 0.0, jnp.finfo(h.dtype).min).astype(h.dtype)
        for i in range(c.num_layers):
            h = self._layer(params["encoder"]["layer"][str(i)], h, bias)
        return h

    def _layer(self, params, h, bias):
        c = self.config
        batch, length, width = h.shape
        head = width // c.num_heads
        attention = params["attention"]

        def heads(name):
            return _dense(attention["self"][name], h).reshape(batch, length, c.num_heads, head)

        q, k, v = heads("query"), heads("key"), heads("value")
        scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(jnp.asarray(head, h.dtype)) + bias
        context = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(scores, axis=-1), v).reshape(batch, length, width)
        h = _layer_norm(attention["output"]["LayerNorm"], _dense(attention["output"]["dense"], context) + h,
                        c.layer_norm_eps)
        inner = jax.nn.gelu(_dense(params["intermediate"]["dense"], h), approximate=False)
        return _layer_norm(params["output"]["LayerNorm"], _dense(params["output"]["dense"], inner) + h,
                           c.layer_norm_eps)


def load_bert_encoder(repo, revision, offline):
    """(BertTextEncoder, parameters) of a pretrained BERT on the Hugging Face Hub, at ``revision``."""
    from transformers import FlaxBertModel

    from ..hub import from_hub

    model = from_hub(lambda local: FlaxBertModel.from_pretrained(
        repo, revision=revision, local_files_only=local, add_pooling_layer=False), offline)
    return BertTextEncoder(BertEncoderConfig.from_transformers(model.config)), model.params
