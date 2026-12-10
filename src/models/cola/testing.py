"""Small Cola DLM for offline tests; no pretrained weights or downloads.

``tiny_cola_adapter``: a real ``ColaAdapter`` around upstream's PyTorch DiT and Text VAE with
tiny random weights (requires the Cola DLM checkout, not the checkpoint).
"""
from .adapter import ColaAdapter, read_settings, upstream_modules


class TinyTokenizer:
    pad_token_id, eos_token_id = 0, 1
    all_special_ids = [0, 1]

    def __len__(self):
        return 12

    def __call__(self, text, **kwargs):
        return {"input_ids": [int(token) for token in text.split()]}

    def decode(self, tokens):
        return " ".join(map(str, tokens))


def tiny_cola_adapter(*, prompt_length=1, std=0.3, seed=0, block_size=4, guidance_scale=7.0):
    """DiT 32 wide, 3 blocks, 2 heads of 16 (RoPE on 12 dims), blocks of 4 latents of width 4;
    VAE 16 wide, 2 encoder blocks; 12 tokens; 16 Euler steps.

    Every floating parameter is redrawn from N(0, std^2) (seeded), so no gate or bias is zero
    and every op of the port is exercised.
    """
    import torch

    settings = read_settings()
    upstream = upstream_modules(settings["cola_root"], settings["cola_commit"])
    dit_module, vae_module = upstream["modeling_cola_dit"], upstream["modeling_cola_vae"]
    dit = dit_module.ColaDiTModel(dit_module.ColaDiTConfig(
        txt_in_channels=4, txt_out_channels=4, txt_dim=32, emb_dim=32, heads=2, head_dim=16, expand_ratio=2,
        num_layers=3, norm_eps=1e-5, rope_dim=12, block_size=block_size))
    vae = vae_module.ColaTextVAEModel(vae_module.ColaTextVAEConfig(
        vocab_size=12, encoder_num_blocks=2, decoder_num_blocks=1, dim=16, ffn_dim=32, latent_dim=4, num_heads=2,
        block_size=1, block_causal=True))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for model in (dit, vae):
            for _, parameter in sorted(model.named_parameters()):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)
    return ColaAdapter(upstream=upstream, dit=dit, vae=vae, tokenizer=TinyTokenizer(), prompt_length=prompt_length,
                       sampling_steps=16, guidance_scale=guidance_scale, provenance={"weights": "tiny random"})
