"""Cola DLM observations: upstream's sampler up to the observed Euler step, in float32.

Replays inference.generate_task_repaint_inference for one prompt and its first generated
block, with upstream's own DiT and Text VAE modules and KV cache, but in float32 on the CPU
(no autocast) and with the noise drawn from ``noise_seed``:

1. tokenize, pad with <|pad|> to a multiple of 16, VAE-encode (posterior mean);
2. prefix pass: the first P = 16 floor(n / 16) latents at time 0 into the DiT KV cache;
3. first block: the other n - P prompt latents pinned (time 0), the rest N(0, I); Euler steps
   on the grid linspace(1000, 0, 17) with CFG drift = s (cond - uncond) + uncond, s = 7
   (1 when the prefix is empty, as upstream does for the first block);
4. at step k the conditional pass is observed.

The hidden state after L DiT blocks is captured with hooks in the prefix pass (prefix rows)
and in the conditional pass of step k (the 16 block rows): prompt rows, then generated rows.
"""
import numpy as np

from ...observation import SyntheticExample
from ..schedule import time_step
from .forward import BackboneForward, generated_rows


def observe(adapter, tokens, metadata, *, noise_seed, sampling_steps):
    import torch

    BackboneForward(adapter, metadata)  # validates the declared layout
    tokens = np.asarray(tokens).reshape(-1)
    adapter.prepare_token_ids(tokens)  # validates length and vocabulary
    if sampling_steps != adapter.sampling_steps:
        raise ValueError(f"Cola observations use upstream's default sampler: sampling_steps must be "
                         f"{adapter.sampling_steps}")
    k = 0 if metadata.forward_mode == "first_sampling_pass" else time_step(metadata.time, sampling_steps)[1]
    dit, vae, block = adapter.dit, adapter.vae, adapter.block_size
    n, layer = len(tokens), metadata.observation_layer
    prefix_length = (n // block) * block
    pinned = n - prefix_length
    m = generated_rows(n, block)
    assert pinned + m == block

    def shape(length):
        return torch.tensor([[int(length)]], dtype=torch.long)

    captured = []

    def capture_input(module, args, kwargs):
        captured.append(args[0].detach().clone())

    def capture_output(module, args, kwargs, output):
        captured.append(output.detach().clone())

    def observed_call(call):
        """Run ``call`` with the hook on layer L; return the captured rows."""
        captured.clear()
        hook = (dit.blocks[0].register_forward_pre_hook(capture_input, with_kwargs=True) if layer == 0
                else dit.blocks[layer - 1].register_forward_hook(capture_output, with_kwargs=True))
        try:
            call()
        finally:
            hook.remove()
        assert len(captured) == 1
        return captured[0]

    timesteps = torch.linspace(1000, 0, sampling_steps + 1, dtype=torch.float32)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(noise_seed))
        chunk = block
        padded = list(tokens) + [adapter.pad_token_id] * ((chunk - n % chunk) % chunk)
        if len(padded) < prefix_length + block:  # n a multiple of 16: upstream's placeholder block
            padded = padded + [adapter.pad_token_id] * block
        latents = vae.encode([torch.as_tensor(padded, dtype=torch.long)]).latents_list[0].float()
        prompt_latents = latents[:n].clone()
        for b in dit.blocks:
            b.set_kv_cache(True)
        try:
            prefix_hidden = None
            if prefix_length:
                prefix_hidden = observed_call(lambda: dit(
                    txt=latents[:prefix_length], txt_shape=shape(prefix_length), txt_q_shape=shape(prefix_length),
                    timestep=torch.zeros(prefix_length), update_kv=True, use_kv_cache=True))
            mask = torch.zeros(block, dtype=torch.bool)
            mask[:pinned] = True
            first_block = latents[prefix_length:prefix_length + block]
            scale = adapter.guidance_scale if prefix_length else 1.0
            txt = torch.randn(block, adapter.latent_dim)
            k_shape, q_shape = shape(prefix_length + block), shape(block)
            for step, (t_curr, t_next) in enumerate(zip(timesteps[:-1], timesteps[1:])):
                ts = torch.full((block,), float(t_curr))
                ts[mask] = 0
                txt[mask] = first_block[mask]
                if step == k:
                    state = txt.clone()
                    block_hidden = observed_call(lambda: dit(
                        txt=state, txt_shape=k_shape, txt_q_shape=q_shape, timestep=ts,
                        update_kv=False, use_kv_cache=True))
                    break
                cond = dit(txt=txt, txt_shape=k_shape, txt_q_shape=q_shape, timestep=ts,
                           update_kv=False, use_kv_cache=True).txt_sample
                uncond = dit(txt=txt, txt_shape=q_shape, txt_q_shape=q_shape, timestep=ts,
                             update_kv=False, use_kv_cache=False).txt_sample
                drift = scale * (cond - uncond) + uncond
                dt = (float(t_curr) - float(t_next)) / 1000.0
                txt = txt - drift * dt
                txt[mask] = first_block[mask]
        finally:
            for b in dit.blocks:
                b.set_kv_cache(False)
    rows = block_hidden if prefix_hidden is None else torch.cat([prefix_hidden, block_hidden], dim=0)
    assert rows.shape == (n + m, adapter.hidden_size)
    noise = state[pinned:]
    return SyntheticExample(rows.numpy()[None], prompt_latents.numpy()[None], noise.numpy()[None], tokens)
