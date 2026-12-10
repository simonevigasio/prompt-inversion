#!/usr/bin/env bash
# Run a command with the container's own PyTorch hidden from the dynamic linker.
#
#     singularity exec --nv <image> scripts/in_container.sh .venv/bin/python ...
#
# NVIDIA's PyTorch images put .../dist-packages/torch/lib (and torch_tensorrt/lib) on
# LD_LIBRARY_PATH. The repository's .venv has its own CPU build of torch (for DiffuSeq's
# sampler; the CUDA build conflicts with JAX), and its extension would then load the
# container's libtorch instead of its own and fail on import, e.g. "module 'torch._C' has no
# attribute '_OutOfMemoryError'". Every other entry (CUDA, the driver libraries that
# singularity --nv adds) is kept.
LD_LIBRARY_PATH="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/torch' | paste -sd: -)"
export LD_LIBRARY_PATH
exec "$@"
