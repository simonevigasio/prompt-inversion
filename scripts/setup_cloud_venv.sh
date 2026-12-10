#!/usr/bin/env bash
# Create this clone's .venv inside the cloud container, then download the checkpoints of the
# models given as arguments (elf, elf-xsum, elf-bert, diffuseq, cola). Submit from the clone's root:
#
#     sbatch --partition=prioritized --mem=24G --cpus-per-task=4 --time=01:00:00 \
#         --output=setup-venv_%j.out --wrap \
#         "singularity exec /home/container/pytorch/pytorch_25.04.sif scripts/setup_cloud_venv.sh cola"
#
# Every clone needs its own .venv: the package is installed in editable mode, so a .venv runs
# the src/ of the clone that created it. The last line of the log is "setup done".
set -euo pipefail
cd "$(dirname "$0")/.."

# NVIDIA's images pin pip to their own CUDA build of torch (PIP_CONSTRAINT). Our .venv takes the
# CPU build instead, installed first, because the CUDA build conflicts with JAX's cuDNN.
export PIP_CONSTRAINT=
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[cuda,test]'

# Checkpoints, once, before any array task needs them (on the CPU; no GPU is needed here).
# in_container.sh hides the image's own torch from the linker.
for model in "$@"; do
    case "$model" in
        elf|elf-xsum|elf-bert)
            code="from elf_inversion.models.elf.adapter import ELFAdapter; ELFAdapter.from_config('configs/models/$model.yaml')" ;;
        diffuseq)
            code="from elf_inversion.models.diffuseq.adapter import DiffuSeqAdapter; DiffuSeqAdapter.from_config()" ;;
        cola)
            code="from elf_inversion.models.cola.adapter import ColaAdapter; ColaAdapter.from_config()" ;;
        *)
            echo "unknown model: $model" >&2; exit 2 ;;
    esac
    echo "caching $model"
    scripts/in_container.sh env JAX_PLATFORMS=cpu .venv/bin/python -c "$code"
done
echo "setup done"
