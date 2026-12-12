#!/usr/bin/env bash
# Run the multi-model grid (scripts/run_model_grid.py: DiffuSeq, ELF-B-XSum, ELF-B-de-en with a
# BERT encoder, Cola DLM) on AAU AI Cloud: one Slurm array task per GPU, each task one shard of the grid.
# Submit from the repository root:
#
#     sbatch scripts/slurm_model_grid.sh
#     squeue --me                                     # what is queued or running
#     tail -f model-grid_<job>_<task>.out             # follow one worker
#     python3 scripts/run_model_grid.py --list        # state of every experiment
#
# The number of workers is the size of the array below; change only that line. A task that
# hits the time limit (or fails) loses nothing: submit the script again and finished
# experiments are skipped, unfinished ones resume from their last finished prompt.
# Overridable from the environment:
#   MODELS="diffuseq elf-b-xsum"   only these victims (default: all four)
#   CONTAINER_IMAGE                container whose python3 runs the grid (empty: no container)

#SBATCH --job-name=model-grid
#SBATCH --partition=prioritized
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=model-grid_%A_%a.out
#SBATCH --error=model-grid_%A_%a.err

# It must be the container the repository's .venv was created with (run_pipeline.py switches
# to .venv by itself).
container_image="${CONTAINER_IMAGE-/home/container/pytorch/pytorch_25.04.sif}"

cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}" || exit 1
command=(python3 scripts/run_model_grid.py --device gpu
         --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}")
# shellcheck disable=SC2206  # MODELS is a space-separated list on purpose
[ -n "${MODELS:-}" ] && command+=(--models ${MODELS})
echo "$(hostname): shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}, container: ${container_image:-none}"

if [ -n "$container_image" ]; then
    # in_container.sh hides the image's own PyTorch from the linker (see that script).
    singularity exec --nv "$container_image" scripts/in_container.sh "${command[@]}"
else
    "${command[@]}"
fi
