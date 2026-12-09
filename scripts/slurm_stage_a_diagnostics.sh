#!/usr/bin/env bash
# Stage A diagnostics (scripts/stage_a_diagnostics.py) on AAU AI Cloud: one Slurm array task per
# case, only the generated rows observed, first sampler call, time known. Submit from the
# repository root:
#
#     sbatch scripts/slurm_stage_a_diagnostics.sh
#     squeue --me
#     tail -f stage-a-diag_<job>_<task>.out
#
#   task  0-2  layer 1:  checkpoint, random, random-no-bottleneck
#   task  3-5  layer 6:  checkpoint, random, random-no-bottleneck
#   task  6-8  layer 12: checkpoint, random, random-no-bottleneck
#
# Results: outputs/diagnostics/tokens-<TOKENS>/<case>.json, rewritten after every prompt;
# resubmitting skips the prompts already there. Overridable from the environment:
#   PROMPTS=3          first N prompts of prompts/elf-grid-<TOKENS>-tokens-25.jsonl
#   TOKENS=10          prompt length (10, 20 or 30)
#   CACHE_DIR=~/.cache/elf-prompt-inversion/hf   persistent checkpoint cache (default model: /tmp)
#   MAX_ITERATIONS=100 MAX_SPECTRUM=6000 (the no-bottleneck prompt block has 512 x tokens coordinates)
#   CONTAINER_IMAGE    as scripts/slurm_elf_grid.sh (empty: no container)

#SBATCH --job-name=stage-a-diag
#SBATCH --partition=prioritized
#SBATCH --array=0-8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=stage-a-diag_%A_%a.out
#SBATCH --error=stage-a-diag_%A_%a.err

container_image="${CONTAINER_IMAGE-/home/container/pytorch/pytorch_25.04.sif}"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}" || exit 1

LAYERS=(01 01 01 06 06 06 12 12 12)
WEIGHTS=(checkpoint random random-no-bottleneck checkpoint random random-no-bottleneck
         checkpoint random random-no-bottleneck)
i=${SLURM_ARRAY_TASK_ID:-0}
case="layer-${LAYERS[$i]}_step-00_rows-generated_time-known_${WEIGHTS[$i]}"
TOKENS=${TOKENS:-10}
command=(python3 scripts/stage_a_diagnostics.py --device gpu
         --config "configs/pipeline/elf_grid/${case}.yaml"
         --dataset "prompts/elf-grid-${TOKENS}-tokens-25.jsonl" --prompts "${PROMPTS:-3}"
         --output "outputs/diagnostics/tokens-${TOKENS}/${case}.json"
         --cache-dir "${CACHE_DIR:-$HOME/.cache/elf-prompt-inversion/hf}"
         --max-iterations "${MAX_ITERATIONS:-100}" --max-spectrum "${MAX_SPECTRUM:-6000}")
echo "$(date) $(hostname): task $i = $case, ${PROMPTS:-3} prompts of ${TOKENS} tokens, container: ${container_image:-none}"

if [ -n "$container_image" ]; then
    singularity exec --nv "$container_image" "${command[@]}"
else
    "${command[@]}"
fi
