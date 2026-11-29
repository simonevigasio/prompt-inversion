#!/usr/bin/env bash
# Slide figures of the ELF grid (scripts/plot_presentation.py) on AAU AI Cloud. CPU only, takes
# a minute. Submit from the repository root; arguments go to the Python script:
#
#     sbatch scripts/slurm_plot_presentation.sh                       # -> outputs/elf_grid/presentation
#     sbatch scripts/slurm_plot_presentation.sh --tokens 30 --step 61
#     cat elf-plots_<job>.out                                         # what it wrote
#
# Uses the repository's .venv when it has matplotlib, else the container's python3.

#SBATCH --job-name=elf-plots
#SBATCH --partition=prioritized
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=elf-plots_%j.out
#SBATCH --error=elf-plots_%j.out

container_image="${CONTAINER_IMAGE-/home/container/pytorch/pytorch_25.04.sif}"

cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}" || exit 1
run='if .venv/bin/python -c "import matplotlib" 2>/dev/null; then exec .venv/bin/python "$@"; else exec python3 "$@"; fi'
command=(bash -c "$run" _ scripts/plot_presentation.py "$@")

if [ -n "$container_image" ]; then
    singularity exec "$container_image" "${command[@]}"
else
    "${command[@]}"
fi
