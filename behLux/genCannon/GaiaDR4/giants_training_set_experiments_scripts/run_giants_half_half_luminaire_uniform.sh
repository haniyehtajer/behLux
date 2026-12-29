#!/bin/bash
#SBATCH --job-name=gencannon_giants_half_half_luminaire_uniform
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=gencannon_giants_half_half_luminaire_uniform_%j.log

source ~/miniforge3/bin/activate
conda activate behLux

cd "$SLURM_SUBMIT_DIR/GaiaDR4"

python -u fit_gencannon16_nocolor_noreweight_gaiadr4_half_half_luminaire_uniform.py
