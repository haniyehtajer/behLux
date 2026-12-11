#!/bin/bash
#SBATCH --job-name=gencannon_gaiadr4_half_half_uniform_2D_giants_100k
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=100:00:00
#SBATCH --output=gencannon_gaiadr4_half_half_uniform_2D_giants_100k_%j.log

source ~/miniforge3/bin/activate
conda activate behLux

cd "$SLURM_SUBMIT_DIR/GaiaDR4"

python -u fit_gencannon_gaiadr4_half_half_uniform_2D_giants_100k.py
