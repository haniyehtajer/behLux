#!/bin/bash
#SBATCH --job-name=gencannon_giants_opt_100k_uniform_2D_smaller_bins
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=gencannon_giants_opt_100k_uniform_2D_smaller_bins_%j.log

source ~/miniforge3/bin/activate
conda activate behLux

cd "$SLURM_SUBMIT_DIR/GaiaDR4/optimizer_experiment"

python -u fit_gencannon_gaiadr4_opt_uniform_2D_giants_100k_smaller_bins.py
