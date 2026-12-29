#!/bin/bash
#SBATCH --job-name=gencannon_dwarfs_all_training_data_uniform
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=gencannon_dwarfs_all_training_data_uniform_%j.log

source ~/miniforge3/bin/activate
conda activate behLux

cd "$SLURM_SUBMIT_DIR/GaiaDR4"

python -u fit_on_all_training_data_m_h_uniform_dwarfs.py
