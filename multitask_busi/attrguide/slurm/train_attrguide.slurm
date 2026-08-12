#!/bin/bash
#SBATCH -J attrguide_busi
#SBATCH -o logs/train_attrguide_%j.out
#SBATCH -e logs/train_attrguide_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ENV_NAME="${ENV_NAME:-attrguide-busi}"

mkdir -p "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"

source ~/.bashrc
conda activate "${ENV_NAME}"

python -m src.training_multitask_attrguided \
  --attr_csv attributes_3cls_breast.csv \
  --precomputed_attr_emb attribute_embeddings_3cls_breast.pt
