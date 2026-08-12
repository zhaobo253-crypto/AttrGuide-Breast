# MultiTask-BUSI-Baseline

This repository provides the code needed to reproduce the baseline multi-task BUSI experiments for breast ultrasound segmentation and classification.

The implementation is based on the public repository [caumente/multi_task_breast_cancer](https://github.com/caumente/multi_task_breast_cancer).

## Quick Start / Usage

Follow these steps to quickly run the code and reproduce the results using the Curated BUSI dataset.

```bash
# Clone the repository
git clone https://github.com/<your_username>/MultiTask-BUSI-Baseline.git
cd MultiTask-BUSI-Baseline

# Create and activate the environment
conda create -n mt-busi-baseline python=3.9 -y
conda activate mt-busi-baseline

# Install dependencies
pip install -r requirements.txt
```

Download the BUSI Breast Ultrasound Images dataset. Since BUSI is originally organized into benign, malignant, and normal images, preprocessing is required.

Place the raw BUSI folder as follows:

```text
data/Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

Preprocessing is necessary to handle multiple segmentation masks and construct the Curated BUSI split used by this repository. The curated mapping file is provided at `data/mapping_curated_BUSI.csv`.

```bash
# Preprocess the BUSI dataset
bash scripts/preprocess_busi.sh
```

The default dataset path is already set in `src/config.yaml`:

```text
data/Curated_BUSI_128/
```

Run the multi-task training:

```bash
# Run the training
bash scripts/train_multitask.sh
```

Alternatively, the training can be launched directly with:

```bash
python -m src.training_multitask
```

The results are saved to:

```text
runs/<timestamp>_MTnnUNet_24_batch_2_benign_malignant_normal/
```

The classification accuracy is reported in:

```text
classification_results.xlsx
```

## Environment

The experiments were run with Python 3.9 and PyTorch 2.0.1.

```bash
conda env create -f environment.yml
conda activate mt-busi-baseline
```

Alternatively:

```bash
conda create -n mt-busi-baseline python=3.9 -y
conda activate mt-busi-baseline
pip install -r requirements.txt
```

## Data

Download the BUSI dataset and place the raw folder exactly as:

```text
data/Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

The curated BUSI mapping file used for preprocessing is provided at:

```text
data/mapping_curated_BUSI.csv
```

Preprocess the dataset:

```bash
bash scripts/preprocess_busi.sh
```

This creates:

```text
data/Curated_BUSI_128/
```

## Training

Run the multi-task model:

```bash
bash scripts/train_multitask.sh
```

For SLURM clusters:

```bash
sbatch slurm/train_multitask.slurm
```

## Outputs

Training results are saved under:

```text
runs/<timestamp>_<experiment_name>/
```

The main files are:

```text
classification_results.xlsx
results_segmentation.xlsx
execution.log
fold_*/model_<timestamp>_fold_*
```

Classification accuracy is reported in `classification_results.xlsx`.

## Pretrained Weights

Pretrained checkpoints can be placed under `weights/` or under the corresponding `runs/` folder before evaluation.

Download link: to be added.
