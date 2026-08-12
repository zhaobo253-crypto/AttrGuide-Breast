# BUSI Multi-task Reproduction

This folder provides the code needed to reproduce the BUSI multi-task experiments for:

1. the baseline multi-task breast ultrasound segmentation and classification model;
2. the AttrGuide-enhanced multi-task model.

Both experiments use the same Curated BUSI preprocessing pipeline.

## Quick Start / Usage

```bash
# Clone the repository
git clone https://github.com/zhaobo253-crypto/AttrGuide.git
cd AttrGuide/multitask_busi

# Create and activate the environment
conda create -n attrguide-busi python=3.9 -y
conda activate attrguide-busi

# Install dependencies
pip install -r requirements.txt
```

Download the BUSI Breast Ultrasound Images dataset and place the raw folder in both experiment directories:

```text
baseline/data/Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/

attrguide/data/Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

Run the baseline multi-task experiment:

```bash
cd baseline
bash scripts/preprocess_busi.sh
bash scripts/train_multitask.sh
cd ..
```

Run the AttrGuide-enhanced multi-task experiment:

```bash
cd attrguide
bash scripts/preprocess_busi.sh
bash scripts/train_attrguide.sh
cd ..
```

The results are saved under:

```text
baseline/runs/
attrguide/runs/
```

The classification accuracy is reported in:

```text
classification_results.xlsx
```

## Pretrained Weights

The pretrained checkpoints for the BUSI multi-task experiments are available via Baidu Netdisk:

```text
Link: https://pan.baidu.com/s/18Ty5TMX2WRBkhU_5C99Iqg?pwd=7gas
Extraction code: 7gas
```

After downloading, place the files as follows:

```text
baseline/weights/
  fold_0/model_fold_0
  fold_1/model_fold_1
  fold_2/model_fold_2
  fold_3/model_fold_3

attrguide/weights/
  fold_0/model_fold_0
  fold_1/model_fold_1
  fold_2/model_fold_2
  fold_3/model_fold_3
```

## Repository Structure

```text
baseline/     Baseline multi-task model
attrguide/    AttrGuide-enhanced multi-task model
```

Each subdirectory contains its own README, configuration file, preprocessing script, and training script.
