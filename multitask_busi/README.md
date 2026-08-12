# AttrGuide-BUSI-Reproduction

This repository provides the code needed to reproduce the BUSI experiments for:

1. the baseline multi-task breast ultrasound segmentation and classification model;
2. the attribute-guided multi-task model.

Both experiments use the same Curated BUSI preprocessing pipeline.

## Quick Start / Usage

```bash
# Clone the repository
git clone https://github.com/zhaobo253-crypto/AttrGuide-BUSI-Reproduction.git
cd AttrGuide-BUSI-Reproduction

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

Run the attribute-guided multi-task experiment:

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

## Repository Structure

```text
baseline/     Baseline multi-task model
attrguide/    Attribute-guided multi-task model
```

Each subdirectory contains its own README, configuration file, preprocessing script, and training script.
