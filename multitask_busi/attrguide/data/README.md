# Data Directory

Place the raw BUSI dataset in this directory before preprocessing:

```text
data/Dataset_BUSI_with_GT/
  benign/
  malignant/
  normal/
```

The curated mapping file is already provided as:

```text
data/mapping_curated_BUSI.csv
```

Run preprocessing from the repository root:

```bash
bash scripts/preprocess_busi.sh
```

The processed dataset will be written to:

```text
data/Curated_BUSI_128/
```
