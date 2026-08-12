#!/bin/bash
set -euo pipefail

python -m src.training_multitask_attrguided \
  --attr_csv attributes_3cls_breast.csv \
  --precomputed_attr_emb attribute_embeddings_3cls_breast.pt
