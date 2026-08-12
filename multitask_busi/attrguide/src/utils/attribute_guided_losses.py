#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Attribute-guided loss for the fused classification branch.

The loss combines the fused classification objective, attribute prediction,
and attribute-prior regularization.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeGuidedLoss(nn.Module):
    """Attribute-guided loss for multi-task breast ultrasound classification."""

    def __init__(
        self,
        lambda_fus: float = 0.5,
        lambda_reg: float = 0.3,
        lambda_attr_pred: float = 0.2,
    ):
        super(AttributeGuidedLoss, self).__init__()
        self.lambda_fus = lambda_fus
        self.lambda_reg = lambda_reg
        self.lambda_attr_pred = lambda_attr_pred

    def forward(
        self,
        outputs: dict,
        labels: torch.Tensor,
        attr_labels: Optional[torch.Tensor] = None,
        class_attr_map: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            outputs: Model output dictionary. It must contain attr_logits and can
                optionally contain fus_logits and attr_embed.
            labels: Class labels with shape (B,).
            attr_labels: Optional multi-label attribute targets with shape
                (B, num_attrs).
            class_attr_map: Optional class-attribute prior with shape
                (num_classes, num_attrs).
        """
        fus_logits = outputs.get("fus_logits")
        attr_logits = outputs["attr_logits"]

        loss_fus = torch.tensor(0.0, device=labels.device)
        if fus_logits is not None:
            loss_fus = F.cross_entropy(fus_logits, labels)

        loss_attr_pred = torch.tensor(0.0, device=labels.device)
        if attr_labels is not None:
            loss_attr_pred = F.binary_cross_entropy_with_logits(
                attr_logits, attr_labels.float()
            )

        loss_reg = torch.tensor(0.0, device=labels.device)
        if class_attr_map is not None:
            target_attrs = class_attr_map[labels]
            if "attr_embed" in outputs and outputs["attr_embed"] is not None:
                attr_embed = outputs["attr_embed"]
            else:
                attr_embed = torch.sigmoid(attr_logits)
            attr_embed_norm = F.normalize(attr_embed, p=2, dim=-1)
            target_attrs_norm = F.normalize(target_attrs.float(), p=2, dim=-1)
            loss_reg_mse = F.mse_loss(attr_embed, target_attrs, reduction="mean")
            loss_reg_cos = 1.0 - (attr_embed_norm * target_attrs_norm).sum(dim=-1).mean()
            loss_reg = loss_reg_mse + 0.2 * loss_reg_cos

        loss = self.lambda_fus * loss_fus + self.lambda_reg * loss_reg
        if attr_labels is not None:
            loss = loss + self.lambda_attr_pred * loss_attr_pred

        return {
            "loss": loss,
            "loss_fus": loss_fus,
            "loss_attr_pred": loss_attr_pred,
            "loss_reg": loss_reg,
        }


def compute_classification_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 classification accuracy."""
    preds = logits.argmax(dim=1)
    correct = (preds == labels).float().sum()
    return (correct / labels.size(0)).item()


def compute_per_class_accuracy_from_predictions(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    """Compute per-class accuracy from predicted labels."""
    preds = preds.flatten().long()
    labels = labels.flatten().long()
    assert len(preds) == len(labels)
    per_class_acc = {}
    for class_idx in range(num_classes):
        mask = labels == class_idx
        if mask.any():
            class_correct = (preds[mask] == labels[mask]).float().sum()
            class_total = mask.float().sum()
            per_class_acc[class_idx] = (class_correct / class_total).item()
    return per_class_acc
