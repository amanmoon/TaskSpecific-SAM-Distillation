"""BCE + soft Dice loss for binary kidney segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.bw, self.dw, self.smooth = bce_weight, dice_weight, smooth

    def _single(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        # batch-level soft Dice: stable even when many samples have no kidney
        inter = (p * target).sum()
        dice = 1 - (2 * inter + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return self.bw * bce + self.dw * dice

    def forward(self, logits, target):
        if isinstance(logits, (list, tuple)):  # deep supervision
            return sum(self._single(l, target) for l in logits) / len(logits)
        return self._single(logits, target)
