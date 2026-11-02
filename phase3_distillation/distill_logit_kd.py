#!/usr/bin/env python3
"""Method 0 (baseline): pixel-wise logit KD, the loss of train_distilled_unet.py, on the shared trainer.

    L = gt_weight * (BCE + Dice)(student, GT)
      + kd_weight * [ T^2 KL(sigmoid(t/T) || sigmoid(s/T)) + kd_dice_weight * softDice(sigmoid(s), sigmoid(t)) ]

Use this to compare architectures under the original distillation loss, e.g.

    python distill_logit_kd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --arch resenc_unet --deep-supervision --out-dir runs/distill_256/resenc_unet_logit_kd
"""

from distillation.trainer import Method, run


class LogitKD(Method):
    """Pixel-wise logit KD (Hinton-style, binary) + soft Dice to the teacher."""

    name = "logit_kd"
    display = "logit KD"


if __name__ == "__main__":
    run(LogitKD, __doc__)
