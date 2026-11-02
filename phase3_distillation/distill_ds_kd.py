#!/usr/bin/env python3
"""Method 1: deep-supervised, multi-scale logit distillation.

The student gets auxiliary heads at 1/2, 1/4 and 1/8 resolution (deep supervision is switched on
automatically). Every head is trained on GT *and* on the teacher's soft mask, downsampled by
averaging teacher probabilities. Coarse heads learn "where are the kidneys" from the teacher
(the coarse decisions where the current student fails on coronal / sagittal MRI: whole kidneys
missed, recall << precision), fine heads learn the boundary.

    L = gt_weight * sum_i w_i (BCE + Dice)(s_i, GT_i)
      + kd_weight * sum_i w_i [ T^2 KL(t_i || s_i) + kd_dice_weight * softDice(s_i, t_i) ]
    w_i = 1, 1/2, 1/4, 1/8 (normalised), as in nnU-Net

Works best with the new students (resenc_unet, convnext_unet, unet_mhsa, mobile_unet), which have
multi-resolution heads. With unet / attention_unet / resunet it falls back to the main output.

    python distill_ds_kd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --arch resenc_unet --out-dir runs/distill_256/resenc_unet_ds_kd
"""

from distillation.trainer import (
    Method,
    bin_kl_map,
    down_logit,
    ds_weights,
    masked_mean,
    run,
    soft_dice_loss,
)

import torch


class DeepSupervisedKD(Method):
    name = "ds_kd"
    display = "multi-scale DS-KD"
    force_deep_supervision = True

    @staticmethod
    def add_args(ap):
        ap.add_argument(
            "--ds-kd-scales",
            type=int,
            default=4,
            help="number of heads that get KD (1 = main only)",
        )

    def config(self):
        return dict(ds_kd_scales=self.args.ds_kd_scales)

    def kd_terms(self, main, outs, batch):
        a = self.args
        t, wk = batch["t"], batch["wk"]
        heads = outs[: max(1, a.ds_kd_scales)]
        kl_tot = dice_tot = 0.0
        for w, o in zip(ds_weights(len(heads)), heads):
            tt = t if o.shape[-2:] == t.shape[-2:] else down_logit(t, o.shape[-2:])
            kl_tot = kl_tot + w * masked_mean(
                bin_kl_map(o, tt, a.temperature).mean(dim=(1, 2, 3)), wk
            )
            dice_tot = dice_tot + w * soft_dice_loss(
                torch.sigmoid(o), torch.sigmoid(tt), wk
            )
        return kl_tot + a.kd_dice_weight * dice_tot, {"kl": kl_tot, "kd_dice": dice_tot}


if __name__ == "__main__":
    run(DeepSupervisedKD, __doc__)
