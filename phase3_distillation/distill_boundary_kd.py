#!/usr/bin/env python3
"""Method 2: boundary- and uncertainty-aware distillation (BPKD-style body / edge decomposition).

Plain pixel KD averages over 256 x 256 pixels, most of them easy background, so the teacher's
most useful knowledge (where exactly the kidney boundary runs, which ambiguous pixels belong to
the kidney) gets a tiny share of the gradient. This method re-weights the KD term:

  * edge band  E  = pixels within --edge-width px of the teacher (or GT) kidney boundary
  * body       B  = teacher kidney interior (prob > 0.5) minus the edge band
  * pixel weight  W = 1 + edge_boost * E + entropy_boost * H(teacher) / log 2

    L = gt_weight * (BCE + Dice)(student, GT)
      + kd_weight * [ mean(W * T^2 KL(t || s)) / mean(W)
                      + kd_dice_weight * softDice_body(s, t)
                      + edge_dice_weight * softDice_edge(s, t) ]

Teacher entropy is high exactly where SAM2 is unsure (partial-volume boundary, cysts, fused
kidney/liver contrast in MRI), so those pixels get the teacher's soft target with more weight.

    python distill_boundary_kd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --arch unet --out-dir runs/distill_256/unet_boundary_kd
"""

import math

import torch
import torch.nn.functional as F

from distillation.trainer import Method, bin_kl_map, masked_mean, run, soft_dice_loss


def boundary_band(m: torch.Tensor, width: int) -> torch.Tensor:
    """Binary mask (B,1,H,W) -> band of pixels within `width` px of its boundary."""
    k = 2 * width + 1
    dil = F.max_pool2d(m, k, 1, width)
    ero = -F.max_pool2d(-m, k, 1, width)
    return (dil - ero).clamp(0, 1)


class BoundaryKD(Method):
    name = "boundary_kd"
    display = "boundary-aware KD"

    @staticmethod
    def add_args(ap):
        ap.add_argument(
            "--edge-width",
            type=int,
            default=3,
            help="half width of the boundary band (px)",
        )
        ap.add_argument(
            "--edge-boost",
            type=float,
            default=4.0,
            help="extra KL weight inside the band",
        )
        ap.add_argument(
            "--entropy-boost",
            type=float,
            default=2.0,
            help="extra KL weight x normalised teacher entropy",
        )
        ap.add_argument(
            "--edge-dice-weight",
            type=float,
            default=1.0,
            help="soft Dice vs teacher inside the band",
        )
        ap.add_argument(
            "--edge-source",
            default="union",
            choices=["teacher", "gt", "union"],
            help="which mask defines the boundary band",
        )

    def config(self):
        a = self.args
        return dict(
            edge_width=a.edge_width,
            edge_boost=a.edge_boost,
            entropy_boost=a.entropy_boost,
            edge_dice_weight=a.edge_dice_weight,
            edge_source=a.edge_source,
        )

    def kd_terms(self, main, outs, batch):
        a = self.args
        t, wk, y = batch["t"], batch["wk"], batch["y"]
        q = torch.sigmoid(t)
        tmask = (q > 0.5).float()
        if a.edge_source == "teacher":
            band = boundary_band(tmask, a.edge_width)
        elif a.edge_source == "gt":
            band = boundary_band(y, a.edge_width)
        else:
            band = torch.maximum(
                boundary_band(tmask, a.edge_width), boundary_band(y, a.edge_width)
            )
        qc = q.clamp(1e-6, 1 - 1e-6)
        ent = -(qc * qc.log() + (1 - qc) * (1 - qc).log()) / math.log(2.0)
        W = 1.0 + a.edge_boost * band + a.entropy_boost * ent
        kl_map = bin_kl_map(main, t, a.temperature)
        kl = masked_mean((W * kl_map).mean(dim=(1, 2, 3)) / W.mean(dim=(1, 2, 3)), wk)
        p = torch.sigmoid(main)
        wk4 = wk.view(-1, 1, 1, 1)
        body = (tmask * (1 - band)).clamp(0, 1)
        # body Dice compares student and teacher on the whole slice except the band, so false
        # positives far from the kidney are still penalised
        body_d = soft_dice_loss(p, q, wk4 * (1 - band))
        edge_d = soft_dice_loss(p, q, wk4 * band)
        loss = kl + a.kd_dice_weight * body_d + a.edge_dice_weight * edge_d
        return loss, {
            "kl_w": kl,
            "body_dice": body_d,
            "edge_dice": edge_d,
            "band_frac": band.mean(),
            "body_frac": body.mean(),
        }


if __name__ == "__main__":
    run(BoundaryKD, __doc__)
