#!/usr/bin/env python3
"""Method 4: structured knowledge distillation (Liu et al., CVPR 2019 / TPAMI 2020), pair-wise part.

Per-pixel KD treats pixels independently. Structured KD also transfers the *relations* between
locations: for every pair of positions (i, j) on the stride-16 grid, the cosine similarity of the
teacher's SAM2 image-embedding vectors is the target for the cosine similarity of the student's
bottleneck vectors. No adapter is needed (similarities are channel-count free), so the student is
free to use its own feature space as long as "which regions look alike" matches SAM2.

Kidneys vs. liver / spleen / bowel in MRI is mostly a relational problem (they can have similar
intensity, but SAM2's embedding separates them), so this targets the coronal/sagittal MRI misses.

    L = gt_weight * (BCE + Dice)(s, GT)
      + kd_weight * (T^2 KL + softDice)(s, t)                    pixel-wise
      + pair_weight * mean_ij (a^s_ij - a^t_ij)^2                pair-wise, a_ij = cos(f_i, f_j)
      [+ kidney_pair_boost: pairs that involve a teacher-kidney cell count extra]

Needs the teacher feature store:
    python export_teacher_features.py --cache-dir ../data/multimodal_cache_256 --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best \
        --out ../data/teacher_features_256 --norm-config ../data/teacher_norm.json
    python distill_structured_kd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --teacher-features ../data/teacher_features_256 --arch unet --out-dir runs/distill_256/unet_structured_kd
"""

import torch
import torch.nn.functional as F

from distillation.trainer import Method, masked_mean, run


def affinity(f: torch.Tensor) -> torch.Tensor:
    """(B, C, G, G) -> (B, N, N) cosine-similarity matrix, N = G*G."""
    f = F.normalize(f.flatten(2), dim=1)
    return torch.bmm(f.transpose(1, 2), f)


class StructuredKD(Method):
    name = "structured_kd"
    display = "structured (pair-wise) KD"
    needs_features = True

    @staticmethod
    def add_args(ap):
        ap.add_argument("--pair-weight", type=float, default=1.0)
        ap.add_argument(
            "--pair-pool",
            type=int,
            default=1,
            help="extra average-pooling of the grid before the affinity (memory: N^2)",
        )
        ap.add_argument(
            "--kidney-pair-boost",
            type=float,
            default=2.0,
            help="extra weight for pairs where either cell contains teacher kidney",
        )

    def config(self):
        a = self.args
        return dict(
            pair_weight=a.pair_weight,
            pair_pool=a.pair_pool,
            kidney_pair_boost=a.kidney_pair_boost,
        )

    def loss(self, outs, batch, ramp):
        a = self.args
        loss, logs = super().loss(outs, batch, ramp)
        s_feat = self.ctx["tap"].out.float()
        f = batch["f"].float()
        g = f.shape[-1] // max(a.pair_pool, 1)
        if s_feat.shape[-1] != g:
            s_feat = F.adaptive_avg_pool2d(s_feat, g)
        if f.shape[-1] != g:
            f = F.adaptive_avg_pool2d(f, g)
        diff = (affinity(s_feat) - affinity(f)).pow(2)  # (B, N, N)
        if a.kidney_pair_boost > 0:
            k = (
                (F.adaptive_max_pool2d(torch.sigmoid(batch["t"]), g) > 0.5)
                .float()
                .flatten(1)
            )  # (B, N)
            pw = 1 + a.kidney_pair_boost * torch.maximum(k[:, :, None], k[:, None, :])
            per = (diff * pw).mean(dim=(1, 2)) / pw.mean(dim=(1, 2))
        else:
            per = diff.mean(dim=(1, 2))
        l_pair = masked_mean(per, batch["wf"])
        logs["pair"] = l_pair
        return loss + ramp * a.pair_weight * l_pair, logs


if __name__ == "__main__":
    run(StructuredKD, __doc__)
