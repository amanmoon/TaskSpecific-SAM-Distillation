#!/usr/bin/env python3
"""Method 3: channel-wise distillation (CWD, Shu et al., ICCV 2021) for a binary segmenter.

CWD turns every channel of a map into a probability distribution over spatial locations
(softmax over H x W with temperature tau) and matches student to teacher with KL. For segmentation
this transfers "where the activation mass is" rather than per-pixel values, which suits
a student that is much smaller than the teacher.

  * logit CWD: the 1-channel kidney logit map, on slices where the teacher sees a kidney
    (on empty slices the teacher distribution is flat and carries no information)
  * feature CWD (with --teacher-features): adapter(student stride-16 bottleneck) -> 256 channels,
    channel-wise spatial KL against the SAM2 image embedding, on every slice with features
  * pixel KD is kept with a small weight (--pixel-kd-weight) to anchor the absolute calibration that a
    spatial softmax cannot see

    L = gt_weight * (BCE + Dice)(s, GT)
      + kd_weight * [ cwd_logit_weight * tau^2 KL(softmax_HW(t/tau) || softmax_HW(s/tau))
                      + pixel_kd_weight * (T^2 KL + softDice)(s, t) ]
      + feat_weight * tau_f^2 * mean_c KL(softmax_HW(F_t,c / tau_f) || softmax_HW(A(F_s)_c / tau_f))

    python distill_cwd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --teacher-features ../data/teacher_features_256 --arch unet --out-dir runs/distill_256/unet_cwd
"""

import torch
import torch.nn.functional as F

from distillation.kd import FeatureAdapter
from distillation.trainer import Method, bin_kl_map, masked_mean, run, soft_dice_loss


def spatial_kl(s: torch.Tensor, t: torch.Tensor, tau: float) -> torch.Tensor:
    """(B, C, H, W) -> (B,) mean over channels of tau^2 KL(softmax_HW(t/tau) || softmax_HW(s/tau))."""
    b, c = s.shape[:2]
    s = s.reshape(b, c, -1) / tau
    t = t.reshape(b, c, -1) / tau
    kl = (F.softmax(t, -1) * (F.log_softmax(t, -1) - F.log_softmax(s, -1))).sum(-1)
    return kl.mean(1) * tau * tau


class ChannelWiseKD(Method):
    name = "cwd"
    display = "channel-wise KD"
    uses_features = True

    @staticmethod
    def add_args(ap):
        ap.add_argument(
            "--cwd-tau",
            type=float,
            default=4.0,
            help="temperature of the logit spatial softmax",
        )
        ap.add_argument(
            "--cwd-logit-weight",
            type=float,
            default=0.3,
            help="spatial-softmax KL on the logit map (1.0 slowed early convergence in tests)",
        )
        ap.add_argument(
            "--pixel-kd-weight",
            type=float,
            default=1.0,
            help="weight of the plain pixel KD anchor",
        )
        ap.add_argument(
            "--feat-weight",
            type=float,
            default=1.0,
            help="feature CWD (only with --teacher-features)",
        )
        ap.add_argument("--feat-tau", type=float, default=4.0)

    def __init__(self, args, ctx):
        super().__init__(args, ctx)
        self.adapter = None
        if ctx["use_feat"]:
            self.adapter = FeatureAdapter(
                ctx["tap"].out.shape[1], int(ctx["fmeta"]["channels"])
            )

    def extra_modules(self):
        return {"adapter": self.adapter} if self.adapter is not None else {}

    def config(self):
        a = self.args
        return dict(
            cwd_tau=a.cwd_tau,
            cwd_logit_weight=a.cwd_logit_weight,
            pixel_kd_weight=a.pixel_kd_weight,
            feat_weight=a.feat_weight if self.adapter is not None else 0.0,
            feat_tau=a.feat_tau,
        )

    def loss(self, outs, batch, ramp):
        a = self.args
        main, t, wk = outs[0], batch["t"], batch["wk"]
        l_gt = self.ctx["gt_crit"](outs, batch["y"])
        has_kidney = (t.flatten(1).max(1).values > 0).float() * wk
        cwd = masked_mean(spatial_kl(main, t, a.cwd_tau), has_kidney)
        kl = masked_mean(bin_kl_map(main, t, a.temperature).mean(dim=(1, 2, 3)), wk)
        kdd = soft_dice_loss(torch.sigmoid(main), torch.sigmoid(t), wk)
        l_kd = a.cwd_logit_weight * cwd + a.pixel_kd_weight * (
            kl + a.kd_dice_weight * kdd
        )
        loss = a.gt_weight * l_gt + ramp * a.kd_weight * l_kd
        logs = dict(gt=l_gt, cwd=cwd, kl=kl, kd_dice=kdd)
        if self.adapter is not None:
            s_feat = self.adapter(self.ctx["tap"].out.float())
            f = batch["f"].float()
            if s_feat.shape[-2:] != f.shape[-2:]:
                s_feat = F.interpolate(
                    s_feat, size=f.shape[-2:], mode="bilinear", align_corners=False
                )
            l_feat = masked_mean(spatial_kl(s_feat, f, a.feat_tau), batch["wf"])
            loss = loss + ramp * a.feat_weight * l_feat
            logs["feat_cwd"] = l_feat
        return loss, logs


if __name__ == "__main__":
    run(ChannelWiseKD, __doc__)
