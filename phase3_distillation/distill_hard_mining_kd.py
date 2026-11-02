#!/usr/bin/env python3
"""Method 5: hard-example-mining distillation (pixel OHEM + adaptive slice sampling).

The current student's MRI errors are concentrated: axial MRI ~0.85 Dice, coronal ~0.69, sagittal
~0.28, mostly under-segmentation. Uniform sampling spends most updates on slices the student already
gets right. This method focuses the teacher signal on what the student gets wrong, at two levels:

  * pixel level (OHEM): the KD KL is averaged over the top --ohem-frac pixels of each slice by
    |sigmoid(s) - sigmoid(t)| plus every pixel above --ohem-thresh disagreement, instead of all pixels
  * slice level: an EMA of every training slice's loss is tracked; at every validation the sampler
    is rebuilt with weights  base_w * (hardness / mean hardness) ^ --hard-power, clipped to
    [1/--hard-clip, --hard-clip]. Modality balance and positive fraction stay as before because
    the hardness multiplier is normalised inside each (modality, kidney / no kidney) group.

    L = gt_weight * (BCE + Dice)(s, GT)
      + kd_weight * [ T^2 KL_OHEM(t || s) + kd_dice_weight * softDice(s, t) ]

    python distill_hard_mining_kd.py --cache-dir ../data/multimodal_cache_256 --teacher-masks ../data/teacher_masks_256 \
        --arch unet --out-dir runs/distill_256/unet_hard_kd
"""

import numpy as np
import torch
import torch.nn.functional as F

from distillation.trainer import Method, bin_kl_map, masked_mean, run, soft_dice_loss


class HardMiningKD(Method):
    name = "hard_kd"
    display = "hard-mining KD"
    dynamic_sampling = True

    @staticmethod
    def add_args(ap):
        ap.add_argument(
            "--ohem-frac",
            type=float,
            default=0.1,
            help="fraction of hardest pixels per slice for KL",
        )
        ap.add_argument(
            "--ohem-thresh",
            type=float,
            default=0.3,
            help="pixels with |p_s - p_t| above this always count",
        )
        ap.add_argument(
            "--hard-ema",
            type=float,
            default=0.7,
            help="EMA factor of the per-slice hardness",
        )
        ap.add_argument(
            "--hard-power",
            type=float,
            default=1.0,
            help="0 = uniform (no slice mining)",
        )
        ap.add_argument("--hard-clip", type=float, default=5.0)
        ap.add_argument(
            "--hard-start-frac",
            type=float,
            default=0.1,
            help="no slice mining before this fraction of training",
        )

    def __init__(self, args, ctx):
        super().__init__(args, ctx)
        self.hard = None

    def config(self):
        a = self.args
        return dict(
            ohem_frac=a.ohem_frac,
            ohem_thresh=a.ohem_thresh,
            hard_ema=a.hard_ema,
            hard_power=a.hard_power,
            hard_clip=a.hard_clip,
            hard_start_frac=a.hard_start_frac,
        )

    def _ensure(self):
        if self.hard is None:
            n = len(self.ctx["dataset"])
            self.hard = np.full(n, np.nan, np.float32)

    def loss(self, outs, batch, ramp):
        a = self.args
        main, t, wk, y = outs[0], batch["t"], batch["wk"], batch["y"]
        l_gt = self.ctx["gt_crit"](outs, y)
        kl_map = bin_kl_map(main, t, a.temperature).flatten(1)  # (B, HW)
        p = torch.sigmoid(main)
        q = torch.sigmoid(t)
        dis = (p - q).abs().flatten(1).detach()
        k = max(1, int(a.ohem_frac * dis.shape[1]))
        kth = dis.topk(k, dim=1).values[:, -1:]
        sel = ((dis >= kth) | (dis > a.ohem_thresh)).float()
        kl = masked_mean((kl_map * sel).sum(1) / sel.sum(1).clamp_min(1), wk)
        kdd = soft_dice_loss(p, q, wk)
        loss = a.gt_weight * l_gt + ramp * a.kd_weight * (kl + a.kd_dice_weight * kdd)

        # per-slice hardness: BCE vs GT + disagreement with the teacher (where usable)
        with torch.no_grad():
            per = F.binary_cross_entropy_with_logits(main, y, reduction="none").mean(
                dim=(1, 2, 3)
            )
            per = per + wk * dis.mean(1)
            self.observe(batch["idx"], per)
        return loss, dict(gt=l_gt, kl_ohem=kl, kd_dice=kdd, ohem_frac=sel.mean())

    def observe(self, idx, per_sample_loss):
        self._ensure()
        idx = idx.cpu().numpy()
        v = per_sample_loss.float().cpu().numpy()
        old = self.hard[idx]
        e = self.args.hard_ema
        self.hard[idx] = np.where(np.isnan(old), v, e * old + (1 - e) * v)

    def sampling_weights(self, base_w):
        self._ensure()
        a = self.args
        if self.ctx.get("step", 0) < a.hard_start_frac * self.ctx["n_iters"]:
            return base_w
        if a.hard_power <= 0 or np.isnan(self.hard).all():
            return base_w
        ds = self.ctx["dataset"]
        h = self.hard.copy()
        mods = np.asarray(ds.modality)
        pos = np.asarray(ds.is_pos)
        mult = np.ones_like(h)
        for m in np.unique(mods):
            for pp in (True, False):
                g = (mods == m) & (pos == pp)
                if not g.any():
                    continue
                hg = h[g]
                seen = ~np.isnan(hg)
                if not seen.any():
                    continue
                mean = float(np.mean(hg[seen])) + 1e-8
                hg = np.where(seen, hg, mean)  # unseen slices: average hardness
                mg = np.clip((hg / mean) ** a.hard_power, 1 / a.hard_clip, a.hard_clip)
                mult[g] = mg / mg.mean()  # keep each group's total mass unchanged
        w = base_w.numpy() * mult
        top = np.argsort(-mult)[:5]
        print(
            f"  [hard-mining] sampler re-weighted: multiplier range {mult.min():.2f}-{mult.max():.2f}; "
            f"hardest items {[(ds.cases[ds.items[i][0]].case_id, int(ds.items[i][1])) for i in top]}",
            flush=True,
        )
        return torch.from_numpy(w)

    def state_dict(self):
        return {"hard": None if self.hard is None else torch.from_numpy(self.hard)}

    def load_state_dict(self, st):
        if st and st.get("hard") is not None:
            self.hard = st["hard"].numpy()


if __name__ == "__main__":
    run(HardMiningKD, __doc__)
