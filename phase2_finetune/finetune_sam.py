"""Phase 2: fine-tune SAM 2 (or SAM 3) as the kidney-segmentation TEACHER.

Works with both model families through Hugging Face transformers:
  --arch sam2 : Sam2Model / Sam2Processor            (default facebook/sam2.1-hiera-large)
  --arch sam3 : Sam3TrackerModel / Sam3TrackerProcessor (default facebook/sam3, gated)

SAM 3's "tracker" head is the SAM 2-style promptable part of SAM 3 (points /
boxes -> mask), so both models are trained with the same prompt setup that won
the Phase 1 benchmark: one separate prompt per kidney.

What is trained (default):
  * image encoder  : frozen (huge, already a great feature extractor)
  * prompt encoder : trained
  * mask decoder   : trained
  Add --train-encoder to also fine-tune the image encoder at a lower LR
  (needs much more GPU memory).

Loss = BCE + Dice on the predicted mask  + 0.05 * MSE(IoU-head, true IoU).

The best checkpoint (highest validation Dice) is saved with save_pretrained(), so
it can be passed straight to the Phase 1 benchmark scripts (from inside phase1_benchmark/):
    python benchmark_CT.py  --model-id ../phase2_finetune/checkpoints/sam2_ct_mri/best --n 50 --prompt-type box ...
    python benchmark_MRI.py --model-id ../phase2_finetune/checkpoints/sam2_ct_mri/best --n 50 --prompt-type box ...

Examples (run from inside phase2_finetune/):
    # quick smoke test (a few minutes) - do this first!
    python finetune_sam.py --arch sam2 --model-id facebook/sam2.1-hiera-tiny --epochs 1 --max-train-slices 200 --max-val-slices 100

    # teacher on CT + MRI (README Phase 2)
    python finetune_sam.py --arch sam2 --modalities CT MRI --output checkpoints/sam2_ct_mri
    python finetune_sam.py --arch sam3 --modalities CT MRI --output checkpoints/sam3_ct_mri --batch-size 2

    # cross-modality transfer runs (README Phase 4)
    python finetune_sam.py --arch sam2 --modalities CT  --output checkpoints/sam2_ct_only
    python finetune_sam.py --arch sam2 --modalities MRI --output checkpoints/sam2_mri_only
"""

import argparse
import contextlib
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sam_data_utils import mask_to_box, mask_to_points

DEFAULT_MODELS = {"sam2": "facebook/sam2.1-hiera-large", "sam3": "facebook/sam3"}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model_and_processor(arch, model_id):
    if arch == "sam2":
        from transformers import Sam2Model as Model, Sam2Processor as Processor
    else:
        from transformers import Sam3TrackerModel as Model, Sam3TrackerProcessor as Processor
    processor = Processor.from_pretrained(model_id)
    model = Model.from_pretrained(model_id)
    return model, processor


def configure_trainable(model, train_encoder):
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if top in ("mask_decoder", "prompt_encoder"):
            p.requires_grad = True
        elif top == "vision_encoder":
            p.requires_grad = train_encoder
        else:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    if n_train == 0:
        raise RuntimeError("No trainable parameters found - unexpected module names.")
    print(f"Trainable params: {n_train/1e6:.2f}M / {n_total/1e6:.2f}M total")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class KidneySlices(Dataset):
    """One item = (slice, one kidney instance). Images are resized to the model's
    input size up front, so the processor's own resize is a no-op and the
    low-res mask geometry lines up exactly with our ground truth."""

    def __init__(self, items, target_hw, train, prompt, num_points, box_jitter, seed):
        self.items = items
        self.th, self.tw = target_hw
        self.train = train
        self.prompt = prompt
        self.num_points = num_points
        self.box_jitter = box_jitter
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, k = self.items[idx]
        data = np.load(path)
        image = data["image"]
        mask = data["masks"][k]

        rng = np.random.default_rng(None if self.train else self.seed + idx)
        if self.train and rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if self.train and rng.random() < 0.5:
            image, mask = image[::-1, :], mask[::-1, :]

        img = Image.fromarray(np.ascontiguousarray(image)).convert("RGB").resize((self.tw, self.th), Image.BILINEAR)
        m = Image.fromarray(np.ascontiguousarray(mask) * 255).resize((self.tw, self.th), Image.NEAREST)
        mask = (np.asarray(m) > 127).astype(np.uint8)
        if mask.sum() == 0:  # vanishing fragment after resize: fall back to a neighbour
            return self[(idx + 1) % len(self)]

        jitter = self.box_jitter if self.train else 0.0
        box = mask_to_box(mask, padding=2, jitter=jitter, rng=rng)
        points, labels = mask_to_points(mask, self.num_points, rng)
        return {"image": img, "mask": torch.from_numpy(mask), "box": box, "points": points, "labels": labels}


def collate(batch):
    return {
        "images": [b["image"] for b in batch],
        "masks": torch.stack([b["mask"] for b in batch]).float(),
        "boxes": [b["box"] for b in batch],
        "points": [b["points"] for b in batch],
        "labels": [b["labels"] for b in batch],
    }


def build_items(data_root, modalities, split, max_slices, seed):
    items = []
    for mod in modalities:
        idx_path = Path(data_root) / mod / "index.csv"
        if not idx_path.exists():
            raise FileNotFoundError(f"{idx_path} not found - run prepare_data.py first.")
        df = pd.read_csv(idx_path)
        df = df[df["split"] == split]
        for _, r in df.iterrows():
            for k in range(int(r["n_instances"])):
                items.append((str(Path(data_root) / mod / r["path"]), k))
    random.Random(seed).shuffle(items)
    if max_slices:
        items = items[:max_slices]
    return items


# ---------------------------------------------------------------------------
# Forward + loss
# ---------------------------------------------------------------------------


def make_inputs(processor, batch, prompt, device):
    kw = {"images": batch["images"], "return_tensors": "pt"}
    if prompt in ("box", "box_and_points"):
        kw["input_boxes"] = [[b] for b in batch["boxes"]]
    if prompt in ("point", "box_and_points"):
        kw["input_points"] = [[p] for p in batch["points"]]
        kw["input_labels"] = [[l] for l in batch["labels"]]
    enc = processor(**kw)
    keep = ("pixel_values", "input_points", "input_labels", "input_boxes")
    return {k: v.to(device) for k, v in enc.items() if k in keep}


def predict_logits(model, inputs, out_hw):
    out = model(**inputs, multimask_output=False)
    low = out.pred_masks[:, 0, 0:1].float()  # (B, 1, h, w) logits
    logits = F.interpolate(low, size=out_hw, mode="bilinear", align_corners=False)[:, 0]
    iou_pred = out.iou_scores[:, 0, 0].float()
    return logits, iou_pred


def dice_loss(logits, target, eps=1.0):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2))
    union = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def hard_dice_iou(logits, target):
    pred = (logits > 0).float()
    inter = (pred * target).sum(dim=(1, 2))
    psum, tsum = pred.sum(dim=(1, 2)), target.sum(dim=(1, 2))
    dice = (2 * inter) / (psum + tsum).clamp(min=1)
    iou = inter / (psum + tsum - inter).clamp(min=1)
    return dice, iou


@torch.no_grad()
def evaluate(model, processor, loader, prompt, device, amp_ctx):
    model.eval()
    dices, ious = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        inputs = make_inputs(processor, batch, prompt, device)
        target = batch["masks"].to(device)
        with amp_ctx():
            logits, _ = predict_logits(model, inputs, target.shape[-2:])
        d, i = hard_dice_iou(logits.float(), target)
        dices.append(d.cpu())
        ious.append(i.cpu())
    return torch.cat(dices).mean().item(), torch.cat(ious).mean().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=["sam2", "sam3"], default="sam2")
    p.add_argument("--model-id", default=None, help="HF id or local folder (default depends on --arch).")
    p.add_argument("--data-root", default="../data/prepared")
    p.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    p.add_argument("--output", default=None, help="Default: checkpoints/<arch>_<modalities>")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4, help="LR for mask decoder + prompt encoder.")
    p.add_argument("--train-encoder", action="store_true", help="Also fine-tune the image encoder.")
    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--prompt", choices=["box", "point", "box_and_points", "mixed"], default="mixed",
                   help="Training prompts. 'mixed' randomly picks box / box+points / points per batch "
                        "(teacher works with any prompt). Validation always uses box.")
    p.add_argument("--num-points", type=int, default=3)
    p.add_argument("--box-jitter", type=float, default=0.1, help="Random box noise (fraction of box size).")
    p.add_argument("--max-train-slices", type=int, default=None)
    p.add_argument("--max-val-slices", type=int, default=2000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_id = args.model_id or DEFAULT_MODELS[args.arch]
    out_dir = Path(args.output or f"checkpoints/{args.arch}_{'_'.join(m.lower() for m in args.modalities)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps({**vars(args), "model_id": model_id}, indent=1))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device == "cuda" else "none"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    amp_ctx = (lambda: torch.autocast(device_type="cuda", dtype=dtype)) if dtype else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    print(f"Mixed precision: {amp}")

    print(f"Loading {args.arch}: {model_id}")
    model, processor = load_model_and_processor(args.arch, model_id)
    model.to(device)
    configure_trainable(model, args.train_encoder)

    size = processor.image_processor.size
    target_hw = (size["height"], size["width"])
    print(f"Model input size: {target_hw}")

    train_items = build_items(args.data_root, args.modalities, "train", args.max_train_slices, args.seed)
    val_items = build_items(args.data_root, args.modalities, "val", args.max_val_slices, args.seed)
    print(f"Train instances: {len(train_items)} | Val instances: {len(val_items)}")
    if not train_items:
        raise RuntimeError("No training data. Did prepare_data.py run successfully?")

    train_ds = KidneySlices(train_items, target_hw, True, args.prompt, args.num_points, args.box_jitter, args.seed)
    val_ds = KidneySlices(val_items, target_hw, False, "box", args.num_points, 0.0, args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate)

    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vision_encoder")], "lr": args.lr}]
    if args.train_encoder:
        groups.append({"params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("vision_encoder")], "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * math.ceil(len(train_dl) / args.grad_accum))
    warmup = min(200, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / max(1, warmup) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))
    )

    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_loss", "val_dice", "val_iou", "minutes"])

    # Zero-shot reference on the same validation slices
    zs_dice, zs_iou = evaluate(model, processor, val_dl, "box", device, amp_ctx)
    print(f"Zero-shot val (box): Dice {zs_dice:.4f} | IoU {zs_iou:.4f}")
    best = zs_dice
    t0 = time.time()
    prompt_choices = ["box", "box_and_points", "point"]

    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.train_encoder:
            model.vision_encoder.eval()
        running, n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, 1):
            prompt = random.choices(prompt_choices, weights=[0.5, 0.3, 0.2])[0] if args.prompt == "mixed" else args.prompt
            inputs = make_inputs(processor, batch, prompt, device)
            target = batch["masks"].to(device)
            with amp_ctx():
                logits, iou_pred = predict_logits(model, inputs, target.shape[-2:])
            logits = logits.float()
            with torch.no_grad():
                _, true_iou = hard_dice_iou(logits, target)
            loss = (
                F.binary_cross_entropy_with_logits(logits, target)
                + dice_loss(logits, target)
                + 0.05 * F.mse_loss(iou_pred.float(), true_iou)
            )
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_dl):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{running / n:.4f}")

        val_dice, val_iou = evaluate(model, processor, val_dl, "box", device, amp_ctx)
        minutes = (time.time() - t0) / 60
        print(f"Epoch {epoch}: train loss {running / max(n, 1):.4f} | val Dice {val_dice:.4f} | val IoU {val_iou:.4f} | {minutes:.1f} min")
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([epoch, running / max(n, 1), val_dice, val_iou, round(minutes, 2)])

        model.save_pretrained(out_dir / "last")
        processor.save_pretrained(out_dir / "last")
        if val_dice > best:
            best = val_dice
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")
            print(f"  New best (val Dice {best:.4f}) saved to {out_dir / 'best'}")

    if not (out_dir / "best").exists():
        print("Fine-tuning never beat zero-shot on val; saving last as best for convenience.")
        model.save_pretrained(out_dir / "best")
        processor.save_pretrained(out_dir / "best")
    print(f"\nDone. Zero-shot val Dice {zs_dice:.4f} -> best fine-tuned {best:.4f}")
    print(f"Checkpoint: {out_dir / 'best'}  |  Log: {log_path}")


if __name__ == "__main__":
    main()
