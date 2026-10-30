"""SAM2 -> U-Net knowledge distillation on top of the multimodal (CT + MRI) slice cache.

    teacher.py  - load the fine-tuned SAM2 teacher, rebuild teacher-resolution slices that are
                  pixel-aligned with the cache, per-kidney box prompts, batched inference
    targets.py  - on-disk store for teacher outputs (soft masks / encoder features)
    kd.py       - student-side pieces: dataset, joint augmentation, KD + feature losses, hooks
"""
