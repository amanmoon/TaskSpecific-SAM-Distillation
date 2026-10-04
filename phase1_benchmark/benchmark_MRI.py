import argparse
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Sam2Model, Sam2Processor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def load_nifti(path: Path):

    if not path.exists():
        raise FileNotFoundError(f"NIfTI file does not exist: {path}")

    img = nib.load(str(path))

    data = img.get_fdata(dtype=np.float32)

    affine = np.asarray(img.affine)

    return data, affine


def save_nifti(data: np.ndarray, affine: np.ndarray, output_path: Path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    img = nib.Nifti1Image(
        data.astype(np.uint8),
        affine,
    )

    nib.save(
        img,
        str(output_path),
    )


def find_cases(data_dir: Path):

    cases = []

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist:\n{data_dir}")

    logging.info(
        "Searching for cases in: %s",
        data_dir,
    )

    for case_dir in sorted(data_dir.iterdir()):
        if not case_dir.is_dir():
            continue

        case_id = case_dir.name

        mri_candidates = [
            case_dir / "mri.nii",
            case_dir / "mri.nii.gz",
            case_dir / "image.nii",
            case_dir / "image.nii.gz",
        ]

        mri_path = None

        for candidate in mri_candidates:
            if candidate.exists():
                mri_path = candidate

                break

        if mri_path is None:
            logging.warning(
                "Skipping %s: MRI not found",
                case_id,
            )

            continue

        seg_dir = case_dir / "segmentations"

        if not seg_dir.exists():
            logging.warning(
                "Skipping %s: segmentations directory not found",
                case_id,
            )

            continue

        left_candidates = [
            seg_dir / "kidney_left.nii",
            seg_dir / "kidney_left.nii.gz",
        ]

        left_path = None

        for candidate in left_candidates:
            if candidate.exists():
                left_path = candidate

                break

        right_candidates = [
            seg_dir / "kidney_right.nii",
            seg_dir / "kidney_right.nii.gz",
        ]

        right_path = None

        for candidate in right_candidates:
            if candidate.exists():
                right_path = candidate

                break

        if left_path is None:
            logging.warning(
                "Skipping %s: left kidney mask not found",
                case_id,
            )

            continue

        if right_path is None:
            logging.warning(
                "Skipping %s: right kidney mask not found",
                case_id,
            )

            continue

        cases.append(
            {
                "case_id": case_id,
                "mri": mri_path,
                "left": left_path,
                "right": right_path,
            }
        )

    return cases


def load_kidney_masks(
    left_path: Path,
    right_path: Path,
    expected_shape,
):
    """Load left/right kidney masks separately and return binary masks."""

    left, left_affine = load_nifti(left_path)
    right, right_affine = load_nifti(right_path)

    logging.info("Left kidney shape:  %s", left.shape)
    logging.info("Right kidney shape: %s", right.shape)

    if left.shape != expected_shape:
        raise ValueError(
            "MRI and LEFT kidney shapes do not match.\\n"
            f"MRI:  {expected_shape}\\n"
            f"LEFT: {left.shape}\\n"
            f"File: {left_path}"
        )

    if right.shape != expected_shape:
        raise ValueError(
            "MRI and RIGHT kidney shapes do not match.\\n"
            f"MRI:   {expected_shape}\\n"
            f"RIGHT: {right.shape}\\n"
            f"File:  {right_path}"
        )

    left_mask = (left > 0).astype(np.uint8)
    right_mask = (right > 0).astype(np.uint8)

    return left_mask, right_mask

def normalize_ct_slice(
    slice_image: np.ndarray,
    window_center: float,
    window_width: float,
):
    """Use the same fixed-window RGB preprocessing as Script 1."""
    if window_width <= 0:
        raise ValueError("--window-width must be > 0.")

    arr = np.asarray(slice_image, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    lower = window_center - window_width / 2.0
    upper = window_center + window_width / 2.0

    arr = np.clip(arr, lower, upper)
    gray = ((arr - lower) / (upper - lower) * 255.0).astype(np.uint8)

    rgb = np.stack([gray, gray, gray], axis=-1)
    return Image.fromarray(rgb)


def dice_score(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
):

    prediction = prediction.astype(bool)

    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        ground_truth,
    ).sum()

    prediction_size = prediction.sum()

    ground_truth_size = ground_truth.sum()

    denominator = prediction_size + ground_truth_size

    if denominator == 0:
        return 1.0

    return float(2.0 * intersection / denominator)


def iou_score(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
):

    prediction = prediction.astype(bool)

    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        ground_truth,
    ).sum()

    union = np.logical_or(
        prediction,
        ground_truth,
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def load_sam2(
    model_id: str,
    device: str,
):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but CUDA is not available.")
        torch_device = torch.device("cuda")
        logging.info(
            "Using CUDA device: %s",
            torch.cuda.get_device_name(0),
        )
    else:
        torch_device = torch.device("cpu")
        logging.info("Using CPU")

    logging.info("Loading SAM2 model: %s", model_id)

    processor = Sam2Processor.from_pretrained(model_id)
    model = Sam2Model.from_pretrained(model_id)
    model.to(torch_device)
    model.eval()

    logging.info("SAM2 loaded successfully.")

    return {
        "processor": processor,
        "model": model,
        "device": torch_device,
    }


def mask_to_point_prompts(mask: np.ndarray, n_points: int, rng):
    """Sample up to n_points positive pixels using Script 1's seeded RNG."""
    if n_points <= 0:
        raise ValueError("--num-points must be greater than 0.")

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Cannot create point prompts from an empty kidney mask.")

    actual_points = min(n_points, len(xs))
    indices = rng.choice(len(xs), size=actual_points, replace=False)
    points = [[float(xs[i]), float(ys[i])] for i in indices]
    labels = [1] * actual_points
    return points, labels


def mask_to_box_prompt(mask: np.ndarray, padding: int = 2):
    """Create a padded box using Script 1's box-prompt pipeline."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Cannot create a box prompt from an empty kidney mask.")

    h, w = mask.shape
    x_min = max(0, int(xs.min()) - padding)
    y_min = max(0, int(ys.min()) - padding)
    x_max = min(w - 1, int(xs.max()) + padding)
    y_max = min(h - 1, int(ys.max()) + padding)

    if x_max <= x_min:
        x_max = min(w - 1, x_min + 1)
    if y_max <= y_min:
        y_max = min(h - 1, y_min + 1)

    return [float(x_min), float(y_min), float(x_max), float(y_max)]


def parse_points(value: str):

    points = []

    for item in value.split(";"):
        item = item.strip()

        if not item:
            continue

        parts = item.split(",")

        if len(parts) != 2:
            raise ValueError(
                "Invalid point prompt. Expected 'x,y' or 'x1,y1;x2,y2;...'."
            )

        x = float(parts[0])
        y = float(parts[1])

        points.append([x, y])

    if not points:
        raise ValueError("At least one prompt point is required.")

    return points


def parse_box(value: str):

    parts = [item.strip() for item in value.split(",")]

    if len(parts) != 4:
        raise ValueError("Invalid box prompt. Expected 'x_min,y_min,x_max,y_max'.")

    box = [float(part) for part in parts]

    x_min, y_min, x_max, y_max = box

    if x_max <= x_min or y_max <= y_min:
        raise ValueError(
            "Invalid box prompt: x_max must be > x_min and y_max must be > y_min."
        )

    return box


def prompted_sam2_segment(
    sam2,
    image: Image.Image,
    prompt_type: str,
    prompt_points=None,
    prompt_labels=None,
    prompt_box=None,
):

    processor = sam2["processor"]
    model = sam2["model"]
    device = sam2["device"]

    if prompt_type == "point":
        if not prompt_points:
            raise ValueError("Point prompting requires --prompt-points.")

        if prompt_labels is None:
            prompt_labels = [1] * len(prompt_points)

        if len(prompt_points) != len(prompt_labels):
            raise ValueError(
                "The number of prompt labels must match the number of prompt points."
            )

        # Processor shape:
        # image -> object -> point -> [x, y]
        input_points = [[prompt_points]]
        input_labels = [[prompt_labels]]

        inputs = processor(
            images=image,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        )

    elif prompt_type == "box":
        if prompt_box is None:
            raise ValueError("Box prompting requires --prompt-box.")

        # Processor shape:
        # image -> box -> [x_min, y_min, x_max, y_max]
        input_boxes = [[prompt_box]]

        inputs = processor(
            images=image,
            input_boxes=input_boxes,
            return_tensors="pt",
        )

    else:
        raise ValueError(f"Unsupported prompt type: {prompt_type}")

    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(
            **inputs,
            multimask_output=False,
        )

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
    )[0]

    mask = masks

    if torch.is_tensor(mask):
        mask = mask.cpu().numpy()

    mask = np.asarray(mask)

    if mask.ndim == 4:
        # [num_objects, num_masks, H, W]
        mask = mask[0, 0]
    elif mask.ndim == 3:
        # [num_objects, H, W] OR [num_masks, H, W]
        mask = mask[0]
    elif mask.ndim != 2:
        raise RuntimeError(f"Unexpected SAM2 mask shape: {mask.shape}")

    return (mask > 0).astype(np.uint8)


def process_case(
    case,
    sam2,
    output_dir,
    save_prediction,
    save_gt,
    prompt_type,
    prompt_points,
    prompt_labels,
    prompt_box,
    prompt_source,
    num_points,
    window_center,
    window_width,
    rng,
):
    case_id = case["case_id"]

    mri_path = case["mri"]

    left_path = case["left"]

    right_path = case["right"]

    logging.info("")
    logging.info("=" * 70)
    logging.info(
        "Processing case: %s",
        case_id,
    )
    logging.info("=" * 70)

    logging.info(
        "MRI:   %s",
        mri_path,
    )

    logging.info(
        "LEFT:  %s",
        left_path,
    )

    logging.info(
        "RIGHT: %s",
        right_path,
    )

    image_vol, image_affine = load_nifti(mri_path)

    # Handle accidental 4D MRI.
    if image_vol.ndim == 4:
        logging.warning(
            "MRI is 4D: %s",
            image_vol.shape,
        )

        logging.warning("Using first volume.")

        image_vol = image_vol[..., 0]

    if image_vol.ndim != 3:
        raise ValueError(f"MRI must be 3D. Got shape {image_vol.shape}")

    logging.info(
        "MRI shape: %s",
        image_vol.shape,
    )

    left_gt_vol, right_gt_vol = load_kidney_masks(
        left_path=left_path,
        right_path=right_path,
        expected_shape=image_vol.shape,
    )

    # Combined GT is used for the requested final Dice/IoU.
    gt_vol = ((left_gt_vol > 0) | (right_gt_vol > 0)).astype(np.uint8)

    logging.info("Left kidney GT voxels:     %d", int(left_gt_vol.sum()))
    logging.info("Right kidney GT voxels:    %d", int(right_gt_vol.sum()))
    logging.info("Combined kidney GT voxels: %d", int(gt_vol.sum()))

    # Keep predictions separate for each kidney. They are combined only
    # after both independent prompts have been processed.
    left_prediction_vol = np.zeros(image_vol.shape, dtype=np.uint8)
    right_prediction_vol = np.zeros(image_vol.shape, dtype=np.uint8)
    prediction_vol = np.zeros(image_vol.shape, dtype=np.uint8)

    kidney_slices = np.where(gt_vol.sum(axis=(0, 1)) > 0)[0]

    logging.info("Total axial slices: %d", image_vol.shape[2])
    logging.info("Kidney-containing slices: %d", len(kidney_slices))

    for z in tqdm(
        kidney_slices,
        desc=f"SAM2 {case_id}",
    ):
        image_slice = image_vol[:, :, z]
        left_gt_slice = left_gt_vol[:, :, z]
        right_gt_slice = right_gt_vol[:, :, z]

        image = normalize_ct_slice(
            slice_image=image_slice,
            window_center=window_center,
            window_width=window_width,
        )

        # Run SAM2 separately for LEFT and RIGHT kidneys.
        for kidney_name, kidney_gt_slice in (
            ("left", left_gt_slice),
            ("right", right_gt_slice),
        ):
            # A kidney can be absent on an individual slice.
            if kidney_gt_slice.sum() == 0:
                continue

            if prompt_source == "gt":
                if prompt_type == "point":
                    current_points, current_labels = mask_to_point_prompts(
                        mask=kidney_gt_slice,
                        n_points=num_points,
                        rng=rng,
                    )
                    current_box = None
                elif prompt_type == "box":
                    current_points = None
                    current_labels = None
                    current_box = mask_to_box_prompt(kidney_gt_slice)
                else:
                    raise ValueError(f"Unsupported prompt type: {prompt_type}")
            else:
                current_points = prompt_points
                current_labels = prompt_labels
                current_box = prompt_box

            try:
                kidney_prediction = prompted_sam2_segment(
                    sam2=sam2,
                    image=image,
                    prompt_type=prompt_type,
                    prompt_points=current_points,
                    prompt_labels=current_labels,
                    prompt_box=current_box,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Prompted SAM2 failed on case={case_id}, "
                    f"slice={z}, kidney={kidney_name}, "
                    f"prompt_type={prompt_type}"
                ) from exc

            if kidney_name == "left":
                left_prediction_vol[:, :, z] = kidney_prediction
            else:
                right_prediction_vol[:, :, z] = kidney_prediction

        # Combine the two independent kidney predictions for the final
        # combined-volume Dice and IoU.
        prediction_vol[:, :, z] = (
            (left_prediction_vol[:, :, z] > 0)
            | (right_prediction_vol[:, :, z] > 0)
        ).astype(np.uint8)

    # Requested final metrics: BOTH kidneys treated as one combined volume.
    dice = dice_score(prediction_vol, gt_vol)
    iou = iou_score(prediction_vol, gt_vol)

    # Additional per-kidney metrics are saved for diagnostics.
    left_dice = dice_score(left_prediction_vol, left_gt_vol)
    left_iou = iou_score(left_prediction_vol, left_gt_vol)
    right_dice = dice_score(right_prediction_vol, right_gt_vol)
    right_iou = iou_score(right_prediction_vol, right_gt_vol)

    logging.info(
        "%s | Combined Dice = %.6f | Combined IoU = %.6f",
        case_id,
        dice,
        iou,
    )
    logging.info(
        "%s | Left Dice = %.6f | Left IoU = %.6f | "
        "Right Dice = %.6f | Right IoU = %.6f",
        case_id,
        left_dice,
        left_iou,
        right_dice,
        right_iou,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if save_prediction:
        prediction_path = output_dir / f"{case_id}_kidney_prediction.nii.gz"

        save_nifti(
            data=prediction_vol,
            affine=image_affine,
            output_path=prediction_path,
        )

        logging.info(
            "Prediction saved: %s",
            prediction_path,
        )

    if save_gt:
        gt_path = output_dir / f"{case_id}_kidney_ground_truth.nii.gz"

        save_nifti(
            data=gt_vol,
            affine=image_affine,
            output_path=gt_path,
        )

        logging.info(
            "Merged GT saved: %s",
            gt_path,
        )

    return {
        "case": case_id,
        "dice": dice,
        "iou": iou,
        "left_dice": left_dice,
        "left_iou": left_iou,
        "right_dice": right_dice,
        "right_iou": right_iou,
        "gt_voxels": int(gt_vol.sum()),
        "pred_voxels": int(prediction_vol.sum()),
        "left_gt_voxels": int(left_gt_vol.sum()),
        "right_gt_voxels": int(right_gt_vol.sum()),
        "left_pred_voxels": int(left_prediction_vol.sum()),
        "right_pred_voxels": int(right_prediction_vol.sum()),
        "kidney_slices": len(kidney_slices),
        "prompt_type": prompt_type,
        "prompt_source": prompt_source,
        "num_points": num_points if prompt_type == "point" else 0,
    }


def main():

    parser = argparse.ArgumentParser(
        description=("Benchmark SAM2 on TotalSegmentator MRI kidney segmentation with separate left/right prompts using the Script-1-compatible preprocessing and prompt-generation pipeline.")
    )

    parser.add_argument(
        "--data-dir",
        required=True,
        help=(
            "Root containing s0001, s0002, ... "
            "Example: "
            "../data/MRI/"
            "TotalsegmentatorMRI_dataset_v300/"
            "Totalsegmentator_dataset_v300"
        ),
    )

    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of cases to process. If omitted, process all cases.",
    )

    parser.add_argument(
        "--model-id",
        default=("facebook/sam2.1-hiera-large"),
        help="Hugging Face SAM2 model ID.",
    )

    parser.add_argument(
        "--device",
        default="cuda",
        choices=[
            "cuda",
            "cpu",
        ],
    )

    parser.add_argument(
        "--output",
        default="sam2_results",
        help="Output directory.",
    )

    parser.add_argument(
        "--save-pred",
        action="store_true",
        help=("Save predicted kidney segmentation as NIfTI."),
    )

    parser.add_argument(
        "--save-gt",
        action="store_true",
        help=("Save merged left+right kidney GT as NIfTI."),
    )

    parser.add_argument(
        "--prompt-type",
        choices=["point", "box"],
        default="box",
        help=(
            "Prompt type sent to SAM2. SAM2 supports point and bounding-box prompts."
        ),
    )

    parser.add_argument(
        "--prompt-source",
        choices=["manual", "gt"],
        default="gt",
        help=(
            "Where prompts come from. 'manual' uses the "
            "CLI coordinates below. 'gt' derives a per-slice "
            "prompt from the reference kidney mask and is "
            "an oracle-prompt benchmark mode."
        ),
    )

    parser.add_argument(
        "--prompt-points",
        default=None,
        help=(
            "Positive/negative point prompt(s), in image "
            "coordinates x,y. Example: "
            "'120,180;130,175'. All points are positive "
            "unless --prompt-labels is supplied."
        ),
    )

    parser.add_argument(
        "--prompt-labels",
        default=None,
        help=(
            "Comma-separated point labels corresponding to "
            "--prompt-points. Use 1 for positive and 0 for "
            "negative points. Example: '1,0'."
        ),
    )

    parser.add_argument(
        "--prompt-box",
        default=None,
        help=(
            "Bounding-box prompt in x_min,y_min,x_max,y_max "
            "format. Example: '80,100,220,260'."
        ),
    )

    parser.add_argument(
        "--num-points",
        type=int,
        default=1,
        help="Number of positive GT points per kidney per slice in oracle point mode.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for oracle point sampling, matching Script 1.",
    )

    parser.add_argument(
        "--window-center",
        type=float,
        default=50.0,
        help="Fixed intensity window center, matching Script 1.",
    )

    parser.add_argument(
        "--window-width",
        type=float,
        default=400.0,
        help="Fixed intensity window width, matching Script 1.",
    )

    args = parser.parse_args()

    if args.num_points <= 0:
        raise ValueError("--num-points must be greater than 0.")
    if args.window_width <= 0:
        raise ValueError("--window-width must be greater than 0.")

    data_dir = Path(args.data_dir)

    output_dir = Path(args.output)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist:\n{data_dir}")

    cases = find_cases(data_dir)

    if args.n is not None:
        if args.n <= 0:
            raise ValueError("--n must be greater than 0")

        cases = cases[: args.n]

    logging.info(
        "Processing %d cases.",
        len(cases),
    )

    if not cases:
        raise RuntimeError(
            "\nNo valid MRI cases found.\n\n"
            "Expected layout:\n\n"
            f"{data_dir}/\n"
            "    s0001/\n"
            "        mri.nii\n"
            "        segmentations/\n"
            "            kidney_left.nii\n"
            "            kidney_right.nii\n"
        )

    logging.info(
        "Found %d valid cases.",
        len(cases),
    )

    sam2 = load_sam2(
        model_id=args.model_id,
        device=args.device,
    )

    prompt_points = None
    prompt_labels = None
    prompt_box = None

    if args.prompt_source == "manual":
        if args.prompt_type == "point":
            if args.prompt_points is None:
                raise ValueError(
                    "--prompt-points is required when "
                    "--prompt-source manual and "
                    "--prompt-type point."
                )

            prompt_points = parse_points(args.prompt_points)

            if args.prompt_labels is None:
                prompt_labels = [1] * len(prompt_points)
            else:
                prompt_labels = [
                    int(label.strip())
                    for label in args.prompt_labels.split(",")
                    if label.strip()
                ]

                if len(prompt_labels) != len(prompt_points):
                    raise ValueError(
                        "--prompt-labels must contain the same "
                        "number of labels as --prompt-points."
                    )

                invalid = set(prompt_labels) - {0, 1}
                if invalid:
                    raise ValueError("Prompt labels must be 0 or 1.")

        elif args.prompt_type == "box":
            if args.prompt_box is None:
                raise ValueError(
                    "--prompt-box is required when "
                    "--prompt-source manual and "
                    "--prompt-type box."
                )

            prompt_box = parse_box(args.prompt_box)

    logging.info(
        "Prompt mode: source=%s, type=%s",
        args.prompt_source,
        args.prompt_type,
    )
    logging.info("Oracle points per kidney per slice: %d", args.num_points)
    logging.info("Window center: %.3f | Window width: %.3f", args.window_center, args.window_width)
    logging.info("Seed: %d", args.seed)

    rng = np.random.default_rng(args.seed)

    results = []

    failed_cases = []

    for case in cases:
        try:
            result = process_case(
                case=case,
                sam2=sam2,
                output_dir=output_dir,
                save_prediction=args.save_pred,
                save_gt=args.save_gt,
                prompt_type=args.prompt_type,
                prompt_points=prompt_points,
                prompt_labels=prompt_labels,
                prompt_box=prompt_box,
                prompt_source=args.prompt_source,
                num_points=args.num_points,
                window_center=args.window_center,
                window_width=args.window_width,
                rng=rng,
            )

            results.append(result)

        except Exception as exc:
            logging.exception(
                "FAILED: %s",
                case["case_id"],
            )

            failed_cases.append(
                {
                    "case": case["case_id"],
                    "error": str(exc),
                }
            )

    if not results:
        raise RuntimeError("No cases were successfully processed.")

    df = pd.DataFrame(results)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = output_dir / "benchmark_results.csv"

    df.to_csv(
        csv_path,
        index=False,
    )

    mean_dice = df["dice"].mean()

    median_dice = df["dice"].median()

    std_dice = df["dice"].std()

    mean_iou = df["iou"].mean()

    median_iou = df["iou"].median()

    std_iou = df["iou"].std()

    logging.info("")
    logging.info("")
    logging.info("=" * 70)
    logging.info("SAM2 KIDNEY SEGMENTATION BENCHMARK")
    logging.info("=" * 70)

    logging.info(
        "Successful cases: %d",
        len(results),
    )

    logging.info(
        "Failed cases:     %d",
        len(failed_cases),
    )

    logging.info("")
    logging.info("Dice")

    logging.info(
        "  Mean:   %.6f",
        mean_dice,
    )

    logging.info(
        "  Median: %.6f",
        median_dice,
    )

    logging.info(
        "  Std:    %.6f",
        std_dice,
    )

    logging.info("")
    logging.info("IoU")

    logging.info(
        "  Mean:   %.6f",
        mean_iou,
    )

    logging.info(
        "  Median: %.6f",
        median_iou,
    )

    logging.info(
        "  Std:    %.6f",
        std_iou,
    )

    logging.info("")
    logging.info("Results CSV:")

    logging.info(
        "  %s",
        csv_path,
    )

    logging.info("=" * 70)

    if failed_cases:
        failed_csv = output_dir / "failed_cases.csv"

        pd.DataFrame(failed_cases).to_csv(
            failed_csv,
            index=False,
        )

        logging.warning(
            "Failed cases saved to: %s",
            failed_csv,
        )


if __name__ == "__main__":
    main()
