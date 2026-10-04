import argparse
import logging
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from PIL import Image
from tqdm import tqdm
from transformers import Sam2Model, Sam2Processor


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


DEFAULT_DATA_DIR = Path("../data/CT/AbdomenCT-1K/Subtask1")
DEFAULT_IMAGE_DIR = DEFAULT_DATA_DIR / "TrainImage"
DEFAULT_MASK_DIR = DEFAULT_DATA_DIR / "TrainMask"
DEFAULT_MODEL_ID = "facebook/sam2.1-hiera-large"


TRAIN_IMAGE_PATTERN = re.compile(r"^train_(\d+)_0000\.nii(?:\.gz)?$")


def load_nifti(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"NIfTI file does not exist:\n{path}")

    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    affine = np.asarray(img.affine)
    return data, affine


def save_nifti(data: np.ndarray, affine: np.ndarray, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data.astype(np.uint8), affine)
    nib.save(img, str(output_path))


def strip_nii_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def discover_cases(data_dir: Path):
    """Discover train image/mask pairs using the AbdomenCT-1K naming scheme."""
    image_dir = data_dir / "TrainImage"
    mask_dir = data_dir / "TrainMask"

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist:\n{image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory does not exist:\n{mask_dir}")

    cases = []

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue

        match = TRAIN_IMAGE_PATTERN.match(image_path.name)
        if match is None:
            continue

        case_number = match.group(1)
        case_id = f"train_{case_number}"

        mask_path = mask_dir / f"{case_id}.nii.gz"
        if not mask_path.exists():
            mask_path = mask_dir / f"{case_id}.nii"

        if not mask_path.exists():
            logging.warning(
                "Skipping %s: matching mask not found for %s",
                case_id,
                image_path,
            )
            continue

        cases.append(
            {
                "case_id": case_id,
                "image": image_path,
                "mask": mask_path,
            }
        )

    if not cases:
        raise RuntimeError(
            "No CT/GT pairs found. Expected:\n"
            f"  {image_dir}/train_0001_0000.nii.gz\n"
            f"  {mask_dir}/train_0001.nii.gz\n"
            "and similarly for train_0002, train_0003, ..."
        )

    logging.info("Discovered %d CT/GT pairs.", len(cases))
    return cases


def prepare_ground_truth(mask_path: Path, expected_shape, mask_label=None):
    mask_vol, mask_affine = load_nifti(mask_path)

    if mask_vol.ndim == 4:
        logging.warning(
            "Ground-truth mask is 4D: %s. Using first volume.",
            mask_vol.shape,
        )
        mask_vol = mask_vol[..., 0]

    if mask_vol.ndim != 3:
        raise ValueError(f"Ground-truth mask must be 3D. Got shape {mask_vol.shape}")

    if mask_vol.shape != expected_shape:
        raise ValueError(
            "CT image and ground-truth mask shapes do not match.\n"
            f"CT:   {expected_shape}\n"
            f"MASK: {mask_vol.shape}\n"
            f"File: {mask_path}"
        )

    if mask_label is None:
        # AbdomenCT-1K convention used here:
        # 1 = liver, 2 = kidney, 3 = spleen, 4 = pancreas.
        mask_label = 2

    gt_vol = (mask_vol == mask_label).astype(np.uint8)

    return gt_vol, mask_affine


def normalize_ct_slice(
    slice_image: np.ndarray,
    window_center: float,
    window_width: float,
):
    """Convert a CT slice to an RGB image using a fixed HU window."""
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


def dice_score(prediction: np.ndarray, ground_truth: np.ndarray):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(prediction, ground_truth).sum()
    denominator = prediction.sum() + ground_truth.sum()

    if denominator == 0:
        return 1.0

    return float(2.0 * intersection / denominator)


def iou_score(prediction: np.ndarray, ground_truth: np.ndarray):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(prediction, ground_truth).sum()
    union = np.logical_or(prediction, ground_truth).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def load_sam2(model_id: str, device: str):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but CUDA is not available.")
        torch_device = torch.device("cuda")
        logging.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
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
    """Sample up to n_points positive pixels from one kidney mask.

    Edge slices can contain fewer foreground pixels than the requested
    number of points. In that case, all available pixels are used instead
    of failing the entire case.
    """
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
    """Create a padded box around a kidney mask.

    Padding also prevents a 1-pixel component from producing a zero-area box.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Cannot create a box prompt from an empty kidney mask.")

    h, w = mask.shape

    x_min = max(0, int(xs.min()) - padding)
    y_min = max(0, int(ys.min()) - padding)
    x_max = min(w - 1, int(xs.max()) + padding)
    y_max = min(h - 1, int(ys.max()) + padding)

    # Ensure positive width/height even at image borders.
    if x_max <= x_min:
        x_max = min(w - 1, x_min + 1)
    if y_max <= y_min:
        y_max = min(h - 1, y_min + 1)

    return [
        float(x_min),
        float(y_min),
        float(x_max),
        float(y_max),
    ]


def split_kidneys_2d(kidney_mask: np.ndarray, max_kidneys: int = 2):
    """Separate the kidney label into up to two kidney regions.

    AbdomenCT-1K uses one label for both kidneys. On an axial slice the two
    kidneys are normally two spatially separated foreground components.
    We keep the two largest connected components and sort them by x-center.

    A slice may contain only one kidney, or only a tiny part of a kidney.
    That is valid and is handled without crashing.
    """
    binary = (kidney_mask > 0).astype(np.uint8)
    labeled, num_components = ndimage.label(binary)

    if num_components == 0:
        return []

    components = []
    for component_id in range(1, num_components + 1):
        component = labeled == component_id
        area = int(component.sum())
        if area == 0:
            continue

        ys, xs = np.where(component)
        components.append(
            {
                "mask": component,
                "area": area,
                "x_center": float(xs.mean()),
                "y_center": float(ys.mean()),
            }
        )

    # Largest two components are the two kidneys on normal kidney slices.
    components.sort(key=lambda item: item["area"], reverse=True)
    components = components[:max_kidneys]

    # Stable spatial order: left-to-right in image coordinates.
    components.sort(key=lambda item: item["x_center"])

    return [item["mask"].astype(np.uint8) for item in components]


def make_kidney_prompts(kidney_mask: np.ndarray, n_points: int, rng):
    """Create a separate box and positive points for one kidney."""
    points, labels = mask_to_point_prompts(
        mask=kidney_mask,
        n_points=n_points,
        rng=rng,
    )
    box = mask_to_box_prompt(kidney_mask, padding=2)
    return points, labels, box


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

        points.append([float(parts[0]), float(parts[1])])

    if not points:
        raise ValueError("At least one prompt point is required.")

    return points


def parse_labels(value: str, expected_count: int):
    labels = [int(x.strip()) for x in value.split(",") if x.strip()]
    if len(labels) != expected_count:
        raise ValueError(f"Expected {expected_count} prompt labels, got {len(labels)}.")

    invalid = set(labels) - {0, 1}
    if invalid:
        raise ValueError("Prompt labels must be 0 or 1.")

    return labels


def parse_box(value: str):
    parts = [x.strip() for x in value.split(",")]
    if len(parts) != 4:
        raise ValueError("Invalid box prompt. Expected 'x_min,y_min,x_max,y_max'.")

    box = [float(x) for x in parts]
    x_min, y_min, x_max, y_max = box
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Invalid box: max coordinates must exceed min coordinates.")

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
            raise ValueError("Point prompting requires prompt_points.")
        if prompt_labels is None:
            prompt_labels = [1] * len(prompt_points)
        if len(prompt_points) != len(prompt_labels):
            raise ValueError("Number of point labels must equal number of points.")

        inputs = processor(
            images=image,
            input_points=[[prompt_points]],
            input_labels=[[prompt_labels]],
            return_tensors="pt",
        )

    elif prompt_type == "box":
        if prompt_box is None:
            raise ValueError("Box prompting requires prompt_box.")

        inputs = processor(
            images=image,
            input_boxes=[[prompt_box]],
            return_tensors="pt",
        )

    elif prompt_type == "box_and_points":
        if prompt_box is None:
            raise ValueError("Box + points prompting requires prompt_box.")
        if not prompt_points:
            raise ValueError("Box + points prompting requires prompt_points.")

        if prompt_labels is None:
            prompt_labels = [1] * len(prompt_points)

        if len(prompt_points) != len(prompt_labels):
            raise ValueError("Number of point labels must equal number of points.")

        inputs = processor(
            images=image,
            input_points=[[prompt_points]],
            input_labels=[[prompt_labels]],
            input_boxes=[[prompt_box]],
            return_tensors="pt",
        )

    else:
        raise ValueError(f"Unsupported prompt type: {prompt_type}")

    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs, multimask_output=False)

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
    )[0]

    mask = masks.cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)

    if mask.ndim == 4:
        mask = mask[0, 0]
    elif mask.ndim == 3:
        mask = mask[0]
    elif mask.ndim != 2:
        raise RuntimeError(f"Unexpected SAM2 mask shape: {mask.shape}")

    return (mask > 0).astype(np.uint8)


def run_case(
    case,
    sam2,
    output_dir: Path,
    prompt_type: str,
    prompt_source: str,
    manual_points,
    manual_labels,
    manual_box,
    num_points: int,
    window_center: float,
    window_width: float,
    mask_label,
    rng,
    save_prediction: bool,
    save_gt: bool,
):
    case_id = case["case_id"]
    image_path = case["image"]
    mask_path = case["mask"]

    logging.info("")
    logging.info("=" * 70)
    logging.info("Processing %s", case_id)
    logging.info("CT:   %s", image_path)
    logging.info("Mask: %s", mask_path)
    logging.info("=" * 70)

    image_vol, image_affine = load_nifti(image_path)
    if image_vol.ndim == 4:
        logging.warning("CT is 4D: %s. Using first volume.", image_vol.shape)
        image_vol = image_vol[..., 0]

    if image_vol.ndim != 3:
        raise ValueError(f"CT image must be 3D. Got {image_vol.shape}")

    gt_vol, gt_affine = prepare_ground_truth(
        mask_path,
        expected_shape=image_vol.shape,
        mask_label=mask_label,
    )

    if not np.allclose(image_affine, gt_affine, atol=1e-3):
        logging.warning("CT and GT affines differ. No resampling is performed.")

    foreground_slices = np.where(gt_vol.sum(axis=(0, 1)) > 0)[0]
    if len(foreground_slices) == 0:
        raise RuntimeError(f"{case_id}: GT contains no foreground voxels.")

    logging.info("Volume shape: %s", image_vol.shape)
    logging.info("GT-containing slices: %d", len(foreground_slices))

    prediction_vol = np.zeros_like(gt_vol, dtype=np.uint8)
    per_slice_results = []

    for z in tqdm(foreground_slices, desc=f"SAM2 {case_id}"):
        image_slice = image_vol[:, :, z]
        gt_slice = gt_vol[:, :, z]

        image = normalize_ct_slice(
            slice_image=image_slice,
            window_center=window_center,
            window_width=window_width,
        )

        kidney_masks = split_kidneys_2d(gt_slice, max_kidneys=2)

        if not kidney_masks:
            logging.warning(
                "%s slice %d: kidney label exists in volume but no 2D component found.",
                case_id,
                z,
            )
            continue

        prediction_slice = np.zeros_like(gt_slice, dtype=np.uint8)
        kidney_results = []

        for kidney_index, kidney_gt in enumerate(kidney_masks, start=1):
            kidney_pixels = int(kidney_gt.sum())

            if prompt_source == "gt":
                current_points, current_labels, current_box = make_kidney_prompts(
                    kidney_mask=kidney_gt,
                    n_points=num_points,
                    rng=rng,
                )
            else:
                current_points = manual_points
                current_labels = manual_labels
                current_box = manual_box

            prediction_kidney = prompted_sam2_segment(
                sam2=sam2,
                image=image,
                prompt_type=prompt_type,
                prompt_points=current_points,
                prompt_labels=current_labels,
                prompt_box=current_box,
            )

            if prediction_kidney.shape != gt_slice.shape:
                raise RuntimeError(
                    f"Prediction/GT shape mismatch on {case_id}, slice {z}, "
                    f"kidney {kidney_index}: "
                    f"{prediction_kidney.shape} vs {gt_slice.shape}"
                )

            # Combine the independently segmented kidneys.
            prediction_slice = np.logical_or(
                prediction_slice > 0,
                prediction_kidney > 0,
            ).astype(np.uint8)

            kidney_results.append(
                {
                    "case": case_id,
                    "slice": int(z),
                    "kidney": kidney_index,
                    "gt_pixels": kidney_pixels,
                    "pred_pixels": int(prediction_kidney.sum()),
                    "num_points_used": len(current_points) if current_points else 0,
                    "dice": dice_score(prediction_kidney, kidney_gt),
                    "iou": iou_score(prediction_kidney, kidney_gt),
                    "box": str(current_box),
                    "points": str(current_points),
                }
            )

        # Metrics requested by the experiment are computed on the COMBINED
        # two-kidney mask, not by averaging left/right kidney metrics.
        combined_dice = dice_score(prediction_slice, gt_slice)
        combined_iou = iou_score(prediction_slice, gt_slice)

        prediction_vol[:, :, z] = prediction_slice

        per_slice_results.append(
            {
                "case": case_id,
                "slice": int(z),
                "dice": combined_dice,
                "iou": combined_iou,
                "gt_pixels": int(gt_slice.sum()),
                "pred_pixels": int(prediction_slice.sum()),
                "num_kidneys": len(kidney_masks),
                "kidney_results": str(kidney_results),
            }
        )

    volume_dice = dice_score(prediction_vol, gt_vol)
    volume_iou = iou_score(prediction_vol, gt_vol)

    case_result = {
        "case": case_id,
        "image": str(image_path),
        "mask": str(mask_path),
        "dice": volume_dice,
        "iou": volume_iou,
        "gt_voxels": int(gt_vol.sum()),
        "pred_voxels": int(prediction_vol.sum()),
        "gt_slices": len(foreground_slices),
        "prompt_source": prompt_source,
        "prompt_type": prompt_type,
        "num_points": num_points if prompt_type == "point" else 0,
    }

    case_output_dir = output_dir / case_id
    case_output_dir.mkdir(parents=True, exist_ok=True)

    if save_prediction:
        save_nifti(
            prediction_vol,
            image_affine,
            case_output_dir / f"{case_id}_sam2_prediction.nii.gz",
        )

    if save_gt:
        save_nifti(
            gt_vol,
            image_affine,
            case_output_dir / f"{case_id}_ground_truth_binary.nii.gz",
        )

    logging.info(
        "%s | Volume Dice = %.6f | Volume IoU = %.6f",
        case_id,
        volume_dice,
        volume_iou,
    )

    return case_result, per_slice_results


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark SAM2 on AbdomenCT-1K TrainImage/TrainMask pairs. "
            "Each paired CT+mask volume is one datapoint/case."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=(
            "Dataset root containing TrainImage/ and TrainMask/. "
            f"Default: {DEFAULT_DATA_DIR}"
        ),
    )

    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help=(
            "Number of CT/GT volume datapoints (cases) to process. "
            "Cases are processed in sorted order. Default: all cases."
        ),
    )

    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face SAM2 model ID.",
    )

    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sam2_results"),
        help="Output directory.",
    )

    parser.add_argument(
        "--save-pred",
        action="store_true",
        help="Save each case's predicted volume as NIfTI.",
    )

    parser.add_argument(
        "--save-gt",
        action="store_true",
        help="Save each case's binary GT volume as NIfTI.",
    )

    parser.add_argument(
        "--prompt-type",
        choices=["point", "box", "box_and_points"],
        default="box_and_points",
        help="Prompt type sent to SAM2. box_and_points gives each kidney its own box + points.",
    )

    parser.add_argument(
        "--prompt-source",
        choices=["manual", "gt"],
        default="gt",
        help=(
            "manual = use the supplied CLI prompt on every processed slice; "
            "gt = derive a prompt from the GT on each slice (oracle mode)."
        ),
    )

    parser.add_argument(
        "--num-points",
        type=int,
        default=1,
        help=(
            "Number of positive GT points used together in each oracle-point "
            "SAM2 prompt. This is NOT the number of volume datapoints. "
            "Default: 1."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for oracle point sampling.",
    )

    parser.add_argument(
        "--prompt-points",
        default=None,
        help="Manual point(s): 'x,y' or 'x1,y1;x2,y2;...'.",
    )

    parser.add_argument(
        "--prompt-labels",
        default=None,
        help="Manual point labels: comma-separated 1/0 values.",
    )

    parser.add_argument(
        "--prompt-box",
        default=None,
        help="Manual box: 'x_min,y_min,x_max,y_max'.",
    )

    parser.add_argument(
        "--window-center",
        type=float,
        default=50.0,
        help="CT window center in HU. Default: 50.",
    )

    parser.add_argument(
        "--window-width",
        type=float,
        default=400.0,
        help="CT window width in HU. Default: 400.",
    )

    parser.add_argument(
        "--mask-label",
        type=int,
        default=2,
        help=(
            "Exact mask label used as foreground. AbdomenCT-1K kidney label is 2. "
            "Default: 2."
        ),
    )

    args = parser.parse_args()

    if args.n is not None and args.n <= 0:
        raise ValueError("--n must be greater than 0.")

    if args.num_points <= 0:
        raise ValueError("--num-points must be greater than 0.")

    if args.prompt_source == "gt" and args.prompt_type in {"point", "box_and_points"}:
        if args.prompt_points is not None or args.prompt_labels is not None:
            logging.warning(
                "Manual point arguments are ignored in GT/oracle point mode."
            )

    manual_points = None
    manual_labels = None
    manual_box = None

    if args.prompt_source == "manual":
        if args.prompt_type in {"point", "box_and_points"}:
            if args.prompt_points is None:
                raise ValueError(
                    "--prompt-points is required for point or box_and_points prompting."
                )

            manual_points = parse_points(args.prompt_points)

            if args.prompt_labels is None:
                manual_labels = [1] * len(manual_points)
            else:
                manual_labels = parse_labels(
                    args.prompt_labels,
                    expected_count=len(manual_points),
                )

        if args.prompt_type in {"box", "box_and_points"}:
            if args.prompt_box is None:
                raise ValueError(
                    "--prompt-box is required for box or box_and_points prompting."
                )
            manual_box = parse_box(args.prompt_box)

    cases = discover_cases(args.data_dir)
    if args.n is not None:
        cases = cases[: args.n]

    logging.info("Cases selected: %d", len(cases))
    logging.info("Prompt: source=%s, type=%s", args.prompt_source, args.prompt_type)
    logging.info("Oracle points per kidney per slice: %d", args.num_points)
    logging.info("Kidney mask label: %d", args.mask_label)
    if args.prompt_type == "box_and_points":
        logging.info(
            "Each kidney gets its own box + points; final Dice/IoU use the "
            "combined two-kidney prediction."
        )
    logging.info("Seed: %d", args.seed)

    sam2 = load_sam2(args.model_id, args.device)
    rng = np.random.default_rng(args.seed)

    all_case_results = []
    all_slice_results = []
    failed_cases = []

    for case in cases:
        try:
            case_result, slice_results = run_case(
                case=case,
                sam2=sam2,
                output_dir=args.output,
                prompt_type=args.prompt_type,
                prompt_source=args.prompt_source,
                manual_points=manual_points,
                manual_labels=manual_labels,
                manual_box=manual_box,
                num_points=args.num_points,
                window_center=args.window_center,
                window_width=args.window_width,
                mask_label=args.mask_label,
                rng=rng,
                save_prediction=args.save_pred,
                save_gt=args.save_gt,
            )
            all_case_results.append(case_result)
            all_slice_results.extend(slice_results)

        except Exception as exc:
            logging.exception("FAILED: %s", case["case_id"])
            failed_cases.append(
                {
                    "case": case["case_id"],
                    "image": str(case["image"]),
                    "mask": str(case["mask"]),
                    "error": str(exc),
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)

    if not all_case_results:
        raise RuntimeError("No cases were successfully processed.")

    case_df = pd.DataFrame(all_case_results)
    slice_df = pd.DataFrame(all_slice_results)

    case_csv = args.output / "benchmark_results.csv"
    slice_csv = args.output / "per_slice_results.csv"
    case_df.to_csv(case_csv, index=False)
    slice_df.to_csv(slice_csv, index=False)

    if failed_cases:
        failed_csv = args.output / "failed_cases.csv"
        pd.DataFrame(failed_cases).to_csv(failed_csv, index=False)
        logging.warning("Failed cases: %d | %s", len(failed_cases), failed_csv)

    logging.info("")
    logging.info("=" * 70)
    logging.info("SAM2 ABDOMENCT-1K BENCHMARK")
    logging.info("=" * 70)
    logging.info("Selected datapoints:  %d", len(cases))
    logging.info("Successful datapoints: %d", len(case_df))
    logging.info("Failed datapoints:     %d", len(failed_cases))
    logging.info("Mean volume Dice:      %.6f", case_df["dice"].mean())
    logging.info("Median volume Dice:    %.6f", case_df["dice"].median())
    logging.info("Std volume Dice:       %.6f", case_df["dice"].std())
    logging.info("Mean volume IoU:       %.6f", case_df["iou"].mean())
    logging.info("Median volume IoU:     %.6f", case_df["iou"].median())
    logging.info("Std volume IoU:        %.6f", case_df["iou"].std())
    logging.info("Results CSV:            %s", case_csv)
    logging.info("Per-slice CSV:          %s", slice_csv)
    logging.info("=" * 70)


if __name__ == "__main__":
    main()
