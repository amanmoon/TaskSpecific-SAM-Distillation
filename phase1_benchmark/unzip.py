from pathlib import Path
import gzip
import shutil

root = Path(
    "/home/amanmoon/Desktop/programming/TaskSpecific-SAM-Distillation/data/MRI/"
    "TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300"
)

for subject_dir in sorted(root.glob("s*")):

    if not subject_dir.is_dir():
        continue

    print(f"\nProcessing {subject_dir.name}")

    # Find all .nii.gz files
    for gz_file in subject_dir.rglob("*.nii.gz"):

        # .nii.gz -> .nii
        nii_file = gz_file.with_suffix("")

        # Delete existing .nii file if present
        if nii_file.exists():
            print(f"  Deleting existing: {nii_file}")
            nii_file.unlink()

        # Extract .nii.gz -> .nii
        print(f"  Extracting: {gz_file}")

        with gzip.open(gz_file, "rb") as f_in:
            with open(nii_file, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        # Delete the original .nii.gz
        print(f"  Deleting compressed: {gz_file}")
        gz_file.unlink()

print("\nDone!")