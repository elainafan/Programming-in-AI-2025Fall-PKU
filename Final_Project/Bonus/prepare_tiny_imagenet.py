import os
from pathlib import Path
import shutil
import argparse


def format_val_folder(root_dir):
    """
    Restructures the validation set of TinyImageNet to be compatible with torchvision.datasets.ImageFolder.
    Moves images from val/images/ to val/<class_id>/
    """
    root = Path(root_dir)
    if not root.exists():
        print(
            f"Error: {root} does not exist. Please download and unzip TinyImageNet first."
        )
        return

    val_dir = root / "val"
    img_dir = val_dir / "images"
    anno_file = val_dir / "val_annotations.txt"

    if not img_dir.exists():
        print(
            f"Validation images folder {img_dir} not found. Skipping validation restructure (maybe already done?)."
        )
        return

    print(f"Restructuring validation set in {val_dir}...")

    # 1. Read proper mapping from val_annotations.txt
    # Format: <filename> <class_id> <x> <y> <w> <h>
    img_to_class = {}
    if not anno_file.exists():
        print(f"Error: Annotation file {anno_file} not found.")
        return

    with open(anno_file, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                img_to_class[parts[0]] = parts[1]

    # 2. Create class folders and move images
    count = 0
    for filename, class_id in img_to_class.items():
        src = img_dir / filename
        dst_folder = val_dir / class_id
        dst_folder.mkdir(exist_ok=True, parents=True)

        dst = dst_folder / filename
        if src.exists():
            shutil.move(str(src), str(dst))
            count += 1

    # 3. Clean up empty images folder
    if not any(img_dir.iterdir()):
        img_dir.rmdir()

    print(f"Successfully moved {count} validation images into class folders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare TinyImageNet Validation Set")
    parser.add_argument(
        "--dir",
        type=str,
        default="./data/tiny-imagenet-200",
        help="Path to tiny-imagenet-200 root",
    )
    args = parser.parse_args()

    format_val_folder(args.dir)
