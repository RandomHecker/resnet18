"""
Prepare a clean train/val ImageFolder-style dataset for instance Re-ID.

Behavior
--------
- The source dataset is never modified.
- For folders matching the spur-gear prefix, the script ignores the existing
  validation folders and creates a deterministic 80/20 split independently
  inside every spur-gear instance folder from source/train.
- All other instance folders are copied from source/train and source/val as-is.
- Per-image and per-class CSV reports are generated.

Expected source layout
----------------------
SOURCE/
  train/
    spur_gear_001/
    spur_gear_002/
    tape_measure_001/
    ...
  val/
    spur_gear_001/       # ignored/rebuilt
    tape_measure_001/    # kept
    ...

Example
-------
python prepare_reid_dataset.py \
  --source /home/hsuanhao/dataset/Webcam/ReIDDataset \
  --output /home/hsuanhao/dataset/Webcam/ReIDDataset_80_20 \
  --spur-prefix spur_gear_ \
  --val-ratio 0.2 \
  --seed 42 \
  --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def infer_category(instance_name: str) -> str:
    """Convert spur_gear_001 to spur_gear."""
    head, separator, tail = instance_name.rpartition("_")
    if separator and tail.isdigit() and head:
        return head
    return instance_name


def stable_class_seed(base_seed: int, class_name: str) -> int:
    digest = hashlib.sha256(class_name.encode("utf-8")).digest()
    class_value = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return (base_seed + class_value) % (2**32)


def copy_image(
    source_path: Path,
    source_class_dir: Path,
    destination_class_dir: Path,
) -> Path:
    relative_path = source_path.relative_to(source_class_dir)
    destination_path = destination_class_dir / relative_path
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    if destination_path.exists():
        raise FileExistsError(f"Destination collision: {destination_path}")

    shutil.copy2(source_path, destination_path)
    return destination_path


def copy_class_as_is(
    source_class_dir: Path,
    output_class_dir: Path,
    split_name: str,
    manifest_rows: list[dict[str, str]],
) -> int:
    image_paths = list_images(source_class_dir)
    output_class_dir.mkdir(parents=True, exist_ok=True)

    for source_path in tqdm(
        image_paths,
        desc=f"Copy {split_name}/{source_class_dir.name}",
        leave=False,
    ):
        destination_path = copy_image(
            source_path=source_path,
            source_class_dir=source_class_dir,
            destination_class_dir=output_class_dir,
        )
        manifest_rows.append(
            {
                "class_name": source_class_dir.name,
                "category_name": infer_category(source_class_dir.name),
                "split": split_name,
                "source_path": str(source_path),
                "destination_path": str(destination_path),
                "split_reason": "preserved_existing_split",
            }
        )

    return len(image_paths)


def split_spur_instance(
    source_class_dir: Path,
    output_root: Path,
    val_ratio: float,
    seed: int,
    min_val_images: int,
    manifest_rows: list[dict[str, str]],
) -> tuple[int, int]:
    image_paths = list_images(source_class_dir)
    image_count = len(image_paths)

    if image_count < 2:
        raise ValueError(
            f"{source_class_dir.name} has only {image_count} image(s). "
            "At least 2 are required to create both train and val."
        )

    rng = random.Random(stable_class_seed(seed, source_class_dir.name))
    shuffled = image_paths.copy()
    rng.shuffle(shuffled)

    val_count = max(min_val_images, int(round(image_count * val_ratio)))
    val_count = min(val_count, image_count - 1)
    train_count = image_count - val_count
    val_sources = set(shuffled[:val_count])

    for source_path in tqdm(
        image_paths,
        desc=f"Split {source_class_dir.name}",
        leave=False,
    ):
        split_name = "val" if source_path in val_sources else "train"
        destination_class_dir = output_root / split_name / source_class_dir.name
        destination_path = copy_image(
            source_path=source_path,
            source_class_dir=source_class_dir,
            destination_class_dir=destination_class_dir,
        )
        manifest_rows.append(
            {
                "class_name": source_class_dir.name,
                "category_name": infer_category(source_class_dir.name),
                "split": split_name,
                "source_path": str(source_path),
                "destination_path": str(destination_path),
                "split_reason": "spur_instance_random_80_20",
            }
        )

    return train_count, val_count


def write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild only spur-gear train/val splits and preserve all "
            "other manually corrected instance folders."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Source ReID dataset containing train/ and val/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New prepared dataset directory.",
    )
    parser.add_argument(
        "--spur-prefix",
        default="spur_gear_",
        help="Folder prefix whose validation split must be rebuilt.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation ratio for every spur-gear instance. Default: 0.2",
    )
    parser.add_argument(
        "--min-val-images",
        type=int,
        default=1,
        help="Minimum validation images per spur instance. Default: 1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split seed. Default: 42",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it already exists.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    source_root = args.source.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    source_train = source_root / "train"
    source_val = source_root / "val"

    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1.")
    if args.min_val_images < 1:
        raise ValueError("--min-val-images must be at least 1.")
    if not source_train.is_dir():
        raise FileNotFoundError(f"Missing source train folder: {source_train}")
    if not source_val.is_dir():
        raise FileNotFoundError(f"Missing source val folder: {source_val}")
    if source_root == output_root:
        raise ValueError(
            "Source and output must be different. "
            "This script intentionally does not modify the source dataset."
        )

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)

    (output_root / "train").mkdir(parents=True, exist_ok=True)
    (output_root / "val").mkdir(parents=True, exist_ok=True)

    train_class_dirs = {
        path.name: path for path in source_train.iterdir() if path.is_dir()
    }
    val_class_dirs = {
        path.name: path for path in source_val.iterdir() if path.is_dir()
    }

    spur_classes = sorted(
        class_name
        for class_name in train_class_dirs
        if class_name.startswith(args.spur_prefix)
    )
    non_spur_train_classes = sorted(
        class_name
        for class_name in train_class_dirs
        if not class_name.startswith(args.spur_prefix)
    )
    non_spur_val_classes = sorted(
        class_name
        for class_name in val_class_dirs
        if not class_name.startswith(args.spur_prefix)
    )

    if not spur_classes:
        raise RuntimeError(
            f"No train instance folder starts with {args.spur_prefix!r}."
        )

    train_only_non_spur = sorted(
        set(non_spur_train_classes) - set(non_spur_val_classes)
    )
    val_only_non_spur = sorted(
        set(non_spur_val_classes) - set(non_spur_train_classes)
    )
    if train_only_non_spur or val_only_non_spur:
        raise RuntimeError(
            "Non-spur train/val instance folders do not match.\n"
            f"Train only: {train_only_non_spur}\n"
            f"Val only: {val_only_non_spur}"
        )

    print(f"[INFO] Source: {source_root}")
    print(f"[INFO] Output: {output_root}")
    print(
        f"[INFO] Rebuilding {len(spur_classes)} spur instance(s) "
        f"with train/val = {1.0 - args.val_ratio:.2f}/{args.val_ratio:.2f}"
    )
    print(
        f"[INFO] Preserving {len(non_spur_train_classes)} "
        "non-spur instance folder(s)."
    )
    print("[INFO] Existing spur-gear folders under source/val are ignored.")

    manifest_rows: list[dict[str, str]] = []

    for class_name in tqdm(spur_classes, desc="Spur instances"):
        train_count, val_count = split_spur_instance(
            source_class_dir=train_class_dirs[class_name],
            output_root=output_root,
            val_ratio=args.val_ratio,
            seed=args.seed,
            min_val_images=args.min_val_images,
            manifest_rows=manifest_rows,
        )
        print(f"[SPLIT] {class_name}: train={train_count}, val={val_count}")

    for class_name in tqdm(
        non_spur_train_classes,
        desc="Non-spur instances",
    ):
        copy_class_as_is(
            source_class_dir=train_class_dirs[class_name],
            output_class_dir=output_root / "train" / class_name,
            split_name="train",
            manifest_rows=manifest_rows,
        )
        copy_class_as_is(
            source_class_dir=val_class_dirs[class_name],
            output_class_dir=output_root / "val" / class_name,
            split_name="val",
            manifest_rows=manifest_rows,
        )

    final_train_classes = sorted(
        path.name for path in (output_root / "train").iterdir() if path.is_dir()
    )
    final_val_classes = sorted(
        path.name for path in (output_root / "val").iterdir() if path.is_dir()
    )

    if final_train_classes != final_val_classes:
        raise RuntimeError(
            "Prepared train/val class folders differ.\n"
            f"Train only: "
            f"{sorted(set(final_train_classes) - set(final_val_classes))}\n"
            f"Val only: "
            f"{sorted(set(final_val_classes) - set(final_train_classes))}"
        )

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(final_train_classes)
    }

    summary_counter: Counter[tuple[str, str]] = Counter(
        (row["class_name"], row["split"]) for row in manifest_rows
    )

    summary_rows: list[dict[str, object]] = []
    for class_name in final_train_classes:
        train_count = summary_counter[(class_name, "train")]
        val_count = summary_counter[(class_name, "val")]
        if train_count == 0 or val_count == 0:
            raise RuntimeError(
                f"{class_name} has an empty split: "
                f"train={train_count}, val={val_count}"
            )

        summary_rows.append(
            {
                "class_name": class_name,
                "category_name": infer_category(class_name),
                "class_index": class_to_idx[class_name],
                "train_images": train_count,
                "val_images": val_count,
                "total_images": train_count + val_count,
                "val_ratio_actual": val_count / (train_count + val_count),
            }
        )

    write_csv(
        output_root / "dataset_split.csv",
        sorted(
            manifest_rows,
            key=lambda row: (
                row["class_name"],
                row["split"],
                row["destination_path"],
            ),
        ),
        [
            "class_name",
            "category_name",
            "split",
            "source_path",
            "destination_path",
            "split_reason",
        ],
    )
    write_csv(
        output_root / "dataset_summary.csv",
        summary_rows,
        [
            "class_name",
            "category_name",
            "class_index",
            "train_images",
            "val_images",
            "total_images",
            "val_ratio_actual",
        ],
    )

    (output_root / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "dataset_config.json").write_text(
        json.dumps(
            {
                "source": str(source_root),
                "output": str(output_root),
                "spur_prefix": args.spur_prefix,
                "val_ratio": args.val_ratio,
                "seed": args.seed,
                "num_instances": len(final_train_classes),
                "num_train_images": sum(
                    int(row["train_images"]) for row in summary_rows
                ),
                "num_val_images": sum(
                    int(row["val_images"]) for row in summary_rows
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[DONE] Dataset preparation completed.")
    print(
        f"[DONE] Instances: {len(final_train_classes)}, "
        f"train images: "
        f"{sum(int(row['train_images']) for row in summary_rows)}, "
        f"val images: "
        f"{sum(int(row['val_images']) for row in summary_rows)}"
    )
    print(f"[DONE] Summary: {output_root / 'dataset_summary.csv'}")
    print(f"[DONE] Manifest: {output_root / 'dataset_split.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[STOPPED] Interrupted by user.", file=sys.stderr)
        sys.exit(130)