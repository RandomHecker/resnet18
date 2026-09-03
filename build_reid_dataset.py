
"""
Build an instance-ReID dataset from an existing YOLO detection dataset.

What this script does
---------------------
1. Reads YOLO images and label TXT files.
2. Uses the YOLO ground-truth boxes to crop objects.
3. Ignores selected detection classes, e.g. "box".
4. Extracts pretrained visual embeddings from every crop.
5. Clusters crops separately inside each YOLO category.
6. Writes ImageFolder-style train/val folders:
       output/train/spur_gear_001/*.jpg
       output/val/spur_gear_001/*.jpg
7. Writes manifests and contact sheets for manual correction.

Important
---------
The clustering result is only a bootstrap. A pretrained model cannot know the
true physical instance identity with certainty. Manually MOVE wrongly grouped
images to the correct instance folder before training the final ReID model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import timm
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.cluster import AgglomerativeClustering
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


@dataclass
class CropRecord:
    split: str
    source_image: Path
    source_label: Path
    object_index: int
    class_id: int
    category_name: str
    bbox_xyxy: tuple[int, int, int, int]
    crop_path: Path
    instance_name: str = ""
    cluster_id: int = -1
    own_similarity: float = float("nan")
    second_similarity: float = float("nan")
    similarity_margin: float = float("nan")


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "class"


def parse_key_value_map(text: str | None, value_type):
    """
    Parse:
        "spur gear=2,tape measure=3"
    or:
        "0=2,2=3"
    """
    result = {}
    if not text:
        return result

    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid mapping item {item!r}. Expected key=value."
            )
        key, value = item.split("=", 1)
        result[key.strip()] = value_type(value.strip())
    return result


def normalize_names(raw_names) -> dict[int, str]:
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(key): str(value) for key, value in raw_names.items()}
    raise ValueError("YAML 'names' must be a list or a dictionary.")


def resolve_dataset_root(yaml_path: Path, data: dict) -> Path:
    raw_root = Path(data.get("path", yaml_path.parent))
    if not raw_root.is_absolute():
        raw_root = yaml_path.parent / raw_root
    return raw_root.expanduser().resolve()


def resolve_split_path(dataset_root: Path, value: str | None) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    split_path = Path(str(value))
    if not split_path.is_absolute():
        split_path = dataset_root / split_path
    return split_path.expanduser().resolve()


def infer_label_dir(image_dir: Path) -> Path:
    """
    Standard YOLO layout:
        .../images/train  -> .../labels/train
        .../images/val    -> .../labels/val
    """
    parts = list(image_dir.parts)
    image_positions = [i for i, part in enumerate(parts) if part == "images"]
    if not image_positions:
        raise ValueError(
            f"Cannot infer label directory from {image_dir}. "
            "Expected an 'images' path component."
        )
    parts[image_positions[-1]] = "labels"
    return Path(*parts)


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        path for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def yolo_to_xyxy(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    image_width: int,
    image_height: int,
    margin: float,
) -> tuple[int, int, int, int]:
    cx = x_center * image_width
    cy = y_center * image_height
    bw = box_width * image_width
    bh = box_height * image_height

    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    x_margin = bw * margin
    y_margin = bh * margin

    x1 = max(0, math.floor(x1 - x_margin))
    y1 = max(0, math.floor(y1 - y_margin))
    x2 = min(image_width, math.ceil(x2 + x_margin))
    y2 = min(image_height, math.ceil(y2 + y_margin))
    return x1, y1, x2, y2


def build_crops(
    yaml_path: Path,
    output_root: Path,
    splits: list[str],
    ignored_ids: set[int],
    ignored_names: set[str],
    margin: float,
    min_crop_size: int,
    jpeg_quality: int,
) -> tuple[list[CropRecord], dict[int, str], Path]:
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    class_names = normalize_names(data["names"])
    dataset_root = resolve_dataset_root(yaml_path, data)
    staging_root = output_root / "_staging"

    records: list[CropRecord] = []
    missing_labels = 0
    malformed_rows = 0
    skipped_small = 0

    for split in splits:
        image_dir = resolve_split_path(dataset_root, data.get(split))
        if image_dir is None:
            print(f"[INFO] Split {split!r} is empty; skipped.")
            continue
        if not image_dir.exists():
            raise FileNotFoundError(
                f"Image directory for split {split!r} does not exist: {image_dir}"
            )

        label_dir = infer_label_dir(image_dir)
        image_paths = list_images(image_dir)
        print(
            f"[INFO] {split}: {len(image_paths)} images, "
            f"labels expected under {label_dir}"
        )

        for image_path in tqdm(image_paths, desc=f"Cropping {split}"):
            relative_image = image_path.relative_to(image_dir)
            label_path = (label_dir / relative_image).with_suffix(".txt")

            if not label_path.exists():
                missing_labels += 1
                continue

            try:
                with Image.open(image_path) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
            except Exception as exc:
                print(f"[WARN] Cannot open image {image_path}: {exc}")
                continue

            width, height = image.size
            lines = label_path.read_text(encoding="utf-8").splitlines()

            for object_index, line in enumerate(lines):
                tokens = line.strip().split()
                if not tokens:
                    continue
                if len(tokens) < 5:
                    malformed_rows += 1
                    print(
                        f"[WARN] Malformed label row: {label_path}:{object_index + 1}"
                    )
                    continue

                try:
                    class_id = int(float(tokens[0]))
                    x_center, y_center, box_width, box_height = map(
                        float, tokens[1:5]
                    )
                except ValueError:
                    malformed_rows += 1
                    print(
                        f"[WARN] Non-numeric label row: "
                        f"{label_path}:{object_index + 1}"
                    )
                    continue

                if class_id not in class_names:
                    print(
                        f"[WARN] Unknown class id {class_id} in {label_path}; skipped."
                    )
                    continue

                category_name = class_names[class_id]
                if (
                    class_id in ignored_ids
                    or category_name.strip().lower() in ignored_names
                ):
                    continue

                x1, y1, x2, y2 = yolo_to_xyxy(
                    x_center=x_center,
                    y_center=y_center,
                    box_width=box_width,
                    box_height=box_height,
                    image_width=width,
                    image_height=height,
                    margin=margin,
                )

                if x2 - x1 < min_crop_size or y2 - y1 < min_crop_size:
                    skipped_small += 1
                    continue

                crop = image.crop((x1, y1, x2, y2))

                safe_relative = "__".join(relative_image.with_suffix("").parts)
                filename = (
                    f"{split}__{safe_relative}__obj{object_index:03d}.jpg"
                )
                category_slug = slugify(category_name)
                crop_path = staging_root / category_slug / filename
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                crop.save(crop_path, quality=jpeg_quality, subsampling=0)

                records.append(
                    CropRecord(
                        split=split,
                        source_image=image_path,
                        source_label=label_path,
                        object_index=object_index,
                        class_id=class_id,
                        category_name=category_name,
                        bbox_xyxy=(x1, y1, x2, y2),
                        crop_path=crop_path,
                    )
                )

    print(f"[INFO] Created {len(records)} object crops.")
    if missing_labels:
        print(f"[WARN] Images without label TXT: {missing_labels}")
    if malformed_rows:
        print(f"[WARN] Malformed label rows: {malformed_rows}")
    if skipped_small:
        print(f"[WARN] Crops skipped for being too small: {skipped_small}")

    if not records:
        raise RuntimeError("No crops were created. Check paths and ignored classes.")

    return records, class_names, dataset_root


class CropDataset(Dataset):
    def __init__(self, records: list[CropRecord], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.crop_path) as opened:
            image = opened.convert("RGB")
        return index, self.transform(image)


def extract_embeddings(
    records: list[CropRecord],
    model_name: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    print(f"[INFO] Loading pretrained feature model: {model_name}")
    try:
        model = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained model. The first run normally requires "
            "internet access to download weights. "
            f"Original error: {exc}"
        ) from exc

    model = model.to(device).eval()
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(
        **data_config,
        is_training=False,
    )

    dataset = CropDataset(records, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    embedding_chunks: list[torch.Tensor] = []
    index_chunks: list[torch.Tensor] = []

    with torch.inference_mode():
        for indices, images in tqdm(loader, desc="Extracting embeddings"):
            images = images.to(device, non_blocking=True)

            if device.type == "cuda":
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    output = model(images)
            else:
                output = model(images)

            if isinstance(output, (tuple, list)):
                output = output[0]
            if output.ndim > 2:
                output = output.flatten(2).mean(dim=-1)

            output = F.normalize(output.float(), p=2, dim=1)
            embedding_chunks.append(output.cpu())
            index_chunks.append(indices.cpu())

    embeddings = torch.cat(embedding_chunks, dim=0)
    indices = torch.cat(index_chunks, dim=0)

    ordered = torch.empty_like(embeddings)
    ordered[indices] = embeddings
    return ordered.numpy().astype(np.float32, copy=False)


def lookup_category_value(
    mapping: dict[str, object],
    category_name: str,
    class_id: int,
):
    if category_name in mapping:
        return mapping[category_name]
    lowered = category_name.lower()
    for key, value in mapping.items():
        if key.lower() == lowered:
            return value
    if str(class_id) in mapping:
        return mapping[str(class_id)]
    return None


def relabel_clusters_deterministically(
    raw_labels: np.ndarray,
    category_records: list[CropRecord],
) -> np.ndarray:
    cluster_to_first_key: dict[int, str] = {}
    for label in np.unique(raw_labels):
        member_keys = [
            (
                record.split,
                str(record.source_image),
                record.object_index,
            )
            for record, member_label in zip(category_records, raw_labels)
            if member_label == label
        ]
        cluster_to_first_key[int(label)] = repr(min(member_keys))

    ordered_old_labels = sorted(
        cluster_to_first_key,
        key=lambda label: cluster_to_first_key[label],
    )
    old_to_new = {
        old_label: new_label
        for new_label, old_label in enumerate(ordered_old_labels)
    }
    return np.array(
        [old_to_new[int(label)] for label in raw_labels],
        dtype=np.int64,
    )


def cluster_category(
    features: np.ndarray,
    category_records: list[CropRecord],
    n_clusters: int | None,
    distance_threshold: float,
) -> np.ndarray:
    sample_count = len(category_records)
    if sample_count == 1:
        return np.zeros(1, dtype=np.int64)

    if n_clusters is not None:
        if n_clusters < 1:
            raise ValueError("Number of instances must be at least 1.")
        if n_clusters > sample_count:
            raise ValueError(
                f"Requested {n_clusters} clusters for only {sample_count} crops."
            )
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average",
        )
    else:
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
            compute_full_tree=True,
        )

    raw_labels = clusterer.fit_predict(features)
    return relabel_clusters_deterministically(raw_labels, category_records)


def calculate_cluster_scores(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cluster_ids = sorted(int(value) for value in np.unique(labels))
    centroids = []

    for cluster_id in cluster_ids:
        centroid = features[labels == cluster_id].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        centroids.append(centroid)

    centroid_matrix = np.stack(centroids, axis=0)
    similarities = features @ centroid_matrix.T

    own_similarities = np.empty(len(features), dtype=np.float32)
    second_similarities = np.empty(len(features), dtype=np.float32)

    cluster_id_to_column = {
        cluster_id: column
        for column, cluster_id in enumerate(cluster_ids)
    }

    for index, label in enumerate(labels):
        own_column = cluster_id_to_column[int(label)]
        own_similarities[index] = similarities[index, own_column]

        if len(cluster_ids) == 1:
            second_similarities[index] = -1.0
        else:
            row = similarities[index].copy()
            row[own_column] = -np.inf
            second_similarities[index] = float(np.max(row))

    margins = own_similarities - second_similarities
    return own_similarities, second_similarities, margins


def make_contact_sheet(
    records: list[CropRecord],
    output_path: Path,
    max_images: int,
    thumb_size: int = 180,
    columns: int = 5,
) -> None:
    # Lowest-margin members first: these are the most useful to inspect.
    selected = sorted(
        records,
        key=lambda record: (
            record.similarity_margin,
            record.own_similarity,
        ),
    )[:max_images]

    if not selected:
        return

    font = ImageFont.load_default()
    text_height = 54
    rows = math.ceil(len(selected) / columns)
    sheet = Image.new(
        "RGB",
        (columns * thumb_size, rows * (thumb_size + text_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(selected):
        row = index // columns
        column = index % columns
        x = column * thumb_size
        y = row * (thumb_size + text_height)

        with Image.open(record.crop_path) as opened:
            thumb = ImageOps.fit(
                opened.convert("RGB"),
                (thumb_size, thumb_size),
            )
        sheet.paste(thumb, (x, y))

        text = (
            f"{record.split} obj{record.object_index}\n"
            f"sim={record.own_similarity:.3f} "
            f"margin={record.similarity_margin:.3f}\n"
            f"{record.crop_path.name[:28]}"
        )
        draw.multiline_text(
            (x + 3, y + thumb_size + 2),
            text,
            fill="black",
            font=font,
            spacing=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def write_outputs(
    records: list[CropRecord],
    embeddings: np.ndarray,
    output_root: Path,
    num_instances_map: dict[str, int],
    thresholds_map: dict[str, float],
    default_threshold: float,
    review_images: int,
) -> None:
    by_category: dict[tuple[int, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_category[(record.class_id, record.category_name)].append(index)

    instance_metadata = {}
    all_instance_names = set()

    for (class_id, category_name), indices in sorted(by_category.items()):
        category_features = embeddings[indices]
        category_records = [records[index] for index in indices]

        requested_clusters = lookup_category_value(
            num_instances_map,
            category_name,
            class_id,
        )
        threshold_override = lookup_category_value(
            thresholds_map,
            category_name,
            class_id,
        )
        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else default_threshold
        )

        labels = cluster_category(
            features=category_features,
            category_records=category_records,
            n_clusters=(
                int(requested_clusters)
                if requested_clusters is not None
                else None
            ),
            distance_threshold=threshold,
        )

        own, second, margins = calculate_cluster_scores(
            category_features,
            labels,
        )

        category_slug = slugify(category_name)
        cluster_count = len(np.unique(labels))
        mode = (
            f"fixed n={requested_clusters}"
            if requested_clusters is not None
            else f"threshold={threshold:.3f}"
        )
        print(
            f"[INFO] {category_name}: {len(indices)} crops -> "
            f"{cluster_count} instance folders ({mode})"
        )

        for local_index, global_index in enumerate(indices):
            cluster_id = int(labels[local_index])
            instance_name = f"{category_slug}_{cluster_id + 1:03d}"

            record = records[global_index]
            record.cluster_id = cluster_id
            record.instance_name = instance_name
            record.own_similarity = float(own[local_index])
            record.second_similarity = float(second[local_index])
            record.similarity_margin = float(margins[local_index])

            destination_dir = output_root / record.split / instance_name
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / record.crop_path.name
            shutil.copy2(record.crop_path, destination)

            all_instance_names.add(instance_name)
            instance_metadata.setdefault(
                instance_name,
                {
                    "category_id": class_id,
                    "category_name": category_name,
                    "cluster_id": cluster_id,
                    "counts": defaultdict(int),
                },
            )
            instance_metadata[instance_name]["counts"][record.split] += 1

        for cluster_id in sorted(int(value) for value in np.unique(labels)):
            instance_name = f"{category_slug}_{cluster_id + 1:03d}"
            cluster_records = [
                record
                for record in category_records
                if record.instance_name == instance_name
            ]
            make_contact_sheet(
                cluster_records,
                output_root / "review" / category_slug / f"{instance_name}.jpg",
                max_images=review_images,
            )

    class_to_idx = {
        instance_name: index
        for index, instance_name in enumerate(sorted(all_instance_names))
    }

    serializable_metadata = {}
    for instance_name, metadata in sorted(instance_metadata.items()):
        serializable_metadata[instance_name] = {
            "category_id": metadata["category_id"],
            "category_name": metadata["category_name"],
            "cluster_id": metadata["cluster_id"],
            "counts": dict(metadata["counts"]),
        }

    (output_root / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_root / "instances.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"instances": serializable_metadata},
            handle,
            allow_unicode=True,
            sort_keys=False,
        )

    manifest_fields = [
        "split",
        "instance_name",
        "cluster_id",
        "category_id",
        "category_name",
        "crop_path",
        "source_image",
        "source_label",
        "object_index",
        "x1",
        "y1",
        "x2",
        "y2",
        "own_similarity",
        "second_similarity",
        "similarity_margin",
    ]

    with (output_root / "manifest.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()

        for record in sorted(
            records,
            key=lambda item: (
                item.instance_name,
                item.split,
                str(item.source_image),
                item.object_index,
            ),
        ):
            x1, y1, x2, y2 = record.bbox_xyxy
            final_crop = (
                output_root
                / record.split
                / record.instance_name
                / record.crop_path.name
            )
            writer.writerow(
                {
                    "split": record.split,
                    "instance_name": record.instance_name,
                    "cluster_id": record.cluster_id,
                    "category_id": record.class_id,
                    "category_name": record.category_name,
                    "crop_path": str(final_crop),
                    "source_image": str(record.source_image),
                    "source_label": str(record.source_label),
                    "object_index": record.object_index,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "own_similarity": f"{record.own_similarity:.6f}",
                    "second_similarity": f"{record.second_similarity:.6f}",
                    "similarity_margin": f"{record.similarity_margin:.6f}",
                }
            )

    uncertain_records = sorted(
        records,
        key=lambda item: (
            item.similarity_margin,
            item.own_similarity,
        ),
    )
    with (output_root / "review_uncertain.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()

        for record in uncertain_records:
            x1, y1, x2, y2 = record.bbox_xyxy
            final_crop = (
                output_root
                / record.split
                / record.instance_name
                / record.crop_path.name
            )
            writer.writerow(
                {
                    "split": record.split,
                    "instance_name": record.instance_name,
                    "cluster_id": record.cluster_id,
                    "category_id": record.class_id,
                    "category_name": record.category_name,
                    "crop_path": str(final_crop),
                    "source_image": str(record.source_image),
                    "source_label": str(record.source_label),
                    "object_index": record.object_index,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "own_similarity": f"{record.own_similarity:.6f}",
                    "second_similarity": f"{record.second_similarity:.6f}",
                    "similarity_margin": f"{record.similarity_margin:.6f}",
                }
            )

    print("\n[INFO] Per-instance split counts:")
    for instance_name, metadata in sorted(serializable_metadata.items()):
        counts = metadata["counts"]
        count_text = ", ".join(
            f"{split}={count}" for split, count in sorted(counts.items())
        )
        print(f"  {instance_name}: {count_text}")

    print(
        "\n[IMPORTANT] Check instances that are missing train or val samples. "
        "Do not randomly duplicate near-identical frames across splits just to "
        "fill a folder; collect or reassign genuinely separate-session images."
    )


def parse_ignore_values(
    ignore_text: str,
    class_names: dict[int, str],
) -> tuple[set[int], set[str]]:
    ignored_ids: set[int] = set()
    ignored_names: set[str] = set()

    for item in ignore_text.split(","):
        item = item.strip()
        if not item:
            continue
        if re.fullmatch(r"\d+", item):
            ignored_ids.add(int(item))
        else:
            ignored_names.add(item.lower())

    for class_id, class_name in class_names.items():
        if class_name.lower() in ignored_names:
            ignored_ids.add(class_id)

    return ignored_ids, ignored_names


def read_class_names(yaml_path: Path) -> dict[int, str]:
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return normalize_names(data["names"])


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Crop an existing YOLO dataset and bootstrap instance folders "
            "with pretrained visual embeddings."
        )
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        required=True,
        help="Existing YOLO dataset YAML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output ReID dataset directory.",
    )
    parser.add_argument(
        "--splits",
        default="train,val",
        help="Comma-separated YAML split keys. Default: train,val",
    )
    parser.add_argument(
        "--ignore",
        default="box",
        help=(
            "Comma-separated class names or IDs to ignore. "
            "Default: box"
        ),
    )
    parser.add_argument(
        "--model",
        default="vit_small_patch14_dinov2.lvd142m",
        help=(
            "timm pretrained model name. Default uses DINOv2 ViT-S/14. "
            "For a faster CPU baseline, use --model resnet18."
        ),
    )
    parser.add_argument(
        "--num-instances",
        default=None,
        help=(
            'Optional known cluster counts, e.g. '
            '"spur gear=2,tape measure=3,screwdriver=4,allen wrench set=2". '
            "Keys may also be YOLO class IDs."
        ),
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.25,
        help=(
            "Cosine-distance threshold used when the number of instances is "
            "unknown. Smaller creates more clusters. Default: 0.25"
        ),
    )
    parser.add_argument(
        "--category-thresholds",
        default=None,
        help=(
            'Optional per-category thresholds, e.g. '
            '"spur gear=0.18,tape measure=0.28".'
        ),
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.08,
        help="Extra crop margin as a fraction of box width/height. Default: 0.08",
    )
    parser.add_argument(
        "--min-crop-size",
        type=int,
        default=24,
        help="Skip crops narrower or shorter than this pixel size. Default: 24",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding extraction batch size. Default: 32",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers. Use 0 if multiprocessing causes issues.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device. Default: auto",
    )
    parser.add_argument(
        "--review-images",
        type=int,
        default=40,
        help="Maximum crops shown in each review contact sheet. Default: 40",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="Saved crop JPEG quality. Default: 95",
    )
    parser.add_argument(
        "--keep-staging",
        action="store_true",
        help="Keep output/_staging after completion.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the existing output directory before running.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    yaml_path = args.yaml.expanduser().resolve()
    output_root = args.output.expanduser().resolve()

    if not yaml_path.exists():
        parser.error(f"YAML does not exist: {yaml_path}")

    if output_root.exists():
        if not args.overwrite:
            parser.error(
                f"Output already exists: {output_root}\n"
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    class_names = read_class_names(yaml_path)
    ignored_ids, ignored_names = parse_ignore_values(
        args.ignore,
        class_names,
    )

    split_names = [
        item.strip()
        for item in args.splits.split(",")
        if item.strip()
    ]
    num_instances_map = parse_key_value_map(
        args.num_instances,
        int,
    )
    category_thresholds = parse_key_value_map(
        args.category_thresholds,
        float,
    )

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("--device cuda requested, but CUDA is unavailable.")
        device = torch.device(args.device)

    print(f"[INFO] Device: {device}")
    print(
        "[INFO] Ignored classes: "
        + ", ".join(
            f"{class_id}:{class_names.get(class_id, '?')}"
            for class_id in sorted(ignored_ids)
        )
    )

    records, _, _ = build_crops(
        yaml_path=yaml_path,
        output_root=output_root,
        splits=split_names,
        ignored_ids=ignored_ids,
        ignored_names=ignored_names,
        margin=args.margin,
        min_crop_size=args.min_crop_size,
        jpeg_quality=args.jpeg_quality,
    )

    embeddings = extract_embeddings(
        records=records,
        model_name=args.model,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    np.save(output_root / "bootstrap_embeddings.npy", embeddings)

    write_outputs(
        records=records,
        embeddings=embeddings,
        output_root=output_root,
        num_instances_map=num_instances_map,
        thresholds_map=category_thresholds,
        default_threshold=args.distance_threshold,
        review_images=args.review_images,
    )

    if not args.keep_staging:
        shutil.rmtree(output_root / "_staging", ignore_errors=True)

    print(f"\n[DONE] ReID dataset written to: {output_root}")
    print(f"[DONE] Manual review sheets: {output_root / 'review'}")
    print(f"[DONE] Lowest-confidence assignments: {output_root / 'review_uncertain.csv'}")
    print(
        "[NEXT] Manually MOVE wrong crops between instance folders. "
        "Do not copy the same crop into two GT folders."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())