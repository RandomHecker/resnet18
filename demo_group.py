"""
Run a five-group spur-gear ReID demonstration with a trained ResNet18 checkpoint.

The script creates exactly five query groups:
  Group 1: all images from one instance
  Group 2: exactly 5 images from 3 to 5 different instances
  Group 3: exactly 5 images from 3 to 5 different instances
  Group 4: all images from one instance
  Group 5: all images from one instance

Groups 1, 4, and 5 contain 3 to 5 images by default. Groups 2 and 3 always
contain exactly 5 images, with every selected instance represented at least
once. It reports three complementary views of model behavior:

1. Pair verification
   For every image pair, decide SAME / DIFFERENT using cosine similarity and
   the validation threshold stored in best.pt.

2. Group clustering
   Estimate how many physical instances are present in the group and summarize
   the predicted SAME / MIXED decision.

3. Gallery retrieval
   Build one prototype per spur-gear instance from train images, then show the
   top-K instance candidates for every query image.

Outputs
-------
- group_01.png ... group_05.png: paper-style qualitative group summaries
- groups_overview.png: compact paper-style overview of all five groups
- nearest_matches.png: each query beside its nearest gallery image
- embedding_pca.png: 2-D PCA visualization of sampled embeddings
- similarity_distribution.png: same/different pair score distributions
- group_results.csv: one row per group
- image_results.csv: top-K gallery predictions per image
- pair_results.csv: one row per image pair
- summary.json: machine-readable summary

Example
-------
python demo_groups.py \
  --data /home/hsuanhao/dataset/Webcam/ReIDDataset_80_20 \
  --checkpoint /home/hsuanhao/runs/resnet18_reid_microepoch/best.pt \
  --output /home/hsuanhao/runs/reid_group_demo \
  --device cuda \
  --seed 42 \
  --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PyQt5.QtCore import QRect, QRectF, Qt
    from PyQt5.QtGui import (
        QColor,
        QFont,
        QFontMetrics,
        QImage,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PyQt5.QtWidgets import QApplication
except ImportError:  # pragma: no cover - checked at runtime for a clear message.
    QApplication = None
    QColor = None
    QFont = None
    QFontMetrics = None
    QImage = None
    QPainter = None
    QPainterPath = None
    QPen = None
    QRect = None
    QRectF = None
    Qt = None
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

_QT_APP = None


class SquarePad:
    def __init__(self, fill: tuple[int, int, int] = (114, 114, 114)):
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        left = (side - width) // 2
        top = (side - height) // 2
        right = side - width - left
        bottom = side - height - top
        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=self.fill,
        )


class ResNet18ReID(nn.Module):
    def __init__(
        self,
        num_instances: int,
        embedding_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding_head = nn.Sequential(
            nn.Linear(512, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(embedding_dim, num_instances)

    def forward(self, images: torch.Tensor):
        features = self.backbone(images)
        bn_features = self.embedding_head(features)
        logits = self.classifier(self.dropout(bn_features))
        embeddings = F.normalize(bn_features, p=2, dim=1)
        return embeddings, logits


@dataclass(frozen=True)
class QueryItem:
    group_id: int
    group_kind: str
    image_path: Path
    instance_name: str


@dataclass(frozen=True)
class GalleryItem:
    image_path: Path
    instance_name: str


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Cannot read image {path}: {exc}") from exc
        return self.transform(image), index


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def select_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_transform(image_size: int):
    return transforms.Compose(
        [
            SquarePad(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


@torch.inference_mode()
def extract_embeddings(
    model: nn.Module,
    paths: list[Path],
    transform,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    description: str,
) -> np.ndarray:
    dataset = ImagePathDataset(paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    result: torch.Tensor | None = None
    model.eval()

    for images, indices in tqdm(loader, desc=description, dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                embeddings, _ = model(images)
        else:
            embeddings, _ = model(images)
        embeddings = embeddings.float().cpu()

        if result is None:
            result = torch.empty(
                (len(paths), embeddings.shape[1]),
                dtype=torch.float32,
            )
        result[indices.long()] = embeddings

    if result is None:
        raise RuntimeError("No images were provided for embedding extraction.")
    return F.normalize(result, p=2, dim=1).numpy()


def choose_without_replacement_or_reuse(
    available: list[str],
    count: int,
    rng: random.Random,
) -> list[str]:
    if not available:
        raise RuntimeError("No instance IDs are available.")
    if len(available) >= count:
        return rng.sample(available, count)

    selected = available.copy()
    while len(selected) < count:
        selected.append(rng.choice(available))
    rng.shuffle(selected)
    return selected


def sample_paths(
    candidates: list[Path],
    count: int,
    rng: random.Random,
    used_paths: set[Path],
) -> list[Path]:
    unused = [path for path in candidates if path not in used_paths]
    pool = unused if len(unused) >= count else candidates
    if not pool:
        raise RuntimeError("An instance folder has no usable images.")

    if len(pool) >= count:
        selected = rng.sample(pool, count)
    else:
        # Reuse is a last resort for very small validation folders.
        selected = pool.copy()
        while len(selected) < count:
            selected.append(rng.choice(pool))

    used_paths.update(selected)
    return selected


def build_five_groups(
    query_root: Path,
    gear_prefix: str,
    min_group_size: int,
    max_group_size: int,
    seed: int,
) -> list[list[QueryItem]]:
    rng = random.Random(seed)

    instance_to_paths = {
        path.name: list_images(path)
        for path in sorted(query_root.iterdir())
        if path.is_dir() and path.name.startswith(gear_prefix)
    }
    instance_to_paths = {
        name: paths
        for name, paths in instance_to_paths.items()
        if paths
    }

    if len(instance_to_paths) < 3:
        raise RuntimeError(
            f"Need at least three {gear_prefix!r} instance folders in "
            f"{query_root}, found {len(instance_to_paths)}. Groups 2 and 3 "
            "must contain at least three different instances."
        )

    instance_names = sorted(instance_to_paths)
    used_role_ids: set[str] = set()

    def select_role_ids(count: int) -> list[str]:
        """
        Prefer instance IDs not used by earlier groups. Reuse IDs only when
        the dataset does not contain enough distinct spur-gear instances.
        IDs inside one group are always unique.
        """
        if count > len(instance_names):
            raise RuntimeError(
                f"Requested {count} different instances, but only "
                f"{len(instance_names)} are available."
            )

        unused = [name for name in instance_names if name not in used_role_ids]
        selected: list[str] = []

        if unused:
            take = min(count, len(unused))
            selected.extend(rng.sample(unused, take))

        if len(selected) < count:
            remaining = [
                name for name in instance_names
                if name not in selected
            ]
            selected.extend(rng.sample(remaining, count - len(selected)))

        used_role_ids.update(selected)
        return selected

    groups: list[list[QueryItem]] = []
    used_paths: set[Path] = set()

    for group_index in range(1, 6):
        if group_index in {2, 3}:
            kind = "mixed"
            size = 5
            distinct_instance_count = rng.randint(
                3,
                min(5, len(instance_names)),
            )
            selected_ids = select_role_ids(distinct_instance_count)

            # Start with one image from every selected instance. Distribute
            # any remaining image slots randomly, so the group contains
            # exactly five images and at least three different identities.
            counts = {instance_name: 1 for instance_name in selected_ids}
            remaining_slots = size - distinct_instance_count
            for _ in range(remaining_slots):
                counts[rng.choice(selected_ids)] += 1

            items: list[QueryItem] = []
            for instance_name in selected_ids:
                paths = sample_paths(
                    instance_to_paths[instance_name],
                    counts[instance_name],
                    rng,
                    used_paths,
                )
                items.extend(
                    QueryItem(
                        group_id=group_index,
                        group_kind=kind,
                        image_path=path,
                        instance_name=instance_name,
                    )
                    for path in paths
                )

            if len(items) != 5:
                raise AssertionError(
                    f"Group {group_index} should contain exactly 5 images, "
                    f"but contains {len(items)}."
                )
            if len({item.instance_name for item in items}) < 3:
                raise AssertionError(
                    f"Group {group_index} should contain at least 3 "
                    "different instances."
                )

            rng.shuffle(items)
            groups.append(items)
            continue

        kind = "same"
        size = rng.randint(min_group_size, max_group_size)
        instance_name = select_role_ids(1)[0]
        paths = sample_paths(
            instance_to_paths[instance_name],
            size,
            rng,
            used_paths,
        )
        groups.append(
            [
                QueryItem(
                    group_id=group_index,
                    group_kind=kind,
                    image_path=path,
                    instance_name=instance_name,
                )
                for path in paths
            ]
        )

    return groups


def build_gallery(
    gallery_root: Path,
    gear_prefix: str,
    max_images_per_instance: int,
    seed: int,
) -> list[GalleryItem]:
    rng = random.Random(seed + 1000)
    items: list[GalleryItem] = []

    for instance_dir in sorted(gallery_root.iterdir()):
        if not instance_dir.is_dir():
            continue
        if not instance_dir.name.startswith(gear_prefix):
            continue

        paths = list_images(instance_dir)
        if max_images_per_instance > 0 and len(paths) > max_images_per_instance:
            paths = rng.sample(paths, max_images_per_instance)
            paths.sort()

        items.extend(
            GalleryItem(image_path=path, instance_name=instance_dir.name)
            for path in paths
        )

    if not items:
        raise RuntimeError(
            f"No gallery images matching {gear_prefix!r} in {gallery_root}."
        )
    return items


def make_prototypes(
    gallery_items: list[GalleryItem],
    gallery_embeddings: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    instance_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(gallery_items):
        instance_to_indices[item.instance_name].append(index)

    names = sorted(instance_to_indices)
    prototypes = []
    for name in names:
        prototype = gallery_embeddings[instance_to_indices[name]].mean(axis=0)
        prototype = prototype / max(np.linalg.norm(prototype), 1e-12)
        prototypes.append(prototype)
    return names, np.stack(prototypes, axis=0)


def pair_metrics(
    similarities: np.ndarray,
    gt_labels: list[str],
    threshold: float,
) -> dict[str, float | int]:
    tp = tn = fp = fn = 0
    same_scores: list[float] = []
    diff_scores: list[float] = []

    for i in range(len(gt_labels)):
        for j in range(i + 1, len(gt_labels)):
            gt_same = gt_labels[i] == gt_labels[j]
            pred_same = similarities[i, j] >= threshold
            if gt_same:
                same_scores.append(float(similarities[i, j]))
            else:
                diff_scores.append(float(similarities[i, j]))

            if gt_same and pred_same:
                tp += 1
            elif not gt_same and not pred_same:
                tn += 1
            elif not gt_same and pred_same:
                fp += 1
            else:
                fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    if math.isfinite(precision) and math.isfinite(recall) and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "pair_count": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "same_mean": float(np.mean(same_scores)) if same_scores else float("nan"),
        "same_min": float(np.min(same_scores)) if same_scores else float("nan"),
        "diff_mean": float(np.mean(diff_scores)) if diff_scores else float("nan"),
        "diff_max": float(np.max(diff_scores)) if diff_scores else float("nan"),
    }


def cluster_group(similarities: np.ndarray, threshold: float) -> np.ndarray:
    count = similarities.shape[0]
    if count == 1:
        return np.zeros(1, dtype=np.int64)

    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    np.fill_diagonal(distances, 0.0)
    clusterer = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="complete",
        distance_threshold=max(0.0, 1.0 - threshold),
        compute_full_tree=True,
    )
    return clusterer.fit_predict(distances)


def fmt_float(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_percent(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:.0f}%"


def compact_instance_name(name: object) -> str:
    text = str(name)
    if text.startswith("spur_gear_"):
        return f"ID {text.removeprefix('spur_gear_')}"
    return text


def group_type_label(is_all_same: bool) -> str:
    return "Same instance" if is_all_same else "Mixed instances"


def correct_count(rows: list[dict[str, object]], key: str) -> int:
    return sum(1 for row in rows if bool(row[key]))


def get_color_for_bool(value: bool) -> str:
    return "#d9f2d9" if value else "#f8d7da"


def get_accent_color(value: bool) -> str:
    return "#1f7a3b" if value else "#c62828"


def get_soft_color(value: bool) -> str:
    return "#eef8f0" if value else "#fff0f0"


def load_display_image(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    return SquarePad(fill=(245, 245, 245))(image)


def ensure_qt_application() -> None:
    global _QT_APP
    if QApplication is None:
        raise RuntimeError(
            "PyQt5 is required to render the paper-style demo figures. "
            "Install PyQt5 or run inside a conda environment that provides it."
        )
    _QT_APP = QApplication.instance()
    if _QT_APP is None:
        _QT_APP = QApplication(["demo_group.py", "-platform", "offscreen"])


def qt_color(value: str) -> QColor:
    return QColor(value)


def qt_font(size: int, bold: bool = False) -> QFont:
    font = QFont("DejaVu Sans")
    font.setPixelSize(size)
    font.setBold(bold)
    return font


def pil_to_qimage(image: Image.Image) -> QImage:
    rgb_image = image.convert("RGB")
    data = rgb_image.tobytes("raw", "RGB")
    qimage = QImage(
        data,
        rgb_image.width,
        rgb_image.height,
        rgb_image.width * 3,
        QImage.Format_RGB888,
    )
    return qimage.copy()


def draw_rounded_rect(
    painter: QPainter,
    rect: QRectF,
    fill: str,
    stroke: str,
    stroke_width: float = 2.0,
    radius: float = 10.0,
) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.fillPath(path, qt_color(fill))
    painter.setPen(QPen(qt_color(stroke), stroke_width))
    painter.drawPath(path)


def draw_text(
    painter: QPainter,
    rect: QRectF,
    text: str,
    size: int,
    color: str = "#111827",
    bold: bool = False,
    flags: object | None = None,
) -> None:
    if flags is None:
        flags = Qt.AlignLeft | Qt.AlignVCenter
    painter.setPen(qt_color(color))
    painter.setFont(qt_font(size, bold=bold))
    painter.drawText(rect, int(flags), text)


def draw_metric_chip(
    painter: QPainter,
    rect: QRectF,
    label: str,
    value: str,
    accent: str | None = None,
    soft_fill: str = "#f8fafc",
) -> None:
    stroke = accent or "#cfd6df"
    draw_rounded_rect(
        painter,
        rect,
        fill=soft_fill,
        stroke=stroke,
        stroke_width=2.0,
        radius=10.0,
    )
    draw_text(
        painter,
        QRectF(rect.x(), rect.y() + 17, rect.width(), 31),
        label,
        size=22,
        color="#4b5563",
        bold=False,
        flags=Qt.AlignCenter,
    )
    draw_text(
        painter,
        QRectF(rect.x() + 8, rect.y() + 52, rect.width() - 16, 49),
        value,
        size=25,
        color="#111827",
        bold=True,
        flags=Qt.AlignCenter,
    )


def save_qimage(image: QImage, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(output_path)):
        raise RuntimeError(f"Failed to save image: {output_path}")


def save_group_figure(
    group_id: int,
    items: list[QueryItem],
    similarities: np.ndarray,
    threshold: float,
    predicted_clusters: np.ndarray,
    image_rows: list[dict[str, object]],
    group_row: dict[str, object],
    output_path: Path,
) -> None:
    del similarities, threshold
    ensure_qt_application()

    count = len(items)
    gt_all_same = bool(group_row["gt_all_same"])
    pred_all_same = bool(group_row["pred_all_same"])
    group_correct = bool(group_row["group_decision_correct"])
    image_correct = correct_count(image_rows, "top1_correct")
    pair_total = int(group_row["pair_count"])
    pair_correct = int(group_row["tp"]) + int(group_row["tn"])
    ari = float(group_row["adjusted_rand_index"])

    margin = 70
    gap = 34
    title_h = 245
    panel_w = 430
    panel_h = 705
    canvas_w = max(2300, margin * 2 + count * panel_w + (count - 1) * gap)
    canvas_h = 1090
    image = QImage(canvas_w, canvas_h, QImage.Format_ARGB32)
    image.fill(qt_color("#fbfbf8"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

    draw_text(
        painter,
        QRectF(margin, 48, 780, 62),
        f"Group {group_id}: {group_type_label(gt_all_same)}",
        size=46,
        bold=True,
        color="#111827",
    )
    draw_text(
        painter,
        QRectF(margin, 118, 980, 46),
        (
            f"GT: {group_type_label(gt_all_same)}   |   "
            f"Prediction: {group_type_label(pred_all_same)}"
        ),
        size=27,
        color="#374151",
    )

    chips = [
        (
            "Instances",
            (
                f"GT {group_row['gt_cluster_count']} / "
                f"Pred {group_row['pred_cluster_count']}\n"
                f"ARI {fmt_float(ari)}"
            ),
            None,
            "#f8fafc",
        ),
        (
            "Pair verification",
            f"{pair_correct}/{pair_total}\n{fmt_percent(float(group_row['pair_accuracy']))}",
            None,
            "#f8fafc",
        ),
        (
            "Top-1 retrieval",
            (
                f"{image_correct}/{count}\n"
                f"{fmt_percent(float(group_row['image_top1_accuracy']))}"
            ),
            None,
            "#f8fafc",
        ),
    ]
    chip_w = 225
    chip_h = 112
    chip_gap = 34
    chip_x = canvas_w - margin - len(chips) * chip_w - (len(chips) - 1) * chip_gap
    for chip_index, (label, value, accent, fill) in enumerate(chips):
        draw_metric_chip(
            painter,
            QRectF(chip_x + chip_index * (chip_w + chip_gap), 55, chip_w, chip_h),
            label,
            value,
            accent=accent,
            soft_fill=fill,
        )

    start_x = (canvas_w - (count * panel_w + (count - 1) * gap)) / 2
    panel_y = title_h
    for index, item in enumerate(items):
        row = image_rows[index]
        correct = bool(row["top1_correct"])
        accent = get_accent_color(correct)
        x = start_x + index * (panel_w + gap)
        card = QRectF(x, panel_y, panel_w, panel_h)

        draw_rounded_rect(
            painter,
            QRectF(card.x() + 7, card.y() + 9, card.width(), card.height()),
            fill="#eceff3",
            stroke="#eceff3",
            stroke_width=0.0,
            radius=14.0,
        )
        draw_rounded_rect(
            painter,
            card,
            fill="#ffffff",
            stroke="#d8dee8",
            stroke_width=2.0,
            radius=14.0,
        )
        painter.setPen(QPen(qt_color(accent), 7))
        painter.drawLine(
            int(card.x()),
            int(card.y() + 16),
            int(card.x()),
            int(card.y() + card.height() - 16),
        )

        draw_text(
            painter,
            QRectF(card.x(), card.y() + 22, card.width(), 42),
            f"Query {index + 1}",
            size=30,
            bold=True,
            color="#111827",
            flags=Qt.AlignCenter,
        )

        image_rect = QRectF(card.x() + 34, card.y() + 84, card.width() - 68, 362)
        draw_rounded_rect(
            painter,
            image_rect,
            fill="#f3f4f6",
            stroke=accent,
            stroke_width=5.0,
            radius=8.0,
        )
        qimage = pil_to_qimage(load_display_image(item.image_path))
        painter.drawImage(image_rect.adjusted(5, 5, -5, -5), qimage)

        info_x = card.x() + 44
        info_y = card.y() + 490
        label_w = 105
        value_w = card.width() - 180
        info_rows = [
            ("GT", compact_instance_name(item.instance_name)),
            ("Top-1", compact_instance_name(row["top1_instance"])),
            ("Score", f"{float(row['top1_score']):.3f}"),
            ("Cluster", f"C{int(predicted_clusters[index]) + 1}"),
        ]
        for row_index, (label, value) in enumerate(info_rows):
            y = info_y + row_index * 43
            draw_text(
                painter,
                QRectF(info_x, y, label_w, 34),
                label,
                size=24,
                color="#6b7280",
                bold=True,
            )
            draw_text(
                painter,
                QRectF(info_x + label_w, y, value_w, 34),
                value,
                size=25,
                color="#111827",
                bold=False,
            )

    painter.end()
    save_qimage(image, output_path)

def save_overview(
    groups: list[list[QueryItem]],
    group_rows: list[dict[str, object]],
    image_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    ensure_qt_application()

    max_count = max(len(group) for group in groups)
    margin = 58
    summary_w = 500
    thumb = 190
    query_w = 220
    query_gap = 45
    summary_gap = 70
    title_h = 92
    row_h = 270
    row_gap = 54
    canvas_w = int(
        margin * 2
        + summary_w
        + summary_gap
        + max_count * query_w
        + (max_count - 1) * query_gap
    )
    canvas_h = int(margin + title_h + len(groups) * row_h + (len(groups) - 1) * row_gap + 52)
    image = QImage(canvas_w, canvas_h, QImage.Format_ARGB32)
    image.fill(qt_color("#fbfbf8"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

    draw_text(
        painter,
        QRectF(0, 30, canvas_w, 60),
        "Spur Gear ReID Qualitative Summary",
        size=42,
        bold=True,
        color="#111827",
        flags=Qt.AlignCenter,
    )

    row_offset = 0
    for row_index, (items, result) in enumerate(zip(groups, group_rows)):
        group_image_rows = image_rows[row_offset:row_offset + len(items)]
        row_offset += len(items)

        y = margin + title_h + row_index * (row_h + row_gap)
        group_correct = bool(result["group_decision_correct"])
        accent_color = get_accent_color(group_correct)

        image_correct = correct_count(group_image_rows, "top1_correct")
        pair_total = int(result["pair_count"])
        pair_correct = int(result["tp"]) + int(result["tn"])
        gt_all_same = bool(result["gt_all_same"])
        pred_all_same = bool(result["pred_all_same"])
        summary_rect = QRectF(margin, y, summary_w, row_h)
        draw_rounded_rect(
            painter,
            QRectF(summary_rect.x() + 6, summary_rect.y() + 7, summary_w, row_h),
            fill="#eceff3",
            stroke="#eceff3",
            stroke_width=0.0,
            radius=12.0,
        )
        draw_rounded_rect(
            painter,
            summary_rect,
            fill="#ffffff",
            stroke="#d8dee8",
            stroke_width=2.0,
            radius=12.0,
        )
        painter.setPen(QPen(qt_color(accent_color), 7))
        painter.drawLine(
            int(summary_rect.x()),
            int(summary_rect.y() + 14),
            int(summary_rect.x()),
            int(summary_rect.y() + summary_rect.height() - 14),
        )
        summary_lines = [
            (f"Group {row_index + 1}", 31, True, "#111827"),
            (f"GT: {group_type_label(gt_all_same)}", 23, True, "#111827"),
            (f"Pred: {group_type_label(pred_all_same)}", 23, True, "#111827"),
            (
                f"Instances: GT {result['gt_cluster_count']} / "
                f"Pred {result['pred_cluster_count']}",
                23,
                True,
                "#111827",
            ),
            (f"Pair: {pair_correct}/{pair_total}", 23, True, "#111827"),
            (f"Top-1: {image_correct}/{len(items)}", 23, True, "#111827"),
        ]
        text_y = summary_rect.y() + 26
        for text, size, bold, color in summary_lines:
            draw_text(
                painter,
                QRectF(summary_rect.x() + 42, text_y, summary_w - 78, 34),
                text,
                size=size,
                bold=bold,
                color=color,
            )
            text_y += 39

        for column_index in range(max_count):
            if column_index >= len(items):
                continue
            item = items[column_index]
            row = group_image_rows[column_index]
            correct = bool(row["top1_correct"])
            accent_color = get_accent_color(correct)

            qx = margin + summary_w + summary_gap + column_index * (query_w + query_gap)
            query_rect = QRectF(qx, y, query_w, row_h)
            draw_text(
                painter,
                QRectF(query_rect.x(), query_rect.y() - 36, query_rect.width(), 30),
                f"Q{column_index + 1}",
                size=24,
                bold=True,
                color="#111827",
                flags=Qt.AlignCenter,
            )
            draw_rounded_rect(
                painter,
                QRectF(query_rect.x(), query_rect.y(), query_w, thumb),
                fill="#f3f4f6",
                stroke=accent_color,
                stroke_width=4.0,
                radius=8.0,
            )
            qimage = pil_to_qimage(load_display_image(item.image_path))
            painter.drawImage(
                QRectF(query_rect.x() + 4, query_rect.y() + 4, query_w - 8, thumb - 8),
                qimage,
            )
            draw_text(
                painter,
                QRectF(query_rect.x(), query_rect.y() + thumb + 12, query_w, 30),
                f"GT {compact_instance_name(item.instance_name)}",
                size=21,
                color="#111827",
                flags=Qt.AlignCenter,
            )
            draw_text(
                painter,
                QRectF(query_rect.x(), query_rect.y() + thumb + 42, query_w, 30),
                f"Top-1 {compact_instance_name(row['top1_instance'])}",
                size=20,
                color="#374151",
                flags=Qt.AlignCenter,
            )

    painter.end()
    save_qimage(image, output_path)


def make_thumbnail(path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    return ImageOps.fit(image, size)


def save_nearest_match_montage(
    query_items: list[QueryItem],
    image_rows: list[dict[str, object]],
    output_path: Path,
    thumb_size: int = 180,
) -> None:
    font = ImageFont.load_default()
    text_height = 65
    row_height = thumb_size + text_height
    canvas = Image.new(
        "RGB",
        (thumb_size * 2, row_height * len(query_items)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for row_index, (item, result) in enumerate(zip(query_items, image_rows)):
        y = row_index * row_height
        query_thumb = make_thumbnail(item.image_path, (thumb_size, thumb_size))
        nearest_path = Path(str(result["nearest_gallery_path"]))
        gallery_thumb = make_thumbnail(nearest_path, (thumb_size, thumb_size))
        canvas.paste(query_thumb, (0, y))
        canvas.paste(gallery_thumb, (thumb_size, y))

        correct = bool(result["top1_correct"])
        text = (
            f"G{item.group_id} query GT={item.instance_name} | "
            f"nearest={result['nearest_gallery_instance']} "
            f"score={float(result['nearest_gallery_score']):.3f} | "
            f"prototype top1={result['top1_instance']} "
            f"correct={correct}"
        )
        draw.text((4, y + thumb_size + 3), text, fill="black", font=font)
        draw.text((4, y + thumb_size + 20), "QUERY", fill="black", font=font)
        draw.text((thumb_size + 4, y + thumb_size + 20), "NEAREST GALLERY", fill="black", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)


def save_pca_plot(
    query_embeddings: np.ndarray,
    query_items: list[QueryItem],
    output_path: Path,
) -> None:
    if len(query_embeddings) < 2:
        return
    coordinates = PCA(n_components=2).fit_transform(query_embeddings)
    instance_names = sorted({item.instance_name for item in query_items})
    markers = ["o", "s", "^", "D", "P"]

    figure, axis = plt.subplots(figsize=(10, 7))
    for instance_name in instance_names:
        indices = [
            index
            for index, item in enumerate(query_items)
            if item.instance_name == instance_name
        ]
        axis.scatter(
            coordinates[indices, 0],
            coordinates[indices, 1],
            label=instance_name,
            s=75,
        )

    for index, item in enumerate(query_items):
        axis.annotate(
            f"G{item.group_id}-#{index + 1}",
            (coordinates[index, 0], coordinates[index, 1]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    axis.set_title("PCA of sampled query embeddings")
    axis.set_xlabel("Principal component 1")
    axis.set_ylabel("Principal component 2")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def save_similarity_distribution(
    pair_rows: list[dict[str, object]],
    threshold: float,
    output_path: Path,
) -> None:
    same_scores = [
        float(row["cosine_similarity"])
        for row in pair_rows
        if bool(row["gt_same"])
    ]
    diff_scores = [
        float(row["cosine_similarity"])
        for row in pair_rows
        if not bool(row["gt_same"])
    ]

    figure, axis = plt.subplots(figsize=(9, 6))
    bins = np.linspace(-1.0, 1.0, 30)
    if same_scores:
        axis.hist(same_scores, bins=bins, alpha=0.6, label="Same-instance pairs")
    if diff_scores:
        axis.hist(diff_scores, bins=bins, alpha=0.6, label="Different-instance pairs")
    axis.axvline(threshold, linestyle="--", linewidth=2, label=f"Threshold {threshold:.3f}")
    axis.set_title("Pairwise cosine similarity in the five sampled groups")
    axis.set_xlabel("Cosine similarity")
    axis.set_ylabel("Pair count")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample and evaluate five spur-gear ReID groups."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared ReID dataset containing train/ and val/.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained best.pt checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for PNG, CSV, and JSON results.",
    )
    parser.add_argument(
        "--query-split",
        choices=["train", "val"],
        default="val",
        help="Split used to sample the five query groups. Default: val",
    )
    parser.add_argument(
        "--gallery-split",
        choices=["train", "val"],
        default="train",
        help="Split used to build gallery prototypes. Default: train",
    )
    parser.add_argument(
        "--gear-prefix",
        default="spur_gear_",
        help="Instance-folder prefix. Default: spur_gear_",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=3,
        help=("Minimum images for SAME groups 1, 4, and 5. "
              "Groups 2 and 3 always use 5. Default: 3"),
    )
    parser.add_argument(
        "--max-group-size",
        type=int,
        default=5,
        help=("Maximum images for SAME groups 1, 4, and 5. "
              "Groups 2 and 3 always use 5. Default: 5"),
    )
    parser.add_argument(
        "--gallery-images-per-instance",
        type=int,
        default=20,
        help="Maximum train gallery images per instance; 0 means all. Default: 20",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of prototype candidates saved per image. Default: 3",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override SAME/DIFFERENT cosine threshold.",
    )
    parser.add_argument(
        "--uncertainty-margin",
        type=float,
        default=0.05,
        help="Pairs within +/- this margin of threshold are uncertain. Default: 0.05",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding inference batch size. Default: 64",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers. Use 0 if multiprocessing hangs. Default: 4",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Inference device. Default: auto",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed. Default: 42",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output directory if it already exists.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.min_group_size < 2:
        raise ValueError("--min-group-size must be at least 2.")
    if args.max_group_size < args.min_group_size:
        raise ValueError("--max-group-size must be >= --min-group-size.")
    if args.max_group_size > 5:
        raise ValueError("This requested demo limits each group to at most 5 images.")
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    data_root = args.data.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    query_root = data_root / args.query_split
    gallery_root = data_root / args.gallery_split

    if not query_root.is_dir():
        raise FileNotFoundError(f"Missing query split: {query_root}")
    if not gallery_root.is_dir():
        raise FileNotFoundError(f"Missing gallery split: {gallery_root}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output exists: {output_root}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    ensure_qt_application()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    checkpoint = load_checkpoint(checkpoint_path)
    class_to_idx = checkpoint.get("class_to_idx")
    config = checkpoint.get("config", {})
    checkpoint_metrics = checkpoint.get("metrics", {})

    if not isinstance(class_to_idx, dict) or not class_to_idx:
        raise RuntimeError("Checkpoint does not contain a valid class_to_idx mapping.")

    embedding_dim = int(config.get("embedding_dim", 256))
    image_size = int(config.get("image_size", 224))
    dropout = float(config.get("dropout", 0.0))

    threshold_source = "command line"
    if args.threshold is not None:
        threshold = float(args.threshold)
    else:
        threshold_value = checkpoint_metrics.get("val_best_threshold")
        if threshold_value is None:
            raise RuntimeError(
                "Checkpoint does not contain val_best_threshold. "
                "Pass --threshold explicitly."
            )
        threshold = float(threshold_value)
        threshold_source = "best checkpoint validation metrics"

    model = ResNet18ReID(
        num_instances=len(class_to_idx),
        embedding_dim=embedding_dim,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    transform = build_transform(image_size)

    groups = build_five_groups(
        query_root=query_root,
        gear_prefix=args.gear_prefix,
        min_group_size=args.min_group_size,
        max_group_size=args.max_group_size,
        seed=args.seed,
    )
    for group_index, group in enumerate(groups, start=1):
        counts = Counter(item.instance_name for item in group)
        print(
            f"[GROUP PLAN] G{group_index}: images={len(group)}, "
            f"instances={len(counts)}, distribution={dict(counts)}"
        )

    query_items = [item for group in groups for item in group]

    gallery_items = build_gallery(
        gallery_root=gallery_root,
        gear_prefix=args.gear_prefix,
        max_images_per_instance=args.gallery_images_per_instance,
        seed=args.seed,
    )

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Checkpoint: {checkpoint_path}")
    print(f"[INFO] Best checkpoint R@1: {checkpoint.get('best_metric', 'NA')}")
    print(
        f"[INFO] Threshold: {threshold:.4f} "
        f"(from {threshold_source})"
    )
    print(
        f"[INFO] Query images: {len(query_items)} in five groups; "
        f"gallery images: {len(gallery_items)}"
    )

    query_embeddings = extract_embeddings(
        model=model,
        paths=[item.image_path for item in query_items],
        transform=transform,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        description="Query embeddings",
    )
    gallery_embeddings = extract_embeddings(
        model=model,
        paths=[item.image_path for item in gallery_items],
        transform=transform,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        description="Gallery embeddings",
    )

    prototype_names, prototypes = make_prototypes(
        gallery_items,
        gallery_embeddings,
    )
    top_k = min(args.top_k, len(prototype_names))
    prototype_scores = query_embeddings @ prototypes.T
    gallery_scores = query_embeddings @ gallery_embeddings.T

    image_rows: list[dict[str, object]] = []
    for query_index, item in enumerate(query_items):
        order = np.argsort(-prototype_scores[query_index])[:top_k]
        nearest_gallery_index = int(np.argmax(gallery_scores[query_index]))
        nearest_gallery = gallery_items[nearest_gallery_index]

        top1_index = int(order[0])
        top1_name = prototype_names[top1_index]
        top1_score = float(prototype_scores[query_index, top1_index])
        top2_score = (
            float(prototype_scores[query_index, int(order[1])])
            if len(order) >= 2
            else float("nan")
        )

        row: dict[str, object] = {
            "query_index": query_index,
            "group_id": item.group_id,
            "group_kind": item.group_kind,
            "query_path": str(item.image_path),
            "gt_instance": item.instance_name,
            "top1_instance": top1_name,
            "top1_score": top1_score,
            "top1_correct": top1_name == item.instance_name,
            "top1_top2_margin": (
                top1_score - top2_score if math.isfinite(top2_score) else float("nan")
            ),
            "nearest_gallery_instance": nearest_gallery.instance_name,
            "nearest_gallery_score": float(gallery_scores[query_index, nearest_gallery_index]),
            "nearest_gallery_path": str(nearest_gallery.image_path),
        }
        for rank, prototype_index in enumerate(order, start=1):
            row[f"top{rank}_candidate"] = prototype_names[int(prototype_index)]
            row[f"top{rank}_candidate_score"] = float(
                prototype_scores[query_index, int(prototype_index)]
            )
        image_rows.append(row)

    pair_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    query_offset = 0

    for group_id, items in enumerate(groups, start=1):
        count = len(items)
        group_embeddings = query_embeddings[query_offset:query_offset + count]
        group_image_rows = image_rows[query_offset:query_offset + count]
        similarities = group_embeddings @ group_embeddings.T
        gt_labels = [item.instance_name for item in items]
        metrics = pair_metrics(similarities, gt_labels, threshold)
        clusters = cluster_group(similarities, threshold)

        gt_label_to_int = {
            name: index for index, name in enumerate(sorted(set(gt_labels)))
        }
        gt_cluster_labels = np.array(
            [gt_label_to_int[name] for name in gt_labels],
            dtype=np.int64,
        )
        ari = adjusted_rand_score(gt_cluster_labels, clusters)

        uncertain_pairs = 0
        for i in range(count):
            for j in range(i + 1, count):
                score = float(similarities[i, j])
                gt_same = gt_labels[i] == gt_labels[j]
                pred_same = score >= threshold
                uncertain = abs(score - threshold) <= args.uncertainty_margin
                uncertain_pairs += int(uncertain)
                pair_rows.append(
                    {
                        "group_id": group_id,
                        "image_i": i + 1,
                        "image_j": j + 1,
                        "path_i": str(items[i].image_path),
                        "path_j": str(items[j].image_path),
                        "gt_id_i": gt_labels[i],
                        "gt_id_j": gt_labels[j],
                        "gt_same": gt_same,
                        "cosine_similarity": score,
                        "threshold": threshold,
                        "threshold_margin": score - threshold,
                        "pred_same": pred_same,
                        "correct": gt_same == pred_same,
                        "uncertain": uncertain,
                    }
                )

        gt_cluster_count = len(set(gt_labels))
        pred_cluster_count = len(set(int(value) for value in clusters))
        gt_all_same = gt_cluster_count == 1
        pred_all_same = pred_cluster_count == 1
        group_decision_correct = gt_all_same == pred_all_same
        top1_accuracy = float(
            np.mean([bool(row["top1_correct"]) for row in group_image_rows])
        )
        margins = [
            float(row["top1_top2_margin"])
            for row in group_image_rows
            if math.isfinite(float(row["top1_top2_margin"]))
        ]

        row = {
            "group_id": group_id,
            "group_kind": items[0].group_kind,
            "group_size": count,
            "gt_instance_counts": json.dumps(
                dict(Counter(gt_labels)), ensure_ascii=False
            ),
            "gt_cluster_count": gt_cluster_count,
            "pred_cluster_count": pred_cluster_count,
            "gt_all_same": gt_all_same,
            "pred_all_same": pred_all_same,
            "group_decision_correct": group_decision_correct,
            "adjusted_rand_index": float(ari),
            "pair_count": metrics["pair_count"],
            "pair_accuracy": metrics["accuracy"],
            "pair_precision": metrics["precision"],
            "pair_recall": metrics["recall"],
            "pair_specificity": metrics["specificity"],
            "pair_f1": metrics["f1"],
            "tp": metrics["tp"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "same_mean": metrics["same_mean"],
            "same_min": metrics["same_min"],
            "diff_mean": metrics["diff_mean"],
            "diff_max": metrics["diff_max"],
            "uncertain_pairs": uncertain_pairs,
            "image_top1_accuracy": top1_accuracy,
            "mean_top1_margin": float(np.mean(margins)) if margins else float("nan"),
            "threshold": threshold,
        }
        group_rows.append(row)

        save_group_figure(
            group_id=group_id,
            items=items,
            similarities=similarities,
            threshold=threshold,
            predicted_clusters=clusters,
            image_rows=group_image_rows,
            group_row=row,
            output_path=output_root / f"group_{group_id:02d}.png",
        )

        print("\n" + "=" * 78)
        print(
            f"[GROUP {group_id}] GT={items[0].group_kind.upper()} | "
            f"GT IDs={dict(Counter(gt_labels))}"
        )
        print(
            f"  Predicted clusters={pred_cluster_count}; "
            f"group decision correct={group_decision_correct}; "
            f"ARI={ari:.3f}"
        )
        print(
            f"  Pair accuracy={fmt_float(float(metrics['accuracy']))}; "
            f"TP/TN/FP/FN={metrics['tp']}/{metrics['tn']}/{metrics['fp']}/{metrics['fn']}; "
            f"uncertain pairs={uncertain_pairs}"
        )
        print(
            f"  Image Top-1 gallery accuracy={top1_accuracy:.3f}; "
            f"same mean={fmt_float(float(metrics['same_mean']))}; "
            f"different mean={fmt_float(float(metrics['diff_mean']))}"
        )
        for local_index, result in enumerate(group_image_rows, start=1):
            candidates = []
            for rank in range(1, top_k + 1):
                candidates.append(
                    f"{result[f'top{rank}_candidate']}="
                    f"{float(result[f'top{rank}_candidate_score']):.3f}"
                )
            print(
                f"    #{local_index} GT={result['gt_instance']} | "
                f"Top-{top_k}: {', '.join(candidates)} | "
                f"correct={bool(result['top1_correct'])}"
            )

        query_offset += count

    save_overview(
        groups,
        group_rows,
        image_rows,
        output_root / "groups_overview.png",
    )
    save_nearest_match_montage(
        query_items,
        image_rows,
        output_root / "nearest_matches.png",
    )
    save_pca_plot(
        query_embeddings,
        query_items,
        output_root / "embedding_pca.png",
    )
    save_similarity_distribution(
        pair_rows,
        threshold,
        output_root / "similarity_distribution.png",
    )

    write_csv(output_root / "group_results.csv", group_rows)
    write_csv(output_root / "image_results.csv", image_rows)
    write_csv(output_root / "pair_results.csv", pair_rows)

    overall_group_accuracy = float(
        np.mean([bool(row["group_decision_correct"]) for row in group_rows])
    )
    overall_pair_accuracy = float(
        np.mean([bool(row["correct"]) for row in pair_rows])
    )
    overall_image_accuracy = float(
        np.mean([bool(row["top1_correct"]) for row in image_rows])
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "data": str(data_root),
        "query_split": args.query_split,
        "gallery_split": args.gallery_split,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "seed": args.seed,
        "num_groups": len(groups),
        "num_query_images": len(query_items),
        "num_gallery_images": len(gallery_items),
        "num_gallery_instances": len(prototype_names),
        "overall_group_same_mixed_accuracy": overall_group_accuracy,
        "overall_pair_verification_accuracy": overall_pair_accuracy,
        "overall_image_top1_retrieval_accuracy": overall_image_accuracy,
        "groups": group_rows,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("[OVERALL]")
    print(f"  Group SAME/MIXED accuracy: {overall_group_accuracy:.3f}")
    print(f"  Pair verification accuracy: {overall_pair_accuracy:.3f}")
    print(f"  Image gallery Top-1 accuracy: {overall_image_accuracy:.3f}")
    print(f"  Results: {output_root}")
    print(f"  Overview: {output_root / 'groups_overview.png'}")
    print(f"  Nearest matches: {output_root / 'nearest_matches.png'}")
    print(f"  Per-pair CSV: {output_root / 'pair_results.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[STOPPED] Interrupted by user.", file=sys.stderr)
        sys.exit(130)
