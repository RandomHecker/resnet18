"""
Train a ResNet18 instance-ReID model with classification and triplet losses.

This version supports micro-epochs and comprehensive paper-style evaluation.
It records optimization, auxiliary classification, category-filtered retrieval,
and binary same/different verification metrics after every logged epoch.

Important evaluation design
---------------------------
- Retrieval is leave-one-out and restricted to the same YOLO category.
- Verification pairs are fixed for the entire run.
- Verification pairs are stratified into a calibration subset, used only to
  choose the decision threshold, and an evaluation subset, used to report
  accuracy, precision, recall, F1, FMR, FNMR, AUC, EER, and related metrics.
  This avoids selecting and evaluating the threshold on exactly the same pairs.

Main outputs
------------
- best.pt / last.pt
- metrics.csv: one row per logged epoch
- category_metrics.csv: one row per epoch and YOLO category
- best_metrics.json and best_metrics.csv
- best_verification_pairs.csv and best_retrieval_queries.csv
- best_val_embeddings.npz
- important training curves and detailed diagnostic plots
- best-checkpoint ROC, PR, CMC, score-distribution, confusion-matrix, and
  per-category plots

Example
-------
python train_resnet_reid.py \
  --data /home/hsuanhao/dataset/Webcam/ReIDDataset_80_20 \
  --output /home/hsuanhao/runs/resnet18_reid_metrics \
  --batch-size 64 \
  --samples-per-instance 4 \
  --epochs 150 \
  --epoch-divisions 8 \
  --patience 10 \
  --device cuda \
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
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import BatchSampler, DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

METRIC_FIELDS = [
    # Progress and optimization
    "epoch",
    "equivalent_full_epoch",
    "batches_this_epoch",
    "optimizer_steps",
    "epoch_seconds",
    "train_seconds",
    "val_seconds",
    "learning_rate",
    "train_images_per_second",
    "val_images_per_second",
    "cuda_max_memory_allocated_mb",
    "cuda_max_memory_reserved_mb",
    "train_grad_norm_mean",
    "train_grad_norm_max",
    # Training losses
    "train_total_loss",
    "train_ce_loss",
    "train_triplet_loss",
    "train_cls_accuracy",
    "train_triplet_active_fraction",
    # Validation losses
    "val_total_loss",
    "val_ce_loss",
    "val_triplet_loss",
    "val_triplet_active_fraction",
    # Auxiliary closed-set classification head
    "val_cls_accuracy",
    "val_cls_top5_accuracy",
    "val_cls_balanced_accuracy",
    "val_cls_macro_precision",
    "val_cls_macro_recall",
    "val_cls_macro_f1",
    "val_cls_weighted_f1",
    "val_cls_mean_confidence",
    "val_cls_ece",
    # Category-filtered instance retrieval
    "val_retrieval_r1",
    "val_retrieval_r5",
    "val_retrieval_r10",
    "val_retrieval_map",
    "val_retrieval_mrr",
    "val_retrieval_minp",
    "val_retrieval_mean_rank",
    "val_retrieval_median_rank",
    "val_retrieval_queries",
    "val_retrieval_r1_ci_low",
    "val_retrieval_r1_ci_high",
    "val_retrieval_category_macro_r1",
    "val_retrieval_category_min_r1",
    # Same/different verification protocol
    "val_verification_calibration_pairs",
    "val_verification_eval_pairs",
    "val_verification_positive_pairs",
    "val_verification_negative_pairs",
    "val_verification_threshold",
    "val_verification_calibration_balanced_accuracy",
    "val_verification_accuracy",
    "val_verification_accuracy_ci_low",
    "val_verification_accuracy_ci_high",
    "val_verification_balanced_accuracy",
    "val_verification_precision",
    "val_verification_recall",
    "val_verification_specificity",
    "val_verification_npv",
    "val_verification_f1",
    "val_verification_f2",
    "val_verification_mcc",
    "val_verification_kappa",
    "val_verification_roc_auc",
    "val_verification_pr_auc",
    "val_verification_fmr",
    "val_verification_fmr_ci_low",
    "val_verification_fmr_ci_high",
    "val_verification_fnmr",
    "val_verification_fnmr_ci_low",
    "val_verification_fnmr_ci_high",
    "val_verification_eer",
    "val_verification_eer_threshold",
    "val_verification_tpr_at_fpr_1pct",
    "val_verification_tpr_at_fpr_0_1pct",
    "val_verification_fpr_at_tpr_95pct",
    "val_same_cosine_mean",
    "val_same_cosine_std",
    "val_diff_cosine_mean",
    "val_diff_cosine_std",
    "val_similarity_dprime",
    "val_verification_tp",
    "val_verification_fp",
    "val_verification_tn",
    "val_verification_fn",
    # Model selection
    "selection_metric",
    "is_best",
    "epochs_without_improvement",
]

CATEGORY_METRIC_FIELDS = [
    "epoch",
    "equivalent_full_epoch",
    "category_id",
    "category_name",
    "queries",
    "r1",
    "r5",
    "r10",
    "map",
    "mrr",
    "minp",
    "mean_rank",
    "median_rank",
]


@dataclass
class EpochLossStats:
    total_loss: float
    ce_loss: float
    triplet_loss: float
    cls_accuracy: float
    triplet_active_fraction: float
    grad_norm_mean: float
    grad_norm_max: float
    sample_count: int


@dataclass
class ValidationOutputs:
    ce_loss: float
    cls_accuracy: float
    embeddings: torch.Tensor
    logits: torch.Tensor
    labels: torch.Tensor
    category_ids: torch.Tensor
    paths: list[str]
    sample_count: int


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


def infer_category(instance_name: str) -> str:
    head, separator, tail = instance_name.rpartition("_")
    if separator and tail.isdigit() and head:
        return head
    return instance_name


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_micro_epoch_batch_schedule(
    full_batches_per_epoch: int,
    requested_divisions: int,
) -> list[int]:
    """
    Split one traditional epoch into the closest possible integer-batch parts.

    The parts always sum exactly to full_batches_per_epoch. If the requested
    number of divisions is larger than the number of batches, the smallest
    possible micro-epoch is one batch, so the effective number of divisions is
    capped at full_batches_per_epoch.
    """
    if full_batches_per_epoch < 1:
        raise ValueError("full_batches_per_epoch must be at least 1.")
    if requested_divisions < 1:
        raise ValueError("--epoch-divisions must be at least 1.")

    effective_divisions = min(
        requested_divisions,
        full_batches_per_epoch,
    )
    base, remainder = divmod(
        full_batches_per_epoch,
        effective_divisions,
    )
    return [
        base + (1 if index < remainder else 0)
        for index in range(effective_divisions)
    ]


class InstanceFolderDataset(Dataset):
    def __init__(
        self,
        root: Path,
        class_to_idx: dict[str, int],
        category_to_idx: dict[str, int],
        transform,
    ) -> None:
        self.root = root
        self.class_to_idx = class_to_idx
        self.category_to_idx = category_to_idx
        self.transform = transform
        self.samples: list[tuple[Path, int, int]] = []
        self.labels: list[int] = []
        self.category_ids: list[int] = []

        for class_name, class_index in sorted(
            class_to_idx.items(), key=lambda item: item[1]
        ):
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing class folder in {root}: {class_name}"
                )

            image_paths = list_images(class_dir)
            if not image_paths:
                raise RuntimeError(f"Class folder is empty: {class_dir}")

            category_name = infer_category(class_name)
            category_index = category_to_idx[category_name]

            for image_path in image_paths:
                self.samples.append(
                    (image_path, class_index, category_index)
                )
                self.labels.append(class_index)
                self.category_ids.append(category_index)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label, category_id = self.samples[index]
        try:
            with Image.open(image_path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Cannot read image {image_path}: {exc}") from exc

        image = self.transform(image)
        return image, label, category_id, str(image_path)


class PKBatchSampler(BatchSampler):
    """
    Sample P instance classes and K images per instance in every batch.

    Images are sampled with replacement only when an instance has fewer than K
    images. Instance classes are sampled without replacement inside a batch.
    """

    def __init__(
        self,
        labels: list[int],
        batch_size: int,
        samples_per_instance: int,
        seed: int,
        batches_per_epoch: int | None = None,
    ) -> None:
        if batch_size < 2:
            raise ValueError("batch_size must be at least 2.")
        if samples_per_instance < 2:
            raise ValueError("samples_per_instance must be at least 2.")
        if batch_size % samples_per_instance != 0:
            raise ValueError(
                "batch_size must be divisible by samples_per_instance."
            )

        self.labels = np.asarray(labels, dtype=np.int64)
        self.batch_size = batch_size
        self.samples_per_instance = samples_per_instance
        self.instances_per_batch = batch_size // samples_per_instance
        self.seed = seed
        self.epoch = 0

        self.class_to_indices: dict[int, np.ndarray] = {}
        for class_id in np.unique(self.labels):
            self.class_to_indices[int(class_id)] = np.flatnonzero(
                self.labels == class_id
            )

        self.class_ids = np.array(
            sorted(self.class_to_indices), dtype=np.int64
        )
        if len(self.class_ids) < self.instances_per_batch:
            raise ValueError(
                f"Need at least {self.instances_per_batch} instance classes "
                f"for batch_size={batch_size} and "
                f"samples_per_instance={samples_per_instance}, but found "
                f"only {len(self.class_ids)}. Reduce batch size or increase "
                "samples_per_instance."
            )

        if batches_per_epoch is None:
            batches_per_epoch = max(
                1, math.ceil(len(labels) / batch_size)
            )
        self.batches_per_epoch = batches_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)

        for _ in range(self.batches_per_epoch):
            selected_classes = rng.choice(
                self.class_ids,
                size=self.instances_per_batch,
                replace=False,
            )
            batch: list[int] = []

            for class_id in selected_classes:
                indices = self.class_to_indices[int(class_id)]
                replace = len(indices) < self.samples_per_instance
                selected_indices = rng.choice(
                    indices,
                    size=self.samples_per_instance,
                    replace=replace,
                )
                batch.extend(int(index) for index in selected_indices)

            rng.shuffle(batch)
            yield batch


class ResNet18ReID(nn.Module):
    def __init__(
        self,
        num_instances: int,
        embedding_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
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


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, float, int]:
    """Cosine-distance batch-hard triplet loss."""
    similarity = embeddings @ embeddings.T
    distance = 1.0 - similarity

    labels_equal = labels[:, None].eq(labels[None, :])
    eye = torch.eye(
        labels.shape[0],
        dtype=torch.bool,
        device=labels.device,
    )
    positive_mask = labels_equal & ~eye
    negative_mask = ~labels_equal

    valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return embeddings.sum() * 0.0, 0.0, 0

    hardest_positive = distance.masked_fill(
        ~positive_mask, float("-inf")
    ).max(dim=1).values
    hardest_negative = distance.masked_fill(
        ~negative_mask, float("inf")
    ).min(dim=1).values

    losses = F.relu(hardest_positive - hardest_negative + margin)
    valid_losses = losses[valid]
    active_fraction = float(
        (valid_losses > 0).float().mean().detach().cpu().item()
    )
    return valid_losses.mean(), active_fraction, valid_count


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )
    return nullcontext()


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def build_transforms(image_size: int):
    normalization = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    train_transform = transforms.Compose(
        [
            SquarePad(),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10,
                fill=(114, 114, 114),
            ),
            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.15,
                hue=0.03,
            ),
            transforms.ToTensor(),
            normalization,
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.10),
                ratio=(0.5, 2.0),
                value="random",
            ),
        ]
    )

    val_transform = transforms.Compose(
        [
            SquarePad(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalization,
        ]
    )
    return train_transform, val_transform


def _gradient_global_norm(parameters) -> torch.Tensor:
    norms = [
        parameter.grad.detach().norm(2)
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.norm(torch.stack(norms), 2)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce_loss_fn: nn.Module,
    scaler,
    device: torch.device,
    use_amp: bool,
    triplet_weight: float,
    triplet_margin: float,
    gradient_clip: float,
    epoch: int,
    epochs: int,
) -> EpochLossStats:
    model.train()

    total_loss_sum = 0.0
    ce_loss_sum = 0.0
    triplet_loss_sum = 0.0
    correct = 0
    sample_count = 0
    active_fraction_weighted = 0.0
    valid_anchor_count = 0
    batch_count = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0

    progress = tqdm(
        loader,
        desc=f"Train {epoch:03d}/{epochs:03d}",
        dynamic_ncols=True,
    )

    for images, labels, _, _ in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, use_amp):
            embeddings, logits = model(images)
            ce_loss = ce_loss_fn(logits, labels)
            triplet_loss, active_fraction, valid_count = (
                batch_hard_triplet_loss(
                    embeddings,
                    labels,
                    margin=triplet_margin,
                )
            )
            total_loss = ce_loss + triplet_weight * triplet_loss

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        if gradient_clip > 0:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
            )
        else:
            grad_norm_tensor = _gradient_global_norm(model.parameters())
        grad_norm = float(grad_norm_tensor.detach().cpu().item())
        grad_norm_sum += grad_norm
        grad_norm_max = max(grad_norm_max, grad_norm)

        scaler.step(optimizer)
        scaler.update()

        current_batch_size = labels.shape[0]
        total_loss_sum += float(total_loss.detach().cpu().item())
        ce_loss_sum += float(ce_loss.detach().cpu().item())
        triplet_loss_sum += float(triplet_loss.detach().cpu().item())
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        sample_count += current_batch_size
        active_fraction_weighted += active_fraction * valid_count
        valid_anchor_count += valid_count
        batch_count += 1

        progress.set_postfix(
            loss=f"{total_loss_sum / batch_count:.4f}",
            ce=f"{ce_loss_sum / batch_count:.4f}",
            tri=f"{triplet_loss_sum / batch_count:.4f}",
            acc=f"{correct / max(1, sample_count):.3f}",
            grad=f"{grad_norm_sum / batch_count:.2f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    return EpochLossStats(
        total_loss=total_loss_sum / max(1, batch_count),
        ce_loss=ce_loss_sum / max(1, batch_count),
        triplet_loss=triplet_loss_sum / max(1, batch_count),
        cls_accuracy=correct / max(1, sample_count),
        triplet_active_fraction=(
            active_fraction_weighted / max(1, valid_anchor_count)
        ),
        grad_norm_mean=grad_norm_sum / max(1, batch_count),
        grad_norm_max=grad_norm_max,
        sample_count=sample_count,
    )


@torch.inference_mode()
def collect_validation_outputs(
    model: nn.Module,
    loader: DataLoader,
    ce_loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    epochs: int,
) -> ValidationOutputs:
    model.eval()

    ce_loss_sum = 0.0
    correct = 0
    sample_count = 0
    embedding_chunks: list[torch.Tensor] = []
    logit_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    category_chunks: list[torch.Tensor] = []
    paths: list[str] = []

    progress = tqdm(
        loader,
        desc=f"Val   {epoch:03d}/{epochs:03d}",
        dynamic_ncols=True,
    )

    for images, labels, category_ids, batch_paths in progress:
        images = images.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)

        with autocast_context(device, use_amp):
            embeddings, logits = model(images)
            ce_loss = ce_loss_fn(logits, labels_device)

        current_batch_size = labels.shape[0]
        ce_loss_sum += float(ce_loss.detach().cpu().item()) * current_batch_size
        correct += int(
            (logits.argmax(dim=1) == labels_device).sum().item()
        )
        sample_count += current_batch_size

        embedding_chunks.append(embeddings.float().cpu())
        logit_chunks.append(logits.float().cpu())
        label_chunks.append(labels.long().cpu())
        category_chunks.append(category_ids.long().cpu())
        paths.extend(str(path) for path in batch_paths)

        progress.set_postfix(
            ce=f"{ce_loss_sum / max(1, sample_count):.4f}",
            acc=f"{correct / max(1, sample_count):.3f}",
        )

    return ValidationOutputs(
        ce_loss=ce_loss_sum / max(1, sample_count),
        cls_accuracy=correct / max(1, sample_count),
        embeddings=torch.cat(embedding_chunks, dim=0),
        logits=torch.cat(logit_chunks, dim=0),
        labels=torch.cat(label_chunks, dim=0),
        category_ids=torch.cat(category_chunks, dim=0),
        paths=paths,
        sample_count=sample_count,
    )


def estimate_validation_triplet(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    samples_per_instance: int,
    margin: float,
    seed: int,
    epoch: int,
) -> tuple[float, float]:
    sampler = PKBatchSampler(
        labels=labels.tolist(),
        batch_size=batch_size,
        samples_per_instance=samples_per_instance,
        seed=seed + 100000,
        batches_per_epoch=max(1, math.ceil(len(labels) / batch_size)),
    )
    sampler.set_epoch(epoch)

    triplet_sum = 0.0
    batch_count = 0
    active_weighted = 0.0
    valid_count_total = 0

    for indices in sampler:
        index_tensor = torch.tensor(indices, dtype=torch.long)
        batch_embeddings = embeddings[index_tensor]
        batch_labels = labels[index_tensor]
        loss, active_fraction, valid_count = batch_hard_triplet_loss(
            batch_embeddings,
            batch_labels,
            margin=margin,
        )
        triplet_sum += float(loss.item())
        active_weighted += active_fraction * valid_count
        valid_count_total += valid_count
        batch_count += 1

    return (
        triplet_sum / max(1, batch_count),
        active_weighted / max(1, valid_count_total),
    )


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def category_filtered_retrieval_metrics(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    category_ids: torch.Tensor,
    category_idx_to_name: dict[int, str],
    cmc_max_rank: int,
) -> tuple[dict[str, float], list[dict[str, object]], list[dict[str, object]], np.ndarray]:
    """Leave-one-out category-filtered retrieval metrics.

    For each validation image, all other validation images in the same YOLO
    category form the gallery. A query is valid only when at least one positive
    image exists and the category contains at least two different instances.
    """
    embeddings = F.normalize(embeddings.float(), p=2, dim=1)
    labels_np = labels.long().numpy()
    categories_np = category_ids.long().numpy()
    sample_count = len(labels_np)

    query_rows: list[dict[str, object]] = []
    category_query_rows: dict[int, list[dict[str, object]]] = defaultdict(list)
    first_ranks: list[int] = []

    for query_index in range(sample_count):
        same_category = categories_np == categories_np[query_index]
        same_category[query_index] = False
        candidate_indices = np.flatnonzero(same_category)
        if candidate_indices.size == 0:
            continue

        candidate_labels = labels_np[candidate_indices]
        positive_mask = candidate_labels == labels_np[query_index]
        if not positive_mask.any():
            continue
        if np.unique(candidate_labels).size < 2:
            continue

        candidate_tensor = torch.from_numpy(candidate_indices).long()
        scores = (
            embeddings[query_index : query_index + 1]
            @ embeddings[candidate_tensor].T
        ).squeeze(0).numpy()
        order = np.argsort(-scores)
        ordered_indices = candidate_indices[order]
        ordered_labels = labels_np[ordered_indices]
        ordered_scores = scores[order]
        hits = ordered_labels == labels_np[query_index]
        positive_positions = np.flatnonzero(hits) + 1

        first_rank = int(positive_positions[0])
        average_precision = float(
            np.mean(
                np.arange(1, len(positive_positions) + 1)
                / positive_positions
            )
        )
        inverse_negative_penalty = float(
            len(positive_positions) / positive_positions[-1]
        )
        reciprocal_rank = 1.0 / first_rank

        row = {
            "query_index": query_index,
            "category_id": int(categories_np[query_index]),
            "label": int(labels_np[query_index]),
            "candidate_count": int(candidate_indices.size),
            "positive_count": int(len(positive_positions)),
            "first_positive_rank": first_rank,
            "r1": int(first_rank <= 1),
            "r5": int(first_rank <= 5),
            "r10": int(first_rank <= 10),
            "average_precision": average_precision,
            "reciprocal_rank": reciprocal_rank,
            "inp": inverse_negative_penalty,
            "top1_index": int(ordered_indices[0]),
            "top1_label": int(ordered_labels[0]),
            "top1_score": float(ordered_scores[0]),
        }
        query_rows.append(row)
        category_query_rows[int(categories_np[query_index])].append(row)
        first_ranks.append(first_rank)

    if not query_rows:
        empty = {
            "r1": float("nan"),
            "r5": float("nan"),
            "r10": float("nan"),
            "map": float("nan"),
            "mrr": float("nan"),
            "minp": float("nan"),
            "mean_rank": float("nan"),
            "median_rank": float("nan"),
            "queries": 0,
            "r1_ci_low": float("nan"),
            "r1_ci_high": float("nan"),
            "category_macro_r1": float("nan"),
            "category_min_r1": float("nan"),
        }
        return empty, [], [], np.zeros(cmc_max_rank, dtype=np.float64)

    r1_hits = sum(int(row["r1"]) for row in query_rows)
    r1_ci_low, r1_ci_high = wilson_interval(r1_hits, len(query_rows))

    category_rows: list[dict[str, object]] = []
    for category_id, rows in sorted(category_query_rows.items()):
        ranks = np.asarray(
            [int(row["first_positive_rank"]) for row in rows],
            dtype=np.float64,
        )
        category_rows.append(
            {
                "category_id": category_id,
                "category_name": category_idx_to_name.get(
                    category_id, str(category_id)
                ),
                "queries": len(rows),
                "r1": float(np.mean([row["r1"] for row in rows])),
                "r5": float(np.mean([row["r5"] for row in rows])),
                "r10": float(np.mean([row["r10"] for row in rows])),
                "map": float(
                    np.mean([row["average_precision"] for row in rows])
                ),
                "mrr": float(
                    np.mean([row["reciprocal_rank"] for row in rows])
                ),
                "minp": float(np.mean([row["inp"] for row in rows])),
                "mean_rank": float(np.mean(ranks)),
                "median_rank": float(np.median(ranks)),
            }
        )

    first_ranks_array = np.asarray(first_ranks, dtype=np.int64)
    cmc = np.asarray(
        [
            float(np.mean(first_ranks_array <= rank))
            for rank in range(1, cmc_max_rank + 1)
        ],
        dtype=np.float64,
    )
    category_r1_values = [float(row["r1"]) for row in category_rows]

    overall = {
        "r1": float(np.mean([row["r1"] for row in query_rows])),
        "r5": float(np.mean([row["r5"] for row in query_rows])),
        "r10": float(np.mean([row["r10"] for row in query_rows])),
        "map": float(
            np.mean([row["average_precision"] for row in query_rows])
        ),
        "mrr": float(
            np.mean([row["reciprocal_rank"] for row in query_rows])
        ),
        "minp": float(np.mean([row["inp"] for row in query_rows])),
        "mean_rank": float(np.mean(first_ranks_array)),
        "median_rank": float(np.median(first_ranks_array)),
        "queries": len(query_rows),
        "r1_ci_low": r1_ci_low,
        "r1_ci_high": r1_ci_high,
        "category_macro_r1": float(np.mean(category_r1_values)),
        "category_min_r1": float(np.min(category_r1_values)),
    }
    return overall, category_rows, query_rows, cmc


def sample_verification_pairs(
    labels: list[int],
    category_ids: list[int],
    max_pairs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels_array = np.asarray(labels, dtype=np.int64)
    categories_array = np.asarray(category_ids, dtype=np.int64)
    rng = np.random.default_rng(seed)

    class_to_indices: dict[int, np.ndarray] = {}
    class_to_category: dict[int, int] = {}
    for class_id in np.unique(labels_array):
        indices = np.flatnonzero(labels_array == class_id)
        class_to_indices[int(class_id)] = indices
        class_to_category[int(class_id)] = int(categories_array[indices[0]])

    category_to_classes: dict[int, list[int]] = defaultdict(list)
    for class_id, category_id in class_to_category.items():
        category_to_classes[category_id].append(class_id)

    positive_classes = [
        class_id
        for class_id, indices in class_to_indices.items()
        if len(indices) >= 2
    ]
    negative_categories = [
        category_id
        for category_id, class_ids in category_to_classes.items()
        if len(class_ids) >= 2
    ]

    if not positive_classes:
        raise RuntimeError(
            "Validation needs at least one instance with two images."
        )
    if not negative_categories:
        raise RuntimeError(
            "Validation needs at least one category with two instances."
        )

    positive_target = max_pairs // 2
    negative_target = max_pairs - positive_target

    positive_pairs: set[tuple[int, int]] = set()
    max_attempts = max(1000, positive_target * 30)
    attempts = 0
    while len(positive_pairs) < positive_target and attempts < max_attempts:
        class_id = int(rng.choice(positive_classes))
        first, second = rng.choice(
            class_to_indices[class_id],
            size=2,
            replace=False,
        )
        pair = tuple(sorted((int(first), int(second))))
        positive_pairs.add(pair)
        attempts += 1

    negative_pairs: set[tuple[int, int]] = set()
    max_attempts = max(1000, negative_target * 30)
    attempts = 0
    while len(negative_pairs) < negative_target and attempts < max_attempts:
        category_id = int(rng.choice(negative_categories))
        first_class, second_class = rng.choice(
            category_to_classes[category_id],
            size=2,
            replace=False,
        )
        first = int(rng.choice(class_to_indices[int(first_class)]))
        second = int(rng.choice(class_to_indices[int(second_class)]))
        pair = tuple(sorted((first, second)))
        negative_pairs.add(pair)
        attempts += 1

    if not positive_pairs or not negative_pairs:
        raise RuntimeError("Could not create validation verification pairs.")

    all_pairs = list(positive_pairs) + list(negative_pairs)
    pair_targets = np.concatenate(
        [
            np.ones(len(positive_pairs), dtype=np.int64),
            np.zeros(len(negative_pairs), dtype=np.int64),
        ]
    )
    first_indices = np.asarray(
        [pair[0] for pair in all_pairs], dtype=np.int64
    )
    second_indices = np.asarray(
        [pair[1] for pair in all_pairs], dtype=np.int64
    )

    permutation = rng.permutation(len(pair_targets))
    return (
        first_indices[permutation],
        second_indices[permutation],
        pair_targets[permutation],
    )


def stratified_verification_split(
    targets: np.ndarray,
    calibration_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.1 <= calibration_ratio <= 0.9:
        raise ValueError(
            "--verification-calibration-ratio must be between 0.1 and 0.9."
        )
    rng = np.random.default_rng(seed)
    calibration_indices: list[int] = []
    evaluation_indices: list[int] = []

    for target in (0, 1):
        indices = np.flatnonzero(targets == target)
        if len(indices) < 2:
            raise RuntimeError(
                "Verification needs at least two pairs of each target class."
            )
        rng.shuffle(indices)
        calibration_count = int(round(len(indices) * calibration_ratio))
        calibration_count = min(max(1, calibration_count), len(indices) - 1)
        calibration_indices.extend(indices[:calibration_count].tolist())
        evaluation_indices.extend(indices[calibration_count:].tolist())

    calibration_indices = np.asarray(calibration_indices, dtype=np.int64)
    evaluation_indices = np.asarray(evaluation_indices, dtype=np.int64)
    rng.shuffle(calibration_indices)
    rng.shuffle(evaluation_indices)
    return calibration_indices, evaluation_indices


def _choose_balanced_accuracy_threshold(
    targets: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(targets, scores)
    balanced = (tpr + 1.0 - fpr) / 2.0
    finite = np.isfinite(thresholds)
    candidate_indices = np.flatnonzero(finite)
    if candidate_indices.size == 0:
        best_index = int(np.argmax(balanced))
    else:
        local_index = int(np.argmax(balanced[finite]))
        best_index = int(candidate_indices[local_index])
    return float(thresholds[best_index]), float(balanced[best_index])


def _tpr_at_fpr(
    fpr: np.ndarray,
    tpr: np.ndarray,
    target_fpr: float,
) -> float:
    valid = fpr <= target_fpr
    if not valid.any():
        return 0.0
    return float(np.max(tpr[valid]))


def _fpr_at_tpr(
    fpr: np.ndarray,
    tpr: np.ndarray,
    target_tpr: float,
) -> float:
    valid = tpr >= target_tpr
    if not valid.any():
        return 1.0
    return float(np.min(fpr[valid]))


def verification_metrics(
    embeddings: torch.Tensor,
    first_indices: np.ndarray,
    second_indices: np.ndarray,
    targets: np.ndarray,
    calibration_indices: np.ndarray,
    evaluation_indices: np.ndarray,
) -> dict[str, object]:
    embeddings = F.normalize(embeddings.float(), p=2, dim=1)
    first = torch.from_numpy(first_indices).long()
    second = torch.from_numpy(second_indices).long()
    scores = (
        embeddings[first] * embeddings[second]
    ).sum(dim=1).numpy()

    calibration_targets = targets[calibration_indices]
    calibration_scores = scores[calibration_indices]
    threshold, calibration_balanced_accuracy = (
        _choose_balanced_accuracy_threshold(
            calibration_targets,
            calibration_scores,
        )
    )

    eval_targets = targets[evaluation_indices]
    eval_scores = scores[evaluation_indices]
    eval_predictions = (eval_scores >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        eval_targets,
        eval_predictions,
        labels=[0, 1],
    ).ravel()

    accuracy = float(accuracy_score(eval_targets, eval_predictions))
    balanced = float(
        balanced_accuracy_score(eval_targets, eval_predictions)
    )
    precision = float(
        precision_score(eval_targets, eval_predictions, zero_division=0)
    )
    recall = float(
        recall_score(eval_targets, eval_predictions, zero_division=0)
    )
    specificity = float(tn / max(1, tn + fp))
    npv = float(tn / max(1, tn + fn))
    f1 = float(f1_score(eval_targets, eval_predictions, zero_division=0))
    f2 = float(
        fbeta_score(eval_targets, eval_predictions, beta=2, zero_division=0)
    )
    mcc = float(matthews_corrcoef(eval_targets, eval_predictions))
    kappa = float(cohen_kappa_score(eval_targets, eval_predictions))
    roc_auc = float(roc_auc_score(eval_targets, eval_scores))
    pr_auc = float(average_precision_score(eval_targets, eval_scores))
    fmr = float(fp / max(1, fp + tn))
    fnmr = float(fn / max(1, fn + tp))

    fpr, tpr, roc_thresholds = roc_curve(eval_targets, eval_scores)
    fnr = 1.0 - tpr
    eer_index = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_index] + fnr[eer_index]) / 2.0)
    eer_threshold = float(roc_thresholds[eer_index])
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
        eval_targets,
        eval_scores,
    )

    positive_scores = eval_scores[eval_targets == 1]
    negative_scores = eval_scores[eval_targets == 0]
    pooled_variance = 0.5 * (
        float(np.var(positive_scores)) + float(np.var(negative_scores))
    )
    dprime = (
        abs(float(np.mean(positive_scores)) - float(np.mean(negative_scores)))
        / math.sqrt(max(pooled_variance, 1e-12))
    )

    accuracy_ci_low, accuracy_ci_high = wilson_interval(
        int(tp + tn), int(tp + tn + fp + fn)
    )
    fmr_ci_low, fmr_ci_high = wilson_interval(int(fp), int(fp + tn))
    fnmr_ci_low, fnmr_ci_high = wilson_interval(int(fn), int(fn + tp))

    return {
        "calibration_pairs": int(len(calibration_indices)),
        "eval_pairs": int(len(evaluation_indices)),
        "positive_pairs": int(np.sum(eval_targets == 1)),
        "negative_pairs": int(np.sum(eval_targets == 0)),
        "threshold": threshold,
        "calibration_balanced_accuracy": calibration_balanced_accuracy,
        "accuracy": accuracy,
        "accuracy_ci_low": accuracy_ci_low,
        "accuracy_ci_high": accuracy_ci_high,
        "balanced_accuracy": balanced,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": npv,
        "f1": f1,
        "f2": f2,
        "mcc": mcc,
        "kappa": kappa,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fmr": fmr,
        "fmr_ci_low": fmr_ci_low,
        "fmr_ci_high": fmr_ci_high,
        "fnmr": fnmr,
        "fnmr_ci_low": fnmr_ci_low,
        "fnmr_ci_high": fnmr_ci_high,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "tpr_at_fpr_1pct": _tpr_at_fpr(fpr, tpr, 0.01),
        "tpr_at_fpr_0_1pct": _tpr_at_fpr(fpr, tpr, 0.001),
        "fpr_at_tpr_95pct": _fpr_at_tpr(fpr, tpr, 0.95),
        "same_mean": float(np.mean(positive_scores)),
        "same_std": float(np.std(positive_scores)),
        "diff_mean": float(np.mean(negative_scores)),
        "diff_std": float(np.std(negative_scores)),
        "dprime": float(dprime),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        # Raw data for best-checkpoint artifacts. These keys are not written
        # into metrics.csv.
        "all_scores": scores,
        "all_targets": targets,
        "evaluation_indices": evaluation_indices,
        "eval_scores": eval_scores,
        "eval_targets": eval_targets,
        "eval_predictions": eval_predictions,
        "roc_fpr": fpr,
        "roc_tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "pr_precision_curve": pr_precision,
        "pr_recall_curve": pr_recall,
        "pr_thresholds": pr_thresholds,
    }


def classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ece_bins: int,
) -> dict[str, object]:
    probabilities = torch.softmax(logits.float(), dim=1)
    predictions = probabilities.argmax(dim=1)
    labels_np = labels.numpy()
    predictions_np = predictions.numpy()
    class_count = logits.shape[1]
    topk = min(5, class_count)
    topk_predictions = probabilities.topk(k=topk, dim=1).indices
    top5_accuracy = float(
        topk_predictions.eq(labels[:, None]).any(dim=1).float().mean().item()
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels_np,
            predictions_np,
            average="macro",
            zero_division=0,
        )
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        labels_np,
        predictions_np,
        average="weighted",
        zero_division=0,
    )

    confidence, _ = probabilities.max(dim=1)
    correctness = predictions.eq(labels).float()
    bin_boundaries = torch.linspace(0.0, 1.0, ece_bins + 1)
    ece = torch.tensor(0.0)
    for bin_index in range(ece_bins):
        lower = bin_boundaries[bin_index]
        upper = bin_boundaries[bin_index + 1]
        if bin_index == 0:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            bin_accuracy = correctness[mask].mean()
            bin_confidence = confidence[mask].mean()
            ece += mask.float().mean() * torch.abs(
                bin_accuracy - bin_confidence
            )

    per_class_precision, per_class_recall, per_class_f1, support = (
        precision_recall_fscore_support(
            labels_np,
            predictions_np,
            labels=np.arange(class_count),
            average=None,
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy_score(labels_np, predictions_np)),
        "top5_accuracy": top5_accuracy,
        "balanced_accuracy": float(
            balanced_accuracy_score(labels_np, predictions_np)
        ),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "mean_confidence": float(confidence.mean().item()),
        "ece": float(ece.item()),
        "predictions": predictions_np,
        "confusion_matrix": confusion_matrix(
            labels_np,
            predictions_np,
            labels=np.arange(class_count),
        ),
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "per_class_support": support,
    }


def atomic_torch_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def append_metrics_csv(path: Path, row: dict[str, object]) -> None:
    file_exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({field: row[field] for field in METRIC_FIELDS})


def append_category_metrics_csv(
    path: Path,
    epoch: int,
    equivalent_full_epoch: float,
    category_rows: list[dict[str, object]],
) -> None:
    file_exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATEGORY_METRIC_FIELDS)
        if not file_exists:
            writer.writeheader()
        for category_row in category_rows:
            row = {
                "epoch": epoch,
                "equivalent_full_epoch": equivalent_full_epoch,
                **category_row,
            }
            writer.writerow(
                {field: row[field] for field in CATEGORY_METRIC_FIELDS}
            )


def plot_metric_group(
    history: list[dict[str, object]],
    series: list[tuple[str, str]],
    title: str,
    y_label: str,
    destination: Path,
    y_limits: tuple[float, float] | None = None,
    log_y: bool = False,
) -> None:
    if not history:
        return

    epochs = [float(row["equivalent_full_epoch"]) for row in history]
    plt.figure(figsize=(10, 6))
    for key, label in series:
        values = [float(row[key]) for row in history]
        plt.plot(epochs, values, marker="o", markersize=2.5, label=label)

    plt.title(title)
    plt.xlabel("Equivalent full epoch")
    plt.ylabel(y_label)
    if y_limits is not None:
        plt.ylim(*y_limits)
    if log_y:
        plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=170)
    plt.close()


def update_plots(history: list[dict[str, object]], output_dir: Path) -> None:
    # Primary figures: these best summarize model quality.
    plot_metric_group(
        history,
        [
            ("val_retrieval_r1", "R@1"),
            ("val_retrieval_r5", "R@5"),
            ("val_retrieval_r10", "R@10"),
            ("val_retrieval_map", "mAP"),
            ("val_retrieval_mrr", "MRR"),
        ],
        "Primary Category-Filtered Retrieval Metrics",
        "Score",
        output_dir / "primary_retrieval_metrics.png",
        y_limits=(0.0, 1.02),
    )
    plot_metric_group(
        history,
        [
            ("val_verification_accuracy", "Accuracy"),
            ("val_verification_balanced_accuracy", "Balanced accuracy"),
            ("val_verification_precision", "Precision"),
            ("val_verification_recall", "Recall / TPR"),
            ("val_verification_specificity", "Specificity / TNR"),
            ("val_verification_f1", "F1"),
        ],
        "Primary Same/Different Verification Metrics",
        "Score",
        output_dir / "primary_verification_metrics.png",
        y_limits=(0.0, 1.02),
    )
    plot_metric_group(
        history,
        [
            ("val_verification_fmr", "FMR / FPR"),
            ("val_verification_fnmr", "FNMR / FNR"),
            ("val_verification_eer", "EER"),
        ],
        "Verification Error Rates",
        "Error rate",
        output_dir / "verification_error_rates.png",
        y_limits=(0.0, 1.0),
    )
    plot_metric_group(
        history,
        [
            ("val_verification_roc_auc", "ROC-AUC"),
            ("val_verification_pr_auc", "PR-AUC / AP"),
        ],
        "Verification Area-Under-Curve Metrics",
        "AUC",
        output_dir / "verification_auc_metrics.png",
        y_limits=(0.0, 1.02),
    )

    # Training and optimization figures.
    plot_metric_group(
        history,
        [
            ("train_total_loss", "Train total"),
            ("val_total_loss", "Val total"),
        ],
        "Total Loss",
        "Loss",
        output_dir / "total_loss.png",
    )
    plot_metric_group(
        history,
        [
            ("train_ce_loss", "Train CE"),
            ("val_ce_loss", "Val CE"),
            ("train_triplet_loss", "Train triplet"),
            ("val_triplet_loss", "Val triplet"),
        ],
        "Loss Components",
        "Loss",
        output_dir / "loss_components.png",
    )
    plot_metric_group(
        history,
        [
            ("train_cls_accuracy", "Train top-1"),
            ("val_cls_accuracy", "Val top-1"),
            ("val_cls_top5_accuracy", "Val top-5"),
            ("val_cls_macro_f1", "Val macro F1"),
            ("val_cls_balanced_accuracy", "Val balanced accuracy"),
        ],
        "Auxiliary Classification-Head Metrics",
        "Score",
        output_dir / "auxiliary_classification_metrics.png",
        y_limits=(0.0, 1.02),
    )
    plot_metric_group(
        history,
        [
            ("val_same_cosine_mean", "Same-instance mean"),
            ("val_diff_cosine_mean", "Different-instance mean"),
            ("val_verification_threshold", "Decision threshold"),
        ],
        "Cosine Similarity and Verification Threshold",
        "Cosine similarity",
        output_dir / "similarity_statistics.png",
        y_limits=(-1.0, 1.0),
    )
    plot_metric_group(
        history,
        [
            ("val_similarity_dprime", "d-prime separation"),
            ("val_retrieval_minp", "mINP"),
        ],
        "Embedding Separation Diagnostics",
        "Value",
        output_dir / "embedding_diagnostics.png",
    )
    plot_metric_group(
        history,
        [
            ("train_triplet_active_fraction", "Train active triplets"),
            ("val_triplet_active_fraction", "Val active triplets"),
        ],
        "Triplet-Loss Activity",
        "Fraction",
        output_dir / "triplet_activity.png",
        y_limits=(0.0, 1.0),
    )
    plot_metric_group(
        history,
        [
            ("learning_rate", "Learning rate"),
        ],
        "Learning Rate",
        "Learning rate",
        output_dir / "learning_rate.png",
        log_y=True,
    )
    plot_metric_group(
        history,
        [
            ("train_grad_norm_mean", "Mean gradient norm"),
            ("train_grad_norm_max", "Max gradient norm"),
        ],
        "Gradient Norms Before Clipping",
        "L2 norm",
        output_dir / "gradient_norms.png",
    )
    plot_metric_group(
        history,
        [
            ("train_images_per_second", "Train images/s"),
            ("val_images_per_second", "Val images/s"),
        ],
        "Throughput",
        "Images per second",
        output_dir / "throughput.png",
    )
    plot_metric_group(
        history,
        [
            ("val_cls_ece", "Classification ECE"),
            ("val_verification_mcc", "Verification MCC"),
            ("val_verification_kappa", "Verification Cohen kappa"),
        ],
        "Secondary Reliability Metrics",
        "Value",
        output_dir / "secondary_reliability_metrics.png",
    )


def _save_single_curve(
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    destination: Path,
    diagonal: bool = False,
) -> None:
    plt.figure(figsize=(7, 6))
    plt.plot(x, y, linewidth=2)
    if diagonal:
        plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(destination, dpi=180)
    plt.close()


def save_best_artifacts(
    output_dir: Path,
    row: dict[str, object],
    verification: dict[str, object],
    retrieval: dict[str, float],
    category_rows: list[dict[str, object]],
    query_rows: list[dict[str, object]],
    cmc: np.ndarray,
    classification: dict[str, object],
    val_outputs: ValidationOutputs,
    first_indices: np.ndarray,
    second_indices: np.ndarray,
    pair_targets: np.ndarray,
    class_to_idx: dict[str, int],
) -> None:
    # Compact machine-readable summaries.
    serializable_metrics = {
        key: (
            float(value)
            if isinstance(value, (np.floating, float))
            else int(value)
            if isinstance(value, (np.integer, int))
            else value
        )
        for key, value in row.items()
    }
    (output_dir / "best_metrics.json").write_text(
        json.dumps(serializable_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "best_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerow({field: row[field] for field in METRIC_FIELDS})

    # Verification ROC, PR, and score-distribution figures.
    _save_single_curve(
        np.asarray(verification["roc_fpr"]),
        np.asarray(verification["roc_tpr"]),
        f"Best Verification ROC Curve (AUC={verification['roc_auc']:.4f})",
        "False match rate / FPR",
        "True positive rate / Recall",
        output_dir / "best_verification_roc_curve.png",
        diagonal=True,
    )
    _save_single_curve(
        np.asarray(verification["pr_recall_curve"]),
        np.asarray(verification["pr_precision_curve"]),
        f"Best Verification Precision-Recall Curve (AP={verification['pr_auc']:.4f})",
        "Recall",
        "Precision",
        output_dir / "best_verification_precision_recall_curve.png",
    )

    eval_scores = np.asarray(verification["eval_scores"])
    eval_targets = np.asarray(verification["eval_targets"])
    plt.figure(figsize=(8, 6))
    bins = np.linspace(-1.0, 1.0, 50)
    plt.hist(
        eval_scores[eval_targets == 1],
        bins=bins,
        alpha=0.65,
        density=True,
        label="Same instance",
    )
    plt.hist(
        eval_scores[eval_targets == 0],
        bins=bins,
        alpha=0.65,
        density=True,
        label="Different instance",
    )
    plt.axvline(
        float(verification["threshold"]),
        linestyle="--",
        linewidth=2,
        label=f"Threshold={verification['threshold']:.4f}",
    )
    plt.title("Best Verification Similarity Distributions")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / "best_verification_similarity_distribution.png",
        dpi=180,
    )
    plt.close()

    verification_cm = np.asarray(
        [
            [verification["tn"], verification["fp"]],
            [verification["fn"], verification["tp"]],
        ],
        dtype=np.int64,
    )
    plt.figure(figsize=(6, 5))
    plt.imshow(verification_cm, interpolation="nearest")
    plt.title("Best Verification Confusion Matrix")
    plt.xticks([0, 1], ["Pred different", "Pred same"])
    plt.yticks([0, 1], ["GT different", "GT same"])
    for row_index in range(2):
        for column_index in range(2):
            plt.text(
                column_index,
                row_index,
                str(verification_cm[row_index, column_index]),
                ha="center",
                va="center",
            )
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_dir / "best_verification_confusion_matrix.png", dpi=180)
    plt.close()

    # CMC / retrieval figures.
    ranks = np.arange(1, len(cmc) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(ranks, cmc, marker="o", markersize=4)
    plt.title(
        f"Best Category-Filtered CMC Curve (R@1={retrieval['r1']:.4f})"
    )
    plt.xlabel("Rank")
    plt.ylabel("Identification rate")
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "best_retrieval_cmc_curve.png", dpi=180)
    plt.close()

    if category_rows:
        category_names = [str(item["category_name"]) for item in category_rows]
        category_r1 = [float(item["r1"]) for item in category_rows]
        plt.figure(figsize=(max(8, len(category_names) * 1.4), 6))
        positions = np.arange(len(category_names))
        plt.bar(positions, category_r1)
        plt.xticks(positions, category_names, rotation=30, ha="right")
        plt.ylim(0.0, 1.02)
        plt.ylabel("R@1")
        plt.title("Best Per-Category Retrieval R@1")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "best_per_category_retrieval_r1.png", dpi=180)
        plt.close()

    # Raw pair records for threshold/error analysis.
    calibration_set = set(
        int(index) for index in np.asarray(
            verification.get("calibration_indices", []), dtype=np.int64
        )
    )
    evaluation_set = set(
        int(index) for index in np.asarray(
            verification["evaluation_indices"], dtype=np.int64
        )
    )
    all_scores = np.asarray(verification["all_scores"])
    threshold = float(verification["threshold"])
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    with (output_dir / "best_verification_pairs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "pair_index",
            "partition",
            "first_path",
            "second_path",
            "first_instance",
            "second_instance",
            "gt_same",
            "cosine_similarity",
            "threshold",
            "pred_same",
            "correct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        labels_np = val_outputs.labels.numpy()
        for pair_index in range(len(pair_targets)):
            if pair_index in evaluation_set:
                partition = "evaluation"
            elif pair_index in calibration_set:
                partition = "calibration"
            else:
                partition = "unused"
            first_index = int(first_indices[pair_index])
            second_index = int(second_indices[pair_index])
            pred_same = int(all_scores[pair_index] >= threshold)
            writer.writerow(
                {
                    "pair_index": pair_index,
                    "partition": partition,
                    "first_path": val_outputs.paths[first_index],
                    "second_path": val_outputs.paths[second_index],
                    "first_instance": idx_to_class[int(labels_np[first_index])],
                    "second_instance": idx_to_class[int(labels_np[second_index])],
                    "gt_same": int(pair_targets[pair_index]),
                    "cosine_similarity": float(all_scores[pair_index]),
                    "threshold": threshold,
                    "pred_same": pred_same,
                    "correct": int(pred_same == int(pair_targets[pair_index])),
                }
            )

    # Query-level retrieval records.
    with (output_dir / "best_retrieval_queries.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "query_path",
            "query_instance",
            "top1_path",
            "top1_instance",
            "top1_score",
            "first_positive_rank",
            "r1",
            "r5",
            "r10",
            "average_precision",
            "reciprocal_rank",
            "inp",
            "candidate_count",
            "positive_count",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for query in query_rows:
            query_index = int(query["query_index"])
            top1_index = int(query["top1_index"])
            writer.writerow(
                {
                    "query_path": val_outputs.paths[query_index],
                    "query_instance": idx_to_class[int(query["label"])],
                    "top1_path": val_outputs.paths[top1_index],
                    "top1_instance": idx_to_class[int(query["top1_label"])],
                    "top1_score": query["top1_score"],
                    "first_positive_rank": query["first_positive_rank"],
                    "r1": query["r1"],
                    "r5": query["r5"],
                    "r10": query["r10"],
                    "average_precision": query["average_precision"],
                    "reciprocal_rank": query["reciprocal_rank"],
                    "inp": query["inp"],
                    "candidate_count": query["candidate_count"],
                    "positive_count": query["positive_count"],
                }
            )

    # Auxiliary classification report and confusion matrix.
    class_names = [
        name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    with (output_dir / "best_classification_report.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["instance", "precision", "recall", "f1", "support"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, class_name in enumerate(class_names):
            writer.writerow(
                {
                    "instance": class_name,
                    "precision": float(classification["per_class_precision"][index]),
                    "recall": float(classification["per_class_recall"][index]),
                    "f1": float(classification["per_class_f1"][index]),
                    "support": int(classification["per_class_support"][index]),
                }
            )
    np.savetxt(
        output_dir / "best_classification_confusion_matrix.csv",
        np.asarray(classification["confusion_matrix"], dtype=np.int64),
        delimiter=",",
        fmt="%d",
    )

    # Save embeddings and metadata for future analyses without rerunning model.
    np.savez_compressed(
        output_dir / "best_val_embeddings.npz",
        embeddings=val_outputs.embeddings.numpy(),
        labels=val_outputs.labels.numpy(),
        category_ids=val_outputs.category_ids.numpy(),
        paths=np.asarray(val_outputs.paths, dtype=object),
    )


def serialize_args(args: argparse.Namespace) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def discover_classes(data_root: Path):
    train_root = data_root / "train"
    val_root = data_root / "val"
    if not train_root.is_dir() or not val_root.is_dir():
        raise FileNotFoundError(
            f"Expected {train_root} and {val_root}."
        )

    train_classes = sorted(
        path.name for path in train_root.iterdir() if path.is_dir()
    )
    val_classes = sorted(
        path.name for path in val_root.iterdir() if path.is_dir()
    )

    if train_classes != val_classes:
        raise RuntimeError(
            "Train and val class folders must be identical.\n"
            f"Train only: {sorted(set(train_classes) - set(val_classes))}\n"
            f"Val only: {sorted(set(val_classes) - set(train_classes))}"
        )
    if len(train_classes) < 2:
        raise RuntimeError("At least two instance folders are required.")

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(train_classes)
    }
    category_names = sorted(
        {infer_category(class_name) for class_name in train_classes}
    )
    category_to_idx = {
        category_name: index
        for index, category_name in enumerate(category_names)
    }
    return train_root, val_root, class_to_idx, category_to_idx


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ResNet18 for object instance Re-ID."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared dataset containing train/ and val/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Training output directory.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help=(
            "Traditional full-epoch training budget. When "
            "--epoch-divisions is greater than 1, each full epoch is split "
            "into multiple logged micro-epochs. Default: 100"
        ),
    )
    parser.add_argument(
        "--epoch-divisions",
        type=int,
        default=1,
        help=(
            "Requested number of micro-epochs per traditional epoch. "
            "The effective value cannot exceed the number of train batches, "
            "because one micro-epoch must contain at least one batch. "
            "Default: 1"
        ),
    )
    parser.add_argument(
        "--patience-unit",
        choices=["full", "micro"],
        default="full",
        help=(
            "Interpret --patience and --lr-patience in full-epoch units "
            "(automatically scaled by effective epoch divisions) or directly "
            "in micro-epoch units. Default: full"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size; divisible by samples-per-instance. Default: 32",
    )
    parser.add_argument(
        "--samples-per-instance",
        type=int,
        default=4,
        help="K in P-K sampling. Default: 4",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Square model input size. Default: 224",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=256,
        help="Embedding dimension. Default: 256",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="AdamW learning rate. Default: 3e-4",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay. Default: 1e-4",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Cross-entropy label smoothing. Default: 0.1",
    )
    parser.add_argument(
        "--triplet-weight",
        type=float,
        default=0.5,
        help="Triplet-loss coefficient. Default: 0.5",
    )
    parser.add_argument(
        "--triplet-margin",
        type=float,
        default=0.2,
        help="Cosine-distance triplet margin. Default: 0.2",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Classifier dropout. Default: 0.0",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=5.0,
        help="Gradient clipping norm; 0 disables it. Default: 5.0",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early-stopping patience. Default: 10",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum Recall@1 improvement. Default: 1e-4",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau factor. Default: 0.5",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=3,
        help="LR scheduler patience, separate from early stopping. Default: 3",
    )
    parser.add_argument(
        "--min-learning-rate",
        type=float,
        default=1e-6,
        help="Minimum learning rate. Default: 1e-6",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers; use 0 if needed. Default: 4",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Training device. Default: auto",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--max-verification-pairs",
        type=int,
        default=100000,
        help="Fixed validation pair sample size. Default: 100000",
    )
    parser.add_argument(
        "--verification-calibration-ratio",
        type=float,
        default=0.5,
        help=(
            "Fraction of fixed verification pairs used only to choose the "
            "threshold. Remaining pairs report verification metrics. "
            "Default: 0.5"
        ),
    )
    parser.add_argument(
        "--ece-bins",
        type=int,
        default=15,
        help="Bins for auxiliary classification ECE. Default: 15",
    )
    parser.add_argument(
        "--cmc-max-rank",
        type=int,
        default=20,
        help="Maximum rank in the best-checkpoint CMC curve. Default: 20",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["r1", "map", "verification_f1", "verification_auc"],
        default="r1",
        help="Metric used for best.pt and early stopping. Default: r1",
    )
    parser.add_argument(
        "--retrieval-chunk-size",
        type=int,
        default=512,
        help="Query chunk size for retrieval evaluation. Default: 512",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not initialize ResNet18 from ImageNet weights.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory if it exists.",
    )
    return parser


def select_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    args = build_parser().parse_args()
    set_seed(args.seed)

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    data_root = args.data.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.epoch_divisions < 1:
        raise ValueError("--epoch-divisions must be at least 1.")
    if args.patience != 10:
        print(
            f"[INFO] Early-stopping patience overridden to {args.patience}. "
            "The requested default is 10."
        )
    if args.max_verification_pairs < 2:
        raise ValueError("--max-verification-pairs must be at least 2.")
    if not 0.1 <= args.verification_calibration_ratio <= 0.9:
        raise ValueError(
            "--verification-calibration-ratio must be between 0.1 and 0.9."
        )
    if args.ece_bins < 2:
        raise ValueError("--ece-bins must be at least 2.")
    if args.cmc_max_rank < 1:
        raise ValueError("--cmc-max-rank must be at least 1.")

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_dir}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp

    train_root, val_root, class_to_idx, category_to_idx = discover_classes(
        data_root
    )
    train_transform, val_transform = build_transforms(args.image_size)

    train_dataset = InstanceFolderDataset(
        train_root,
        class_to_idx,
        category_to_idx,
        train_transform,
    )
    val_dataset = InstanceFolderDataset(
        val_root,
        class_to_idx,
        category_to_idx,
        val_transform,
    )

    full_batches_per_epoch = max(
        1,
        math.ceil(len(train_dataset) / args.batch_size),
    )
    micro_batch_schedule = build_micro_epoch_batch_schedule(
        full_batches_per_epoch=full_batches_per_epoch,
        requested_divisions=args.epoch_divisions,
    )
    effective_epoch_divisions = len(micro_batch_schedule)
    total_micro_epochs = args.epochs * effective_epoch_divisions

    if args.patience_unit == "full":
        effective_patience = args.patience * effective_epoch_divisions
        effective_lr_patience = (
            args.lr_patience * effective_epoch_divisions
        )
    else:
        effective_patience = args.patience
        effective_lr_patience = args.lr_patience

    train_sampler = PKBatchSampler(
        labels=train_dataset.labels,
        batch_size=args.batch_size,
        samples_per_instance=args.samples_per_instance,
        seed=args.seed,
        batches_per_epoch=micro_batch_schedule[0],
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    verification_first, verification_second, verification_targets = (
        sample_verification_pairs(
            labels=val_dataset.labels,
            category_ids=val_dataset.category_ids,
            max_pairs=args.max_verification_pairs,
            seed=args.seed,
        )
    )
    verification_calibration_indices, verification_evaluation_indices = (
        stratified_verification_split(
            targets=verification_targets,
            calibration_ratio=args.verification_calibration_ratio,
            seed=args.seed + 991,
        )
    )

    model = ResNet18ReID(
        num_instances=len(class_to_idx),
        embedding_dim=args.embedding_dim,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)

    ce_loss_fn = nn.CrossEntropyLoss(
        label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=effective_lr_patience,
        min_lr=args.min_learning_rate,
    )
    scaler = make_grad_scaler(use_amp)

    config = serialize_args(args)
    config.update(
        {
            "resolved_data": str(data_root),
            "resolved_output": str(output_dir),
            "device_resolved": str(device),
            "amp_enabled": use_amp,
            "num_instances": len(class_to_idx),
            "num_categories": len(category_to_idx),
            "num_train_images": len(train_dataset),
            "num_val_images": len(val_dataset),
            "verification_pairs": len(verification_targets),
            "best_metric": args.selection_metric,
            "verification_calibration_pairs": len(verification_calibration_indices),
            "verification_evaluation_pairs": len(verification_evaluation_indices),
            "full_batches_per_epoch": full_batches_per_epoch,
            "micro_epoch_batch_schedule": micro_batch_schedule,
            "effective_epoch_divisions": effective_epoch_divisions,
            "total_micro_epochs": total_micro_epochs,
            "effective_early_stopping_patience": effective_patience,
            "effective_lr_scheduler_patience": effective_lr_patience,
        }
    )
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "category_to_idx.json").write_text(
        json.dumps(category_to_idx, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[INFO] Device: {device}; AMP: {use_amp}")
    print(
        f"[INFO] Instances: {len(class_to_idx)}; "
        f"categories: {len(category_to_idx)}"
    )
    print(
        f"[INFO] Train images: {len(train_dataset)}; "
        f"val images: {len(val_dataset)}"
    )
    print(
        f"[INFO] Batch size: {args.batch_size} = "
        f"{args.batch_size // args.samples_per_instance} instances x "
        f"{args.samples_per_instance} images"
    )
    print(
        f"[INFO] Traditional train batches/full epoch: "
        f"{full_batches_per_epoch}"
    )
    print(
        f"[INFO] Requested epoch divisions: {args.epoch_divisions}; "
        f"effective divisions: {effective_epoch_divisions}; "
        f"micro-epoch batch schedule: {micro_batch_schedule}"
    )
    if effective_epoch_divisions < args.epoch_divisions:
        print(
            "[INFO] The requested split is finer than one batch. "
            f"Using the smallest possible split: "
            f"{effective_epoch_divisions} micro-epochs per full epoch."
        )
    print(
        f"[INFO] Full-epoch budget: {args.epochs}; "
        f"logged micro-epochs: {total_micro_epochs}"
    )
    print(
        f"[INFO] Early stopping patience: {args.patience} "
        f"{args.patience_unit}-epoch unit(s) -> "
        f"{effective_patience} logged micro-epochs; "
        f"best criterion: {args.selection_metric}"
    )
    print(
        f"[INFO] LR scheduler patience: {args.lr_patience} "
        f"{args.patience_unit}-epoch unit(s) -> "
        f"{effective_lr_patience} logged micro-epochs"
    )
    print(
        f"[INFO] Validation verification pairs: {len(verification_targets)}; "
        f"calibration={len(verification_calibration_indices)}, "
        f"evaluation={len(verification_evaluation_indices)}"
    )
    print(
        f"[INFO] Best-checkpoint selection metric: {args.selection_metric}"
    )

    history: list[dict[str, object]] = []
    best_metric = float("-inf")
    epochs_without_improvement = 0
    metrics_csv = output_dir / "metrics.csv"
    category_metrics_csv = output_dir / "category_metrics.csv"

    optimizer_steps = 0

    try:
        for epoch in range(1, total_micro_epochs + 1):
            epoch_start = time.perf_counter()
            schedule_index = (epoch - 1) % effective_epoch_divisions
            batches_this_epoch = micro_batch_schedule[schedule_index]
            train_sampler.batches_per_epoch = batches_this_epoch
            train_sampler.set_epoch(epoch)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_start = time.perf_counter()
            train_stats = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                ce_loss_fn=ce_loss_fn,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                triplet_weight=args.triplet_weight,
                triplet_margin=args.triplet_margin,
                gradient_clip=args.gradient_clip,
                epoch=epoch,
                epochs=total_micro_epochs,
            )
            train_seconds = time.perf_counter() - train_start
            optimizer_steps += batches_this_epoch
            equivalent_full_epoch = (
                optimizer_steps / full_batches_per_epoch
            )

            val_start = time.perf_counter()
            val_outputs = collect_validation_outputs(
                model=model,
                loader=val_loader,
                ce_loss_fn=ce_loss_fn,
                device=device,
                use_amp=use_amp,
                epoch=epoch,
                epochs=total_micro_epochs,
            )
            val_seconds = time.perf_counter() - val_start

            val_triplet_loss, val_triplet_active = (
                estimate_validation_triplet(
                    embeddings=val_outputs.embeddings,
                    labels=val_outputs.labels,
                    batch_size=args.batch_size,
                    samples_per_instance=args.samples_per_instance,
                    margin=args.triplet_margin,
                    seed=args.seed,
                    epoch=epoch,
                )
            )
            val_total_loss = (
                val_outputs.ce_loss
                + args.triplet_weight * val_triplet_loss
            )

            idx_to_category = {
                index: name for name, index in category_to_idx.items()
            }
            retrieval, category_rows, retrieval_query_rows, cmc = (
                category_filtered_retrieval_metrics(
                    embeddings=val_outputs.embeddings,
                    labels=val_outputs.labels,
                    category_ids=val_outputs.category_ids,
                    category_idx_to_name=idx_to_category,
                    cmc_max_rank=args.cmc_max_rank,
                )
            )
            verification = verification_metrics(
                embeddings=val_outputs.embeddings,
                first_indices=verification_first,
                second_indices=verification_second,
                targets=verification_targets,
                calibration_indices=verification_calibration_indices,
                evaluation_indices=verification_evaluation_indices,
            )
            verification["calibration_indices"] = (
                verification_calibration_indices
            )
            classification = classification_metrics(
                logits=val_outputs.logits,
                labels=val_outputs.labels,
                ece_bins=args.ece_bins,
            )

            selection_candidates = {
                "r1": retrieval["r1"],
                "map": retrieval["map"],
                "verification_f1": verification["f1"],
                "verification_auc": verification["roc_auc"],
            }
            selection_metric = float(
                selection_candidates[args.selection_metric]
            )
            if not math.isfinite(selection_metric):
                selection_metric = float(verification["balanced_accuracy"])
                print(
                    "[WARN] Requested selection metric was unavailable; "
                    "using verification balanced accuracy."
                )

            improved = selection_metric > best_metric + args.min_delta
            if improved:
                best_metric = selection_metric
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            scheduler.step(selection_metric)
            learning_rate = optimizer.param_groups[0]["lr"]
            epoch_seconds = time.perf_counter() - epoch_start

            cuda_allocated_mb = 0.0
            cuda_reserved_mb = 0.0
            if device.type == "cuda":
                cuda_allocated_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024.0**2)
                )
                cuda_reserved_mb = (
                    torch.cuda.max_memory_reserved(device) / (1024.0**2)
                )

            row: dict[str, object] = {
                "epoch": epoch,
                "equivalent_full_epoch": equivalent_full_epoch,
                "batches_this_epoch": batches_this_epoch,
                "optimizer_steps": optimizer_steps,
                "epoch_seconds": epoch_seconds,
                "train_seconds": train_seconds,
                "val_seconds": val_seconds,
                "learning_rate": learning_rate,
                "train_images_per_second": (
                    train_stats.sample_count / max(train_seconds, 1e-9)
                ),
                "val_images_per_second": (
                    val_outputs.sample_count / max(val_seconds, 1e-9)
                ),
                "cuda_max_memory_allocated_mb": cuda_allocated_mb,
                "cuda_max_memory_reserved_mb": cuda_reserved_mb,
                "train_grad_norm_mean": train_stats.grad_norm_mean,
                "train_grad_norm_max": train_stats.grad_norm_max,
                "train_total_loss": train_stats.total_loss,
                "train_ce_loss": train_stats.ce_loss,
                "train_triplet_loss": train_stats.triplet_loss,
                "train_cls_accuracy": train_stats.cls_accuracy,
                "train_triplet_active_fraction": (
                    train_stats.triplet_active_fraction
                ),
                "val_total_loss": val_total_loss,
                "val_ce_loss": val_outputs.ce_loss,
                "val_triplet_loss": val_triplet_loss,
                "val_triplet_active_fraction": val_triplet_active,
                "val_cls_accuracy": classification["accuracy"],
                "val_cls_top5_accuracy": classification["top5_accuracy"],
                "val_cls_balanced_accuracy": classification[
                    "balanced_accuracy"
                ],
                "val_cls_macro_precision": classification[
                    "macro_precision"
                ],
                "val_cls_macro_recall": classification["macro_recall"],
                "val_cls_macro_f1": classification["macro_f1"],
                "val_cls_weighted_f1": classification["weighted_f1"],
                "val_cls_mean_confidence": classification[
                    "mean_confidence"
                ],
                "val_cls_ece": classification["ece"],
                "val_retrieval_r1": retrieval["r1"],
                "val_retrieval_r5": retrieval["r5"],
                "val_retrieval_r10": retrieval["r10"],
                "val_retrieval_map": retrieval["map"],
                "val_retrieval_mrr": retrieval["mrr"],
                "val_retrieval_minp": retrieval["minp"],
                "val_retrieval_mean_rank": retrieval["mean_rank"],
                "val_retrieval_median_rank": retrieval["median_rank"],
                "val_retrieval_queries": retrieval["queries"],
                "val_retrieval_r1_ci_low": retrieval["r1_ci_low"],
                "val_retrieval_r1_ci_high": retrieval["r1_ci_high"],
                "val_retrieval_category_macro_r1": retrieval[
                    "category_macro_r1"
                ],
                "val_retrieval_category_min_r1": retrieval[
                    "category_min_r1"
                ],
                "val_verification_calibration_pairs": verification[
                    "calibration_pairs"
                ],
                "val_verification_eval_pairs": verification["eval_pairs"],
                "val_verification_positive_pairs": verification[
                    "positive_pairs"
                ],
                "val_verification_negative_pairs": verification[
                    "negative_pairs"
                ],
                "val_verification_threshold": verification["threshold"],
                "val_verification_calibration_balanced_accuracy": (
                    verification["calibration_balanced_accuracy"]
                ),
                "val_verification_accuracy": verification["accuracy"],
                "val_verification_accuracy_ci_low": verification[
                    "accuracy_ci_low"
                ],
                "val_verification_accuracy_ci_high": verification[
                    "accuracy_ci_high"
                ],
                "val_verification_balanced_accuracy": verification[
                    "balanced_accuracy"
                ],
                "val_verification_precision": verification["precision"],
                "val_verification_recall": verification["recall"],
                "val_verification_specificity": verification[
                    "specificity"
                ],
                "val_verification_npv": verification["npv"],
                "val_verification_f1": verification["f1"],
                "val_verification_f2": verification["f2"],
                "val_verification_mcc": verification["mcc"],
                "val_verification_kappa": verification["kappa"],
                "val_verification_roc_auc": verification["roc_auc"],
                "val_verification_pr_auc": verification["pr_auc"],
                "val_verification_fmr": verification["fmr"],
                "val_verification_fmr_ci_low": verification["fmr_ci_low"],
                "val_verification_fmr_ci_high": verification[
                    "fmr_ci_high"
                ],
                "val_verification_fnmr": verification["fnmr"],
                "val_verification_fnmr_ci_low": verification[
                    "fnmr_ci_low"
                ],
                "val_verification_fnmr_ci_high": verification[
                    "fnmr_ci_high"
                ],
                "val_verification_eer": verification["eer"],
                "val_verification_eer_threshold": verification[
                    "eer_threshold"
                ],
                "val_verification_tpr_at_fpr_1pct": verification[
                    "tpr_at_fpr_1pct"
                ],
                "val_verification_tpr_at_fpr_0_1pct": verification[
                    "tpr_at_fpr_0_1pct"
                ],
                "val_verification_fpr_at_tpr_95pct": verification[
                    "fpr_at_tpr_95pct"
                ],
                "val_same_cosine_mean": verification["same_mean"],
                "val_same_cosine_std": verification["same_std"],
                "val_diff_cosine_mean": verification["diff_mean"],
                "val_diff_cosine_std": verification["diff_std"],
                "val_similarity_dprime": verification["dprime"],
                "val_verification_tp": verification["tp"],
                "val_verification_fp": verification["fp"],
                "val_verification_tn": verification["tn"],
                "val_verification_fn": verification["fn"],
                "selection_metric": selection_metric,
                "is_best": int(improved),
                "epochs_without_improvement": epochs_without_improvement,
            }
            append_metrics_csv(metrics_csv, row)
            append_category_metrics_csv(
                category_metrics_csv,
                epoch=epoch,
                equivalent_full_epoch=equivalent_full_epoch,
                category_rows=category_rows,
            )
            history.append(row)
            update_plots(history, output_dir)

            checkpoint = {
                "epoch": epoch,
                "equivalent_full_epoch": equivalent_full_epoch,
                "batches_this_epoch": batches_this_epoch,
                "optimizer_steps": optimizer_steps,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_metric": best_metric,
                "epochs_without_improvement": (
                    epochs_without_improvement
                ),
                "class_to_idx": class_to_idx,
                "category_to_idx": category_to_idx,
                "config": config,
                "metrics": row,
            }

            atomic_torch_save(checkpoint, output_dir / "last.pt")
            if improved:
                atomic_torch_save(checkpoint, output_dir / "best.pt")
                save_best_artifacts(
                    output_dir=output_dir,
                    row=row,
                    verification=verification,
                    retrieval=retrieval,
                    category_rows=category_rows,
                    query_rows=retrieval_query_rows,
                    cmc=cmc,
                    classification=classification,
                    val_outputs=val_outputs,
                    first_indices=verification_first,
                    second_indices=verification_second,
                    pair_targets=verification_targets,
                    class_to_idx=class_to_idx,
                )

            print(
                f"[EPOCH {epoch:04d}/{total_micro_epochs:04d} "
                f"eq_full={equivalent_full_epoch:.3f} "
                f"batches={batches_this_epoch}] "
                f"train_loss={train_stats.total_loss:.4f} "
                f"val_loss={val_total_loss:.4f} "
                f"val_R1={retrieval['r1']:.4f} "
                f"mAP={retrieval['map']:.4f} "
                f"ver_F1={verification['f1']:.4f} "
                f"AUC={verification['roc_auc']:.4f} "
                f"FMR={verification['fmr']:.4f} "
                f"FNMR={verification['fnmr']:.4f} "
                f"threshold={verification['threshold']:.4f} "
                f"best={best_metric:.4f} "
                f"patience={epochs_without_improvement}/{effective_patience} "
                f"time={epoch_seconds:.1f}s"
            )

            if epochs_without_improvement >= effective_patience:
                print(
                    f"[EARLY STOP] No improvement for "
                    f"{effective_patience} consecutive logged micro-epochs "
                    f"({args.patience} {args.patience_unit}-epoch "
                    "patience setting)."
                )
                break

    except KeyboardInterrupt:
        print("\n[STOPPED] Training interrupted by user.")
        if history:
            update_plots(history, output_dir)
        return 130

    print("\n[DONE] Training completed.")
    print(f"[DONE] Best checkpoint: {output_dir / 'best.pt'}")
    print(f"[DONE] Last checkpoint: {output_dir / 'last.pt'}")
    print(f"[DONE] Epoch metrics: {metrics_csv}")
    print(f"[DONE] Per-category metrics: {category_metrics_csv}")
    print(f"[DONE] Best summary: {output_dir / 'best_metrics.json'}")
    print(f"[DONE] PNG curves: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[STOPPED] Interrupted by user.", file=sys.stderr)
        sys.exit(130)