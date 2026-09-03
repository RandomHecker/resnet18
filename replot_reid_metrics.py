"""
Replot ReID training metrics from metrics.csv without retraining or best-checkpoint markers.

Default x-axis:
    micro epoch -> CSV column "epoch"

Other options:
    full  -> "equivalent_full_epoch"
    steps -> "optimizer_steps"

The script supports both the older metrics.csv and the extended-metrics version.
Plots whose required columns do not exist are skipped with a message.

Example
-------
python replot_reid_metrics.py \
  --csv /home/hsuanhao/runs/resnet18_reid_full_metrics/metrics.csv \
  --output /home/hsuanhao/runs/resnet18_reid_full_metrics/plots_micro_epoch \
  --x-axis micro \
  --overwrite
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


X_AXIS_OPTIONS = {
    "micro": ("epoch", "Micro epoch"),
    "full": ("equivalent_full_epoch", "Equivalent full epoch"),
    "steps": ("optimizer_steps", "Optimizer steps"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replot ReID metrics from an existing metrics.csv."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to metrics.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where PNG files will be written.",
    )
    parser.add_argument(
        "--x-axis",
        choices=sorted(X_AXIS_OPTIONS),
        default="micro",
        help=(
            "X-axis type: micro=logged micro epoch, "
            "full=equivalent full epoch, steps=optimizer steps. "
            "Default: micro"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Saved image DPI. Default: 180",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=1,
        help=(
            "Optional centered rolling mean window. "
            "Use 1 for raw curves. Default: 1"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory before plotting.",
    )
    return parser


def finite_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def smooth_series(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(
        window=window,
        center=True,
        min_periods=1,
    ).mean()


def choose_best_index(df: pd.DataFrame) -> int | None:
    if "is_best" in df.columns:
        values = pd.to_numeric(df["is_best"], errors="coerce").fillna(0)
        indices = np.flatnonzero(values.to_numpy() > 0)
        if len(indices):
            return int(indices[-1])

    if "selection_metric" in df.columns:
        values = pd.to_numeric(df["selection_metric"], errors="coerce")
        if values.notna().any():
            return int(values.idxmax())

    if "val_retrieval_r1" in df.columns:
        values = pd.to_numeric(df["val_retrieval_r1"], errors="coerce")
        if values.notna().any():
            return int(values.idxmax())

    return None


def add_best_marker(
    ax: plt.Axes,
    x_values: pd.Series,
    best_index: int | None,
    label: str = "Best checkpoint",
) -> None:
    if best_index is None or best_index not in x_values.index:
        return

    x_value = x_values.loc[best_index]
    if not np.isfinite(x_value):
        return

    ax.axvline(
        x_value,
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        label=label,
    )


def save_line_plot(
    df: pd.DataFrame,
    x_column: str,
    x_label: str,
    output_path: Path,
    title: str,
    y_label: str,
    series_specs: list[tuple[str, str]],
    rolling_window: int,
    dpi: int,
    best_index: int | None,
    mark_best: bool,
    ylim: tuple[float, float] | None = None,
) -> bool:
    available = [
        (column, label)
        for column, label in series_specs
        if column in df.columns
        and finite_series(df, column).notna().any()
    ]
    if not available:
        print(f"[SKIP] {output_path.name}: required columns not found.")
        return False

    x_values = finite_series(df, x_column)

    figure, axis = plt.subplots(figsize=(11, 6.5))

    for column, label in available:
        y_values = smooth_series(
            finite_series(df, column),
            rolling_window,
        )
        axis.plot(
            x_values,
            y_values,
            marker="o" if len(df) <= 120 else None,
            markersize=3,
            linewidth=1.8,
            label=label,
        )

    if mark_best:
        add_best_marker(axis, x_values, best_index)

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    if ylim is not None:
        axis.set_ylim(*ylim)

    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[WRITE] {output_path}")
    return True


def save_loss_components(
    df: pd.DataFrame,
    x_column: str,
    x_label: str,
    output_path: Path,
    rolling_window: int,
    dpi: int,
    best_index: int | None,
    mark_best: bool,
) -> bool:
    groups = [
        (
            "Cross-entropy loss",
            [
                ("train_ce_loss", "Train CE"),
                ("val_ce_loss", "Validation CE"),
            ],
        ),
        (
            "Triplet loss",
            [
                ("train_triplet_loss", "Train triplet"),
                ("val_triplet_loss", "Validation triplet"),
            ],
        ),
    ]

    available_groups = []
    for title, specs in groups:
        available = [
            (column, label)
            for column, label in specs
            if column in df.columns
            and finite_series(df, column).notna().any()
        ]
        if available:
            available_groups.append((title, available))

    if not available_groups:
        print(f"[SKIP] {output_path.name}: loss-component columns not found.")
        return False

    x_values = finite_series(df, x_column)
    figure, axes = plt.subplots(
        len(available_groups),
        1,
        figsize=(11, 4.5 * len(available_groups)),
        sharex=True,
    )
    if len(available_groups) == 1:
        axes = [axes]

    for axis, (title, specs) in zip(axes, available_groups):
        for column, label in specs:
            values = smooth_series(
                finite_series(df, column),
                rolling_window,
            )
            axis.plot(
                x_values,
                values,
                marker="o" if len(df) <= 120 else None,
                markersize=3,
                linewidth=1.8,
                label=label,
            )

        if mark_best:
            add_best_marker(axis, x_values, best_index)

        axis.set_title(title)
        axis.set_ylabel("Loss")
        axis.grid(True, alpha=0.3)
        axis.legend()

    axes[-1].set_xlabel(x_label)
    figure.suptitle("Loss Components", y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[WRITE] {output_path}")
    return True


def save_best_summary(
    df: pd.DataFrame,
    x_column: str,
    x_label: str,
    output_path: Path,
    best_index: int | None,
    dpi: int,
) -> bool:
    if best_index is None or best_index not in df.index:
        print(f"[SKIP] {output_path.name}: no best row found.")
        return False

    row = df.loc[best_index]
    metric_candidates = [
        ("val_retrieval_r1", "Retrieval R@1", True),
        ("val_retrieval_r5", "Retrieval R@5", True),
        ("val_retrieval_r10", "Retrieval R@10", True),
        ("val_retrieval_map", "Retrieval mAP", True),
        ("val_retrieval_mrr", "Retrieval MRR", True),
        ("val_verification_accuracy", "Verification accuracy", True),
        (
            "val_verification_balanced_accuracy",
            "Verification balanced accuracy",
            True,
        ),
        ("val_verification_precision", "Verification precision", True),
        ("val_verification_recall", "Verification recall", True),
        ("val_verification_f1", "Verification F1", True),
        ("val_verification_roc_auc", "ROC-AUC", False),
        ("val_roc_auc", "ROC-AUC", False),
        ("val_verification_pr_auc", "PR-AUC", False),
        ("val_verification_fmr", "False match rate", True),
        ("val_verification_fnmr", "False non-match rate", True),
        ("val_verification_eer", "EER", True),
    ]

    rows = []
    used_labels = set()
    for column, label, as_percent in metric_candidates:
        if label in used_labels or column not in df.columns:
            continue
        value = pd.to_numeric(
            pd.Series([row[column]]),
            errors="coerce",
        ).iloc[0]
        if not np.isfinite(value):
            continue

        display = f"{value * 100:.2f}%" if as_percent else f"{value:.4f}"
        rows.append((label, display))
        used_labels.add(label)

    if not rows:
        print(f"[SKIP] {output_path.name}: no summary metrics found.")
        return False

    best_x = pd.to_numeric(
        pd.Series([row[x_column]]),
        errors="coerce",
    ).iloc[0]

    figure_height = max(4.5, 0.45 * len(rows) + 2.4)
    figure, axis = plt.subplots(figsize=(8.5, figure_height))
    axis.axis("off")

    title = f"Best Checkpoint Summary\n{x_label}: {best_x:g}"
    axis.set_title(title, pad=18)

    table = axis.table(
        cellText=[[label, value] for label, value in rows],
        colLabels=["Metric", "Result"],
        colLoc="left",
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.45)

    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[WRITE] {output_path}")
    return True


def main() -> int:
    args = build_parser().parse_args()

    csv_path = args.csv.expanduser().resolve()
    output_root = args.output.expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV does not exist: {csv_path}")

    if args.rolling_window < 1:
        raise ValueError("--rolling-window must be at least 1.")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if df.empty:
        raise RuntimeError("metrics.csv is empty.")

    x_column, x_label = X_AXIS_OPTIONS[args.x_axis]
    if x_column not in df.columns:
        raise KeyError(
            f"Requested x-axis column {x_column!r} is absent. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.copy()
    df[x_column] = pd.to_numeric(df[x_column], errors="coerce")
    df = df[df[x_column].notna()].sort_values(x_column).reset_index(drop=True)

    if df.empty:
        raise RuntimeError(
            f"No valid numeric values exist in x-axis column {x_column!r}."
        )

    best_index = None

    print(f"[INFO] CSV rows: {len(df)}")
    print(f"[INFO] X-axis: {x_label} ({x_column})")
    print(f"[INFO] Rolling window: {args.rolling_window}")

    plot_jobs = [
        (
            "primary_retrieval_metrics.png",
            "Primary Retrieval Metrics",
            "Score",
            [
                ("val_retrieval_r1", "R@1"),
                ("val_retrieval_r5", "R@5"),
                ("val_retrieval_r10", "R@10"),
                ("val_retrieval_map", "mAP"),
                ("val_retrieval_mrr", "MRR"),
                ("val_retrieval_minp", "mINP"),
            ],
            (0.0, 1.02),
        ),
        (
            "primary_verification_metrics.png",
            "Primary Verification Metrics",
            "Score",
            [
                ("val_verification_accuracy", "Accuracy"),
                (
                    "val_verification_balanced_accuracy",
                    "Balanced accuracy",
                ),
                ("val_verification_precision", "Precision"),
                ("val_verification_recall", "Recall"),
                ("val_verification_specificity", "Specificity"),
                ("val_verification_f1", "F1"),
            ],
            (0.0, 1.02),
        ),
        (
            "verification_error_rates.png",
            "Verification Error Rates",
            "Error rate",
            [
                ("val_verification_fmr", "FMR"),
                ("val_verification_fnmr", "FNMR"),
                ("val_verification_eer", "EER"),
            ],
            (0.0, None),
        ),
        (
            "verification_auc_metrics.png",
            "Threshold-Independent Verification Metrics",
            "Area under curve",
            [
                ("val_verification_roc_auc", "ROC-AUC"),
                ("val_roc_auc", "ROC-AUC"),
                ("val_verification_pr_auc", "PR-AUC"),
            ],
            (0.0, 1.02),
        ),
        (
            "auxiliary_classification_metrics.png",
            "Auxiliary Classification Metrics",
            "Score",
            [
                ("train_cls_accuracy", "Train accuracy"),
                ("val_cls_accuracy", "Validation accuracy"),
                ("val_cls_top5_accuracy", "Validation top-5"),
                (
                    "val_cls_balanced_accuracy",
                    "Validation balanced accuracy",
                ),
                ("val_cls_macro_f1", "Validation macro F1"),
                ("val_cls_weighted_f1", "Validation weighted F1"),
            ],
            (0.0, 1.02),
        ),
        (
            "similarity_statistics.png",
            "Cosine Similarity Statistics",
            "Cosine similarity",
            [
                ("val_same_cosine_mean", "Same-instance mean"),
                ("val_diff_cosine_mean", "Different-instance mean"),
                ("val_best_threshold", "Decision threshold"),
                (
                    "val_verification_threshold",
                    "Decision threshold",
                ),
            ],
            (-1.0, 1.02),
        ),
        (
            "secondary_reliability_metrics.png",
            "Secondary Reliability Metrics",
            "Score",
            [
                ("val_verification_mcc", "MCC"),
                ("val_verification_kappa", "Cohen's kappa"),
                ("val_cls_ece", "Classification ECE"),
            ],
            None,
        ),
        (
            "embedding_diagnostics.png",
            "Embedding and Ranking Diagnostics",
            "Value",
            [
                ("val_similarity_dprime", "Similarity d-prime"),
                ("val_retrieval_minp", "mINP"),
                (
                    "val_retrieval_category_macro_r1",
                    "Category macro R@1",
                ),
                (
                    "val_retrieval_category_min_r1",
                    "Worst category R@1",
                ),
            ],
            None,
        ),
        (
            "triplet_activity.png",
            "Triplet Activity",
            "Active fraction",
            [
                (
                    "train_triplet_active_fraction",
                    "Train active triplets",
                ),
                (
                    "val_triplet_active_fraction",
                    "Validation active triplets",
                ),
            ],
            (0.0, 1.02),
        ),
        (
            "gradient_norms.png",
            "Gradient Norms",
            "Gradient norm",
            [
                ("train_grad_norm_mean", "Mean gradient norm"),
                ("train_grad_norm_max", "Maximum gradient norm"),
            ],
            None,
        ),
        (
            "throughput.png",
            "Training and Validation Throughput",
            "Images per second",
            [
                ("train_images_per_second", "Train throughput"),
                ("val_images_per_second", "Validation throughput"),
            ],
            None,
        ),
        (
            "gpu_memory.png",
            "CUDA Memory Usage",
            "MiB",
            [
                (
                    "cuda_max_memory_allocated_mb",
                    "Maximum allocated",
                ),
                (
                    "cuda_max_memory_reserved_mb",
                    "Maximum reserved",
                ),
            ],
            None,
        ),
        (
            "learning_rate.png",
            "Learning Rate",
            "Learning rate",
            [("learning_rate", "Learning rate")],
            None,
        ),
    ]

    written = 0

    written += int(
        save_line_plot(
            df=df,
            x_column=x_column,
            x_label=x_label,
            output_path=output_root / "total_loss.png",
            title="Total Loss",
            y_label="Loss",
            series_specs=[
                ("train_total_loss", "Train total loss"),
                ("val_total_loss", "Validation total loss"),
            ],
            rolling_window=args.rolling_window,
            dpi=args.dpi,
            best_index=best_index,
            mark_best=False,
        )
    )

    written += int(
        save_loss_components(
            df=df,
            x_column=x_column,
            x_label=x_label,
            output_path=output_root / "loss_components.png",
            rolling_window=args.rolling_window,
            dpi=args.dpi,
            best_index=best_index,
            mark_best=False,
        )
    )

    for filename, title, y_label, specs, ylim in plot_jobs:
        normalized_ylim = None
        if ylim is not None and ylim[1] is not None:
            normalized_ylim = (float(ylim[0]), float(ylim[1]))

        written += int(
            save_line_plot(
                df=df,
                x_column=x_column,
                x_label=x_label,
                output_path=output_root / filename,
                title=title,
                y_label=y_label,
                series_specs=specs,
                rolling_window=args.rolling_window,
                dpi=args.dpi,
                best_index=best_index,
                mark_best=False,
                ylim=normalized_ylim,
            )
        )

    print(f"\n[DONE] Wrote {written} plot(s) to: {output_root}")
    print("[DONE] No model retraining or inference was performed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[STOPPED] Interrupted by user.", file=sys.stderr)
        sys.exit(130)