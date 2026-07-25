from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DEFAULT_MODEL_OUTCOMES_DIR = PROJECT_ROOT / "model_outcomes"
DEFAULT_MASK_PATH = PROJECT_ROOT / "data" / "ST_FishNet_Features" / "all_vars_train_mask_intersection.npy"
DEFAULT_OUTPUT_DIR = DEFAULT_MODEL_OUTCOMES_DIR / "lightweight" / "main_candidate_comparison"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("test_one_step", "rollout_2024")
CONTINUOUS_METRICS = ("MAE", "RMSE", "R2", "SSIM")
HOTSPOT_METRICS = ("CSI", "F1", "Precision", "Recall", "pred_hotspot_ratio", "target_hotspot_ratio")


@dataclass(frozen=True)
class ModelSpec:
    label: str
    relative_dir: str
    params_m: float
    macs_g: float
    variant: str


MODEL_SPECS = (
    ModelSpec("PredRNN-GPR h64", "checkpoints_predrnn_gpr_final", 13.748, 75.502, "main h64"),
    ModelSpec("PredRNN-GPR h48", "lightweight/predrnn_gpr_h48_scratch", 10.104, 43.002, "candidate h48"),
    ModelSpec("PredRNN-GPR-Lite h32", "lightweight/predrnn_gpr_h32_scratch", 6.597, 19.585, "lite h32"),
    ModelSpec("PredRNN", "checkpoints_predrnn_baseline", 13.596, 74.592, "baseline"),
    ModelSpec("PredRNN-V2", "checkpoints_predrnn_v2_baseline", 24.567, 72.742, "baseline"),
    ModelSpec("PredFormer", "checkpoints_predformer_baseline", 25.489, 125.780, "baseline"),
    ModelSpec("PFGNet", "checkpoints_pfgnet_final", 0.320, 1.936, "baseline"),
    ModelSpec("ExPreCast", "checkpoints_exprecast_final", 0.570, 33.704, "baseline"),
    ModelSpec("SwinLSTM", "checkpoints_swinlstm_baseline", 3.774, 69.033, "baseline"),
    ModelSpec("SeaCast", "checkpoints_seacast_baseline", 12.562, 19.023, "baseline"),
)


def threshold_tag(threshold: float) -> str:
    return f"{threshold:.10f}".rstrip("0").rstrip(".").replace(".", "p")


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        return metrics
    return payload


def squeeze_spatiotemporal(path: Path, mask_shape: Tuple[int, int]) -> np.ndarray:
    array = np.squeeze(np.load(path))
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Expected [T,H,W] after squeeze for {path}, got {array.shape}")
    if tuple(array.shape[-2:]) != tuple(mask_shape):
        raise ValueError(f"Spatial shape mismatch for {path}: {array.shape[-2:]} vs {mask_shape}")
    return array.astype(np.float64)


def compute_hotspot_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    mask_2d: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    if preds.shape != targets.shape:
        raise ValueError(f"Prediction/target shape mismatch: {preds.shape} vs {targets.shape}")

    pred_values = preds[:, mask_2d]
    target_values = targets[:, mask_2d]
    valid = np.isfinite(pred_values) & np.isfinite(target_values)
    pred_values = pred_values[valid]
    target_values = target_values[valid]

    if pred_values.size == 0:
        return {key: 0.0 for key in HOTSPOT_METRICS}

    pred_bin = pred_values >= threshold
    target_bin = target_values >= threshold
    tp = np.sum(pred_bin & target_bin)
    fp = np.sum(pred_bin & ~target_bin)
    fn = np.sum(~pred_bin & target_bin)

    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))
    csi = float(tp / (tp + fp + fn + 1e-8))
    f1 = float(2.0 * precision * recall / (precision + recall + 1e-8))

    return {
        "CSI": csi,
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "pred_hotspot_ratio": float(np.mean(pred_bin)),
        "target_hotspot_ratio": float(np.mean(target_bin)),
    }


def read_seed_continuous_metrics(model_dir: Path, split: str, seed: int) -> Optional[Dict[str, Any]]:
    metrics_path = model_dir / f"seed_{seed}" / f"{split}_metrics.json"
    if not metrics_path.exists():
        return None
    return metric_payload(load_json(metrics_path))


def read_seed_hotspot_metrics(
    model_dir: Path,
    split: str,
    seed: int,
    mask_2d: np.ndarray,
    threshold: float,
) -> Optional[Dict[str, Any]]:
    metrics_path = model_dir / f"seed_{seed}" / f"{split}_metrics_threshold_{threshold_tag(threshold)}.json"
    if metrics_path.exists():
        return metric_payload(load_json(metrics_path))

    preds_path = model_dir / f"seed_{seed}" / f"{split}_preds.npy"
    targets_path = model_dir / f"seed_{seed}" / f"{split}_targets.npy"
    if not (preds_path.exists() and targets_path.exists()):
        return None

    preds = squeeze_spatiotemporal(preds_path, mask_2d.shape)
    targets = squeeze_spatiotemporal(targets_path, mask_2d.shape)
    return compute_hotspot_metrics(preds, targets, mask_2d, threshold)


def mean_std(values: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    cleaned = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(float(value))],
        dtype=np.float64,
    )
    if cleaned.size == 0:
        return None, None
    return float(np.mean(cleaned)), float(np.std(cleaned, ddof=0))


def format_value(mean: Optional[float], std: Optional[float], digits: int = 4) -> str:
    if mean is None:
        return ""
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def collect_rows(
    model_outcomes_dir: Path,
    mask_2d: np.ndarray,
    threshold: float,
    seeds: Sequence[int],
    include_missing: bool,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    h64_macs = MODEL_SPECS[0].macs_g
    h64_params = MODEL_SPECS[0].params_m

    for spec in MODEL_SPECS:
        model_dir = model_outcomes_dir / spec.relative_dir
        seed_dirs = [model_dir / f"seed_{seed}" for seed in seeds]
        has_seed_outputs = any(seed_dir.exists() for seed_dir in seed_dirs)
        if not model_dir.exists() or not has_seed_outputs:
            message = f"Skipped missing model outputs: {spec.label} ({model_dir})"
            warnings.append(message)
            if not include_missing:
                continue

        row: Dict[str, Any] = {
            "Model": spec.label,
            "Variant": spec.variant,
            "ModelDir": str(model_dir),
            "Params_M": spec.params_m,
            "MACs_G": spec.macs_g,
            "Param_ratio_to_h64": spec.params_m / h64_params,
            "Relative_MACs_to_h64": spec.macs_g / h64_macs,
        }

        for split in SPLITS:
            for metric in CONTINUOUS_METRICS:
                values: List[Optional[float]] = []
                for seed in seeds:
                    payload = read_seed_continuous_metrics(model_dir, split, seed)
                    values.append(None if payload is None else payload.get(metric))
                mean, std = mean_std(values)
                row[f"{split}_{metric}_mean"] = mean
                row[f"{split}_{metric}_std"] = std

            for metric in HOTSPOT_METRICS:
                values = []
                for seed in seeds:
                    payload = read_seed_hotspot_metrics(model_dir, split, seed, mask_2d, threshold)
                    values.append(None if payload is None else payload.get(metric))
                mean, std = mean_std(values)
                row[f"{split}_{metric}_mean"] = mean
                row[f"{split}_{metric}_std"] = std

        rows.append(row)

    for split in SPLITS:
        ranked = sorted(
            rows,
            key=lambda item: (
                -(item.get(f"{split}_CSI_mean") if item.get(f"{split}_CSI_mean") is not None else -999.0),
                -(item.get(f"{split}_F1_mean") if item.get(f"{split}_F1_mean") is not None else -999.0),
                item.get(f"{split}_RMSE_mean") if item.get(f"{split}_RMSE_mean") is not None else 999.0,
            ),
        )
        for rank, row in enumerate(ranked, start=1):
            row[f"{split}_hotspot_rank"] = rank

    return rows, warnings


def write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    fields: List[str] = [
        "Model",
        "Variant",
        "ModelDir",
        "Params_M",
        "MACs_G",
        "Param_ratio_to_h64",
        "Relative_MACs_to_h64",
    ]
    for split in SPLITS:
        for metric in (*CONTINUOUS_METRICS, *HOTSPOT_METRICS):
            fields.extend([f"{split}_{metric}_mean", f"{split}_{metric}_std"])
        fields.append(f"{split}_hotspot_rank")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_markdown(rows: Sequence[Dict[str, Any]], path: Path, threshold: float, warnings: Sequence[str]) -> None:
    compact_fields = [
        "Model",
        "Params (M)",
        "MACs (G)",
        "Rel. MACs",
        "One-step RMSE",
        "One-step R2",
        "One-step SSIM",
        "One-step CSI",
        "One-step F1",
        "Rolling RMSE",
        "Rolling R2",
        "Rolling SSIM",
        "Rolling CSI",
        "Rolling F1",
        "Roll rank",
    ]

    compact_rows: List[Dict[str, str]] = []
    for row in rows:
        compact_rows.append(
            {
                "Model": str(row["Model"]),
                "Params (M)": f"{float(row['Params_M']):.2f}",
                "MACs (G)": f"{float(row['MACs_G']):.2f}",
                "Rel. MACs": f"{float(row['Relative_MACs_to_h64']):.3f}",
                "One-step RMSE": format_value(row.get("test_one_step_RMSE_mean"), row.get("test_one_step_RMSE_std")),
                "One-step R2": format_value(row.get("test_one_step_R2_mean"), row.get("test_one_step_R2_std")),
                "One-step SSIM": format_value(row.get("test_one_step_SSIM_mean"), row.get("test_one_step_SSIM_std")),
                "One-step CSI": format_value(row.get("test_one_step_CSI_mean"), row.get("test_one_step_CSI_std")),
                "One-step F1": format_value(row.get("test_one_step_F1_mean"), row.get("test_one_step_F1_std")),
                "Rolling RMSE": format_value(row.get("rollout_2024_RMSE_mean"), row.get("rollout_2024_RMSE_std")),
                "Rolling R2": format_value(row.get("rollout_2024_R2_mean"), row.get("rollout_2024_R2_std")),
                "Rolling SSIM": format_value(row.get("rollout_2024_SSIM_mean"), row.get("rollout_2024_SSIM_std")),
                "Rolling CSI": format_value(row.get("rollout_2024_CSI_mean"), row.get("rollout_2024_CSI_std")),
                "Rolling F1": format_value(row.get("rollout_2024_F1_mean"), row.get("rollout_2024_F1_std")),
                "Roll rank": str(row.get("rollout_2024_hotspot_rank", "")),
            }
        )

    compact_rows.sort(key=lambda item: int(item["Roll rank"]) if item["Roll rank"] else 999)
    by_model = {str(row["Model"]): row for row in rows}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# PredRNN-GPR lightweight comparison (threshold={threshold:.4f})\n\n")
        f.write("Metrics are mean +/- SD over seeds. CSI/F1 are evaluated at the normalized hotspot threshold.\n\n")

        if warnings:
            f.write("## Warnings\n\n")
            for warning in warnings:
                f.write(f"- {warning}\n")
            f.write("\n")

        f.write("| " + " | ".join(compact_fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(compact_fields)) + " |\n")
        for row in compact_rows:
            f.write("| " + " | ".join(row[field] for field in compact_fields) + " |\n")

        if "PredRNN-GPR h64" in by_model:
            h64 = by_model["PredRNN-GPR h64"]
            for candidate in ("PredRNN-GPR h48", "PredRNN-GPR-Lite h32"):
                if candidate not in by_model:
                    continue
                cand = by_model[candidate]
                f.write(f"\n## {candidate} vs PredRNN-GPR h64\n\n")
                f.write("| Split | Metric | h64 | candidate | Delta | Relative change |\n")
                f.write("| --- | --- | --- | --- | --- | --- |\n")
                for split, split_label in (("test_one_step", "one-step"), ("rollout_2024", "rolling")):
                    for metric in ("RMSE", "R2", "SSIM", "CSI", "F1"):
                        base = h64.get(f"{split}_{metric}_mean")
                        value = cand.get(f"{split}_{metric}_mean")
                        if base is None or value is None:
                            continue
                        rel = (float(value) - float(base)) / float(base) * 100.0 if float(base) else math.nan
                        f.write(
                            f"| {split_label} | {metric} | {float(base):.4f} | {float(value):.4f} | "
                            f"{float(value) - float(base):+.4f} | {rel:+.2f}% |\n"
                        )


def parse_seeds(raw: str) -> Tuple[int, ...]:
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PredRNN-GPR h64/h48/h32 against baseline outputs.")
    parser.add_argument("--model-outcomes-dir", type=Path, default=DEFAULT_MODEL_OUTCOMES_DIR)
    parser.add_argument("--mask-path", type=Path, default=DEFAULT_MASK_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threshold", type=float, default=0.3175)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--include-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {args.mask_path}")
    if not args.model_outcomes_dir.exists():
        raise FileNotFoundError(f"Model outcomes dir not found: {args.model_outcomes_dir}")

    seeds = parse_seeds(args.seeds)
    mask_2d = np.load(args.mask_path).astype(bool)
    rows, warnings = collect_rows(
        model_outcomes_dir=args.model_outcomes_dir,
        mask_2d=mask_2d,
        threshold=float(args.threshold),
        seeds=seeds,
        include_missing=bool(args.include_missing),
    )

    if not rows:
        raise RuntimeError("No model rows were collected.")

    tag = threshold_tag(float(args.threshold))
    csv_path = args.output_dir / f"predrnn_gpr_lightweight_comparison_threshold_{tag}.csv"
    md_path = args.output_dir / f"predrnn_gpr_lightweight_comparison_threshold_{tag}.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, float(args.threshold), warnings)

    for warning in warnings:
        print(f"[WARN] {warning}", file=sys.stderr)
    print(f"[OK] CSV saved: {csv_path}")
    print(f"[OK] Markdown saved: {md_path}")


if __name__ == "__main__":
    main()
