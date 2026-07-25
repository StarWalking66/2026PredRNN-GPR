from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "sigma_sensitivity"
DEFAULT_OUTCOMES_ROOT = PROJECT_ROOT / "model_outcomes" / "sigma_sensitivity"
DEFAULT_OUTPUT_DIR = DEFAULT_OUTCOMES_ROOT / "summary"
DEFAULT_CHECKPOINT_DIR_NAME = "checkpoints_predrnn_gpr_final"
DEFAULT_TARGET_HOTSPOT_RATIO = 0.20
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("test_one_step", "rollout_2024")
METRICS = (
    "MAE",
    "MSE",
    "RMSE",
    "R2",
    "SSIM",
    "CSI",
    "F1",
    "Precision",
    "Recall",
    "pred_hotspot_ratio",
    "target_hotspot_ratio",
)
COMPACT_METRICS = ("MAE", "RMSE", "R2", "SSIM", "CSI", "F1", "pred_hotspot_ratio", "target_hotspot_ratio")


def threshold_tag(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".").replace("-", "neg_").replace(".", "p")


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def parse_seed_list(raw: str) -> List[int]:
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    return seeds or list(DEFAULT_SEEDS)


def parse_sigma_from_name(name: str) -> float:
    if not name.startswith("sigma_"):
        raise ValueError(f"Expected sigma directory name, got {name}")
    return float(name.replace("sigma_", "").replace("neg_", "-").replace("p", "."))


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_spatiotemporal(array: np.ndarray) -> np.ndarray:
    array = np.squeeze(array)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Expected array to become [T,H,W] after squeeze, got {array.shape}")
    return array.astype(np.float64, copy=False)


def expand_mask(mask_2d: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    mask = mask_2d.astype(bool)
    while mask.ndim < len(shape):
        mask = np.expand_dims(mask, axis=0)
    return np.broadcast_to(mask, shape)


def valid_values(array: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    arr = normalize_spatiotemporal(array)
    valid_mask = expand_mask(mask_2d, arr.shape)
    values = arr[valid_mask]
    return values[np.isfinite(values)]


def load_train_99p(data_dir: Path) -> Tuple[float, Dict[str, Any]]:
    params_path = data_dir / "ais_norm_params.npy"
    if not params_path.exists():
        raise FileNotFoundError(f"Missing AIS normalization params: {params_path}")
    params = np.load(params_path, allow_pickle=True).item()
    return float(params["train_99p"]), dict(params)


def compute_target_ratio_threshold(data_dir: Path, mask_2d: np.ndarray, target_ratio: float) -> Tuple[float, float]:
    val_path = data_dir / "ais_val.npy"
    if not val_path.exists():
        raise FileNotFoundError(f"Missing validation AIS target file: {val_path}")
    values = valid_values(np.load(val_path), mask_2d)
    if values.size == 0:
        raise RuntimeError(f"No valid AIS validation values found in {val_path}")
    threshold = float(np.quantile(values, 1.0 - target_ratio))
    actual_ratio = float(np.mean(values >= threshold))
    return threshold, actual_ratio


def find_selection_json(sigma_outcome_dir: Path) -> Optional[Path]:
    selection_dir = sigma_outcome_dir / "threshold_selection"
    candidates = sorted(selection_dir.glob("*_selection.json"))
    if not candidates:
        return None
    latest = [path for path in candidates if "latest" in path.name]
    if latest:
        return sorted(latest, key=lambda path: path.stat().st_mtime)[-1]
    return sorted(candidates, key=lambda path: path.stat().st_mtime)[-1]


def resolve_threshold(
    data_dir: Path,
    sigma_outcome_dir: Path,
    mask_2d: np.ndarray,
    target_ratio: float,
    force_target_ratio: bool,
) -> Dict[str, Any]:
    selection_path = None if force_target_ratio else find_selection_json(sigma_outcome_dir)
    if selection_path is not None:
        payload = load_json(selection_path)
        selection = payload.get("selection", payload)
        threshold_norm = float(selection["best_threshold_norm"])
        return {
            "threshold_norm": threshold_norm,
            "validation_target_hotspot_ratio": float(selection.get("target_hotspot_ratio", target_ratio)),
            "validation_actual_target_hotspot_ratio": float(selection.get("best_row", {}).get("target_hotspot_ratio_mean", math.nan)),
            "threshold_source": "threshold_selection_json",
            "threshold_selection_json": str(selection_path),
            "selection_metric": selection.get("selection_metric", ""),
        }

    threshold_norm, actual_ratio = compute_target_ratio_threshold(data_dir, mask_2d, target_ratio)
    return {
        "threshold_norm": threshold_norm,
        "validation_target_hotspot_ratio": float(target_ratio),
        "validation_actual_target_hotspot_ratio": actual_ratio,
        "threshold_source": "validation_target_hotspot_ratio_quantile",
        "threshold_selection_json": "",
        "selection_metric": "TARGET_HOTSPOT_RATIO",
    }


def compute_metrics(preds: np.ndarray, targets: np.ndarray, mask_2d: np.ndarray, threshold: float) -> Dict[str, float]:
    preds_3d = normalize_spatiotemporal(preds)
    targets_3d = normalize_spatiotemporal(targets)
    if preds_3d.shape != targets_3d.shape:
        raise ValueError(f"Pred/target shape mismatch: {preds_3d.shape} vs {targets_3d.shape}")

    valid_mask = expand_mask(mask_2d, preds_3d.shape)
    p = preds_3d[valid_mask]
    t = targets_3d[valid_mask]
    finite = np.isfinite(p) & np.isfinite(t)
    p = p[finite]
    t = t[finite]
    if p.size == 0:
        return {metric: 0.0 for metric in METRICS}

    diff = p - t
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2) + 1e-8)
    r2 = float(1.0 - ss_res / ss_tot)

    mu_x = float(np.mean(p))
    mu_y = float(np.mean(t))
    var_x = float(np.var(p))
    var_y = float(np.var(t))
    cov_xy = float(np.mean((p - mu_x) * (t - mu_y)))
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = float(((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))

    pred_bin = p >= threshold
    target_bin = t >= threshold
    tp = float(np.sum(pred_bin & target_bin))
    fp = float(np.sum(pred_bin & ~target_bin))
    fn = float(np.sum(~pred_bin & target_bin))
    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))
    f1 = float(2.0 * precision * recall / (precision + recall + 1e-8))
    csi = float(tp / (tp + fp + fn + 1e-8))

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "SSIM": ssim,
        "CSI": csi,
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "pred_hotspot_ratio": float(np.mean(pred_bin)),
        "target_hotspot_ratio": float(np.mean(target_bin)),
    }


def aggregate_metric_rows(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for metric in METRICS:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        result[f"{metric}_mean"] = float(np.mean(values))
        result[f"{metric}_std"] = float(np.std(values, ddof=0))
    return result


def summarize_training_metadata(checkpoint_dir: Path) -> Dict[str, float]:
    summary_path = checkpoint_dir / "summary_all.json"
    if not summary_path.exists():
        return {}
    aggregated = load_json(summary_path).get("aggregated", {})
    return {
        "best_val_loss_mean": float(aggregated.get("best_val_loss_mean", math.nan)),
        "best_val_loss_std": float(aggregated.get("best_val_loss_std", math.nan)),
        "best_epoch_mean": float(aggregated.get("best_epoch_mean", math.nan)),
        "best_epoch_std": float(aggregated.get("best_epoch_std", math.nan)),
    }


def discover_sigma_dirs(outcomes_root: Path) -> List[Path]:
    return sorted([path for path in outcomes_root.glob("sigma_*") if path.is_dir()], key=lambda path: parse_sigma_from_name(path.name))


def summarize_sigma(
    sigma_outcome_dir: Path,
    data_root: Path,
    checkpoint_dir_name: str,
    seeds: Sequence[int],
    target_ratio: float,
    force_target_ratio: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sigma = parse_sigma_from_name(sigma_outcome_dir.name)
    data_dir = data_root / sigma_outcome_dir.name / "ST_FishNet_Features"
    checkpoint_dir = sigma_outcome_dir / checkpoint_dir_name
    mask_path = data_dir / "all_vars_train_mask_intersection.npy"
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing mask for {sigma_outcome_dir.name}: {mask_path}")
    mask_2d = np.load(mask_path).astype(bool)

    train_99p, params = load_train_99p(data_dir)
    threshold_info = resolve_threshold(data_dir, sigma_outcome_dir, mask_2d, target_ratio, force_target_ratio)
    threshold_norm = float(threshold_info["threshold_norm"])
    threshold_hours = float(threshold_norm * train_99p)

    split_seed_metrics: Dict[str, List[Dict[str, float]]] = {split: [] for split in SPLITS}
    seed_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        seed_dir = checkpoint_dir / f"seed_{seed}"
        if not seed_dir.exists():
            continue
        row: Dict[str, Any] = {"sigma": sigma, "sigma_tag": sigma_outcome_dir.name, "seed": seed}
        for split in SPLITS:
            preds_path = seed_dir / f"{split}_preds.npy"
            targets_path = seed_dir / f"{split}_targets.npy"
            if not (preds_path.exists() and targets_path.exists()):
                raise FileNotFoundError(f"Missing prediction/target files for {sigma_outcome_dir.name} seed {seed} split {split}")
            metrics = compute_metrics(np.load(preds_path), np.load(targets_path), mask_2d, threshold_norm)
            split_seed_metrics[split].append(metrics)
            for metric, value in metrics.items():
                row[f"{split}_{metric}"] = float(value)
        seed_rows.append(row)

    if not seed_rows:
        raise RuntimeError(f"No seed outputs found under {checkpoint_dir}")

    summary: Dict[str, Any] = {
        "sigma": sigma,
        "sigma_tag": sigma_outcome_dir.name,
        "num_seeds": len(seed_rows),
        "data_dir": str(data_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "train_99p_hours_per_day": train_99p,
        "smoothing_sigma_from_params": float(params.get("smoothing_sigma", sigma)),
        "threshold_norm": threshold_norm,
        "threshold_hours_per_day": threshold_hours,
    }
    summary.update(threshold_info)
    summary.update(summarize_training_metadata(checkpoint_dir))

    for split, metric_rows in split_seed_metrics.items():
        aggregated = aggregate_metric_rows(metric_rows)
        for key, value in aggregated.items():
            summary[f"{split}_{key}"] = value

    return summary, seed_rows


def format_mean_std(row: Dict[str, Any], key_prefix: str, digits: int) -> str:
    mean = row.get(f"{key_prefix}_mean")
    std = row.get(f"{key_prefix}_std")
    if mean is None or std is None:
        return ""
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def build_compact_rows(summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compact_rows: List[Dict[str, Any]] = []
    for row in summary_rows:
        compact: Dict[str, Any] = {
            "sigma": row["sigma"],
            "c99_hours_per_day": round(float(row["train_99p_hours_per_day"]), 4),
            "threshold_norm": round(float(row["threshold_norm"]), 4),
            "threshold_hours_per_day": round(float(row["threshold_hours_per_day"]), 4),
            "validation_target_hotspot_ratio": round(float(row["validation_target_hotspot_ratio"]), 4),
            "validation_actual_target_hotspot_ratio": round(float(row["validation_actual_target_hotspot_ratio"]), 4),
            "num_seeds": int(row["num_seeds"]),
        }
        for split in SPLITS:
            for metric in COMPACT_METRICS:
                digits = 4 if metric not in {"R2", "SSIM", "CSI", "F1", "pred_hotspot_ratio", "target_hotspot_ratio"} else 3
                compact[f"{split}_{metric}"] = format_mean_std(row, f"{split}_{metric}", digits)
        compact_rows.append(compact)
    return compact_rows


def build_markdown_table(compact_rows: Sequence[Dict[str, Any]]) -> str:
    columns = [
        "sigma",
        "c99_hours_per_day",
        "threshold_norm",
        "threshold_hours_per_day",
        "rollout_2024_MAE",
        "rollout_2024_RMSE",
        "rollout_2024_R2",
        "rollout_2024_SSIM",
        "rollout_2024_CSI",
        "rollout_2024_F1",
        "rollout_2024_pred_hotspot_ratio",
        "rollout_2024_target_hotspot_ratio",
    ]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in compact_rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize PredRNN-GPR AIS sigma sensitivity experiments.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Root containing sigma_*/ST_FishNet_Features directories.")
    parser.add_argument("--outcomes-root", default=str(DEFAULT_OUTCOMES_ROOT), help="Root containing sigma_* checkpoint directories.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for summary CSV/JSON/Markdown outputs.")
    parser.add_argument("--checkpoint-dir-name", default=DEFAULT_CHECKPOINT_DIR_NAME, help="Checkpoint directory name under each sigma folder.")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="Comma-separated seeds to summarize.")
    parser.add_argument("--target-hotspot-ratio", type=float, default=DEFAULT_TARGET_HOTSPOT_RATIO, help="Validation target hotspot-area ratio used if no threshold-selection JSON is present.")
    parser.add_argument("--force-target-ratio-threshold", action="store_true", help="Ignore threshold_selection JSON and always select threshold from validation target hotspot-area ratio.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = resolve_path(args.data_root)
    outcomes_root = resolve_path(args.outcomes_root)
    output_dir = resolve_path(args.output_dir)
    seeds = parse_seed_list(args.seeds)

    sigma_dirs = discover_sigma_dirs(outcomes_root)
    if not sigma_dirs:
        raise FileNotFoundError(f"No sigma_* directories found under {outcomes_root}")

    summary_rows: List[Dict[str, Any]] = []
    all_seed_rows: List[Dict[str, Any]] = []
    for sigma_dir in sigma_dirs:
        summary, seed_rows = summarize_sigma(
            sigma_outcome_dir=sigma_dir,
            data_root=data_root,
            checkpoint_dir_name=args.checkpoint_dir_name,
            seeds=seeds,
            target_ratio=args.target_hotspot_ratio,
            force_target_ratio=args.force_target_ratio_threshold,
        )
        summary_rows.append(summary)
        all_seed_rows.extend(seed_rows)

    compact_rows = build_compact_rows(summary_rows)
    tag = f"target_ratio_{threshold_tag(args.target_hotspot_ratio)}"
    full_csv = output_dir / f"sigma_sensitivity_summary_{tag}.csv"
    compact_csv = output_dir / f"sigma_sensitivity_compact_{tag}.csv"
    seed_csv = output_dir / f"sigma_sensitivity_seed_metrics_{tag}.csv"
    json_path = output_dir / f"sigma_sensitivity_summary_{tag}.json"
    md_path = output_dir / f"sigma_sensitivity_rollout_table_{tag}.md"

    write_csv(full_csv, summary_rows)
    write_csv(compact_csv, compact_rows)
    write_csv(seed_csv, all_seed_rows)
    write_json(json_path, {"summary": summary_rows, "seed_metrics": all_seed_rows})
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown_table(compact_rows), encoding="utf-8")

    print(f"[OK] Full summary: {full_csv}")
    print(f"[OK] Compact table: {compact_csv}")
    print(f"[OK] Per-seed metrics: {seed_csv}")
    print(f"[OK] JSON: {json_path}")
    print(f"[OK] Markdown rollout table: {md_path}")
    print(build_markdown_table(compact_rows))


if __name__ == "__main__":
    main()
