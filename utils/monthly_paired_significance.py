from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ST_FishNet_Features"
DEFAULT_MASK_PATH = DEFAULT_DATA_DIR / "all_vars_train_mask_intersection.npy"
DEFAULT_OURS_DIR = PROJECT_ROOT / "model_outcomes" / "checkpoints_predrnn_gpr_final"
DEFAULT_BASELINE_DIR = PROJECT_ROOT / "model_outcomes" / "checkpoints_predrnn_baseline"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model_outcomes" / "statistical_tests"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("test_one_step", "rollout_2024")
METRIC_DIRECTIONS = {
    "MAE": "lower",
    "MSE": "lower",
    "RMSE": "lower",
    "R2": "higher",
    "SSIM": "higher",
    "CSI": "higher",
    "F1": "higher",
    "Precision": "higher",
    "Recall": "higher",
    "pred_hotspot_ratio": "target_match",
    "target_hotspot_ratio": "target_match",
}
PRIMARY_METRICS = ("MAE", "RMSE", "R2", "SSIM", "CSI", "F1")


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def parse_seed_list(raw: str) -> List[int]:
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    return seeds or list(DEFAULT_SEEDS)


def threshold_tag(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".").replace("-", "neg_").replace(".", "p")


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


def normalize_array(array: np.ndarray) -> np.ndarray:
    array = np.squeeze(array)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Expected [T,H,W] after squeeze, got {array.shape}")
    return array.astype(np.float64, copy=False)


def expand_mask(mask_2d: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    mask = mask_2d.astype(bool)
    while mask.ndim < len(shape):
        mask = np.expand_dims(mask, axis=0)
    return np.broadcast_to(mask, shape)


def compute_spatial_metrics(pred_frame: np.ndarray, target_frame: np.ndarray, mask_2d: np.ndarray, threshold: float) -> Dict[str, float]:
    if pred_frame.shape != target_frame.shape:
        raise ValueError(f"Pred/target frame shape mismatch: {pred_frame.shape} vs {target_frame.shape}")
    p = pred_frame[mask_2d].astype(np.float64)
    t = target_frame[mask_2d].astype(np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if p.size == 0:
        return {metric: 0.0 for metric in METRIC_DIRECTIONS}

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


def compute_spatiotemporal_metrics(preds: np.ndarray, targets: np.ndarray, mask_2d: np.ndarray, threshold: float) -> Dict[str, float]:
    preds_3d = normalize_array(preds)
    targets_3d = normalize_array(targets)
    if preds_3d.shape != targets_3d.shape:
        raise ValueError(f"Pred/target shape mismatch: {preds_3d.shape} vs {targets_3d.shape}")
    valid_mask = expand_mask(mask_2d, preds_3d.shape)
    p = preds_3d[valid_mask].astype(np.float64)
    t = targets_3d[valid_mask].astype(np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if p.size == 0:
        return {metric: 0.0 for metric in METRIC_DIRECTIONS}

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


def load_month_labels(data_dir: Path, horizon: int) -> List[str]:
    time_path = data_dir / "ais_time_test.npy"
    if time_path.exists():
        values = np.load(time_path).astype("datetime64[M]")
        labels = [str(value) for value in values[:horizon]]
        if len(labels) == horizon:
            return labels
    return [f"month_{idx + 1:02d}" for idx in range(horizon)]


def load_seed_arrays(model_dir: Path, split: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    seed_dir = model_dir / f"seed_{seed}"
    preds_path = seed_dir / f"{split}_preds.npy"
    targets_path = seed_dir / f"{split}_targets.npy"
    if not (preds_path.exists() and targets_path.exists()):
        raise FileNotFoundError(f"Missing {split} arrays for seed {seed}: {seed_dir}")
    return normalize_array(np.load(preds_path)), normalize_array(np.load(targets_path))


def compute_monthly_seed_metrics(
    model_dir: Path,
    label: str,
    split: str,
    seeds: Sequence[int],
    mask_2d: np.ndarray,
    threshold: float,
    month_labels: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    seed_rows: List[Dict[str, Any]] = []
    metric_by_month: Dict[int, Dict[str, List[float]]] = {}

    expected_horizon = len(month_labels)
    for seed in seeds:
        preds, targets = load_seed_arrays(model_dir, split, seed)
        if preds.shape != targets.shape:
            raise ValueError(f"{label} seed {seed} {split}: shape mismatch {preds.shape} vs {targets.shape}")
        if preds.shape[0] != expected_horizon:
            raise ValueError(f"{label} seed {seed} {split}: expected {expected_horizon} months, got {preds.shape[0]}")

        for month_idx in range(expected_horizon):
            metrics = compute_spatial_metrics(preds[month_idx], targets[month_idx], mask_2d, threshold)
            metric_by_month.setdefault(month_idx, {metric: [] for metric in metrics})
            for metric, value in metrics.items():
                metric_by_month[month_idx][metric].append(float(value))
            row: Dict[str, Any] = {
                "model_label": label,
                "model_dir": str(model_dir),
                "split": split,
                "seed": int(seed),
                "month_index": month_idx + 1,
                "month_label": month_labels[month_idx],
            }
            row.update(metrics)
            seed_rows.append(row)

    monthly_rows: List[Dict[str, Any]] = []
    for month_idx in range(expected_horizon):
        row = {
            "model_label": label,
            "model_dir": str(model_dir),
            "split": split,
            "month_index": month_idx + 1,
            "month_label": month_labels[month_idx],
            "num_seeds": int(len(seeds)),
        }
        for metric, values in metric_by_month[month_idx].items():
            arr = np.asarray(values, dtype=np.float64)
            row[f"{metric}_mean"] = float(np.mean(arr))
            row[f"{metric}_std"] = float(np.std(arr, ddof=0))
        monthly_rows.append(row)
    return monthly_rows, seed_rows


def compute_pooled_seed_metrics(
    model_dir: Path,
    label: str,
    split: str,
    seeds: Sequence[int],
    mask_2d: np.ndarray,
    threshold: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        preds, targets = load_seed_arrays(model_dir, split, seed)
        metrics = compute_spatiotemporal_metrics(preds, targets, mask_2d, threshold)
        row: Dict[str, Any] = {
            "model_label": label,
            "model_dir": str(model_dir),
            "split": split,
            "seed": int(seed),
            "pair_label": f"seed_{seed}",
        }
        row.update(metrics)
        rows.append(row)
    return rows


def try_scipy_tests(improvement: np.ndarray) -> Dict[str, float]:
    try:
        from scipy import stats
    except Exception:
        return {
            "paired_t_stat": float("nan"),
            "paired_t_p_two_sided": float("nan"),
            "paired_t_p_expected_direction": float("nan"),
            "wilcoxon_stat": float("nan"),
            "wilcoxon_p_two_sided": float("nan"),
            "wilcoxon_p_expected_direction": float("nan"),
            "shapiro_p": float("nan"),
        }

    t_res_two = stats.ttest_1samp(improvement, 0.0, alternative="two-sided")
    t_res_greater = stats.ttest_1samp(improvement, 0.0, alternative="greater")

    try:
        w_two = stats.wilcoxon(improvement, zero_method="wilcox", alternative="two-sided", method="auto")
        w_greater = stats.wilcoxon(improvement, zero_method="wilcox", alternative="greater", method="auto")
        wilcoxon_stat = float(w_two.statistic)
        wilcoxon_two = float(w_two.pvalue)
        wilcoxon_greater = float(w_greater.pvalue)
    except ValueError:
        wilcoxon_stat = float("nan")
        wilcoxon_two = float("nan")
        wilcoxon_greater = float("nan")

    try:
        shapiro_p = float(stats.shapiro(improvement).pvalue) if improvement.size >= 3 else float("nan")
    except Exception:
        shapiro_p = float("nan")

    return {
        "paired_t_stat": float(t_res_two.statistic),
        "paired_t_p_two_sided": float(t_res_two.pvalue),
        "paired_t_p_expected_direction": float(t_res_greater.pvalue),
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p_two_sided": wilcoxon_two,
        "wilcoxon_p_expected_direction": wilcoxon_greater,
        "shapiro_p": shapiro_p,
    }


def paired_t_ci(values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    try:
        from scipy import stats
    except Exception:
        mean = float(np.mean(values))
        sem = float(np.std(values, ddof=1) / np.sqrt(values.size))
        critical = 1.96
        return mean - critical * sem, mean + critical * sem

    mean = float(np.mean(values))
    sem = float(stats.sem(values))
    low, high = stats.t.interval(confidence, values.size - 1, loc=mean, scale=sem)
    return float(low), float(high)


def bootstrap_ci(values: np.ndarray, rng_seed: int, n_bootstrap: int = 10000, alpha: float = 0.05) -> Tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(rng_seed)
    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    sample_means = values[indices].mean(axis=1)
    low, high = np.quantile(sample_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def paired_test_rows(
    ours_monthly: Sequence[Dict[str, Any]],
    baseline_monthly: Sequence[Dict[str, Any]],
    ours_label: str,
    baseline_label: str,
    threshold: float,
    n_bootstrap: int,
    alpha: float,
) -> List[Dict[str, Any]]:
    baseline_map = {(row["split"], row["month_index"]): row for row in baseline_monthly}
    rows: List[Dict[str, Any]] = []

    for ours_row in ours_monthly:
        split = str(ours_row["split"])
        month_index = int(ours_row["month_index"])
        baseline_row = baseline_map[(split, month_index)]
        for metric, direction in METRIC_DIRECTIONS.items():
            if direction == "target_match":
                continue
            ours_value = float(ours_row[f"{metric}_mean"])
            baseline_value = float(baseline_row[f"{metric}_mean"])

            row = next((item for item in rows if item["split"] == split and item["metric"] == metric), None)
            if row is None:
                row = {
                    "ours_label": ours_label,
                    "baseline_label": baseline_label,
                    "split": split,
                    "metric": metric,
                    "better_direction": direction,
                    "threshold_norm": float(threshold),
                    "n_months": 0,
                    "_ours_values": [],
                    "_baseline_values": [],
                    "_month_labels": [],
                }
                rows.append(row)

            if direction == "lower":
                improvement = baseline_value - ours_value
                raw_diff = ours_value - baseline_value
            else:
                improvement = ours_value - baseline_value
                raw_diff = ours_value - baseline_value

            row["_ours_values"].append(ours_value)
            row["_baseline_values"].append(baseline_value)
            row["_month_labels"].append(ours_row["month_label"])
            row.setdefault("_raw_diffs", []).append(raw_diff)
            row.setdefault("_improvements", []).append(improvement)
            row["n_months"] += 1

    final_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        ours_values = np.asarray(row.pop("_ours_values"), dtype=np.float64)
        baseline_values = np.asarray(row.pop("_baseline_values"), dtype=np.float64)
        raw_diffs = np.asarray(row.pop("_raw_diffs"), dtype=np.float64)
        improvements = np.asarray(row.pop("_improvements"), dtype=np.float64)
        month_labels = row.pop("_month_labels")

        tests = try_scipy_tests(improvements)
        raw_diff_t_ci_low, raw_diff_t_ci_high = paired_t_ci(raw_diffs, confidence=1.0 - alpha)
        improvement_t_ci_low, improvement_t_ci_high = paired_t_ci(improvements, confidence=1.0 - alpha)
        ci_low, ci_high = bootstrap_ci(improvements, rng_seed=2026 + idx, n_bootstrap=n_bootstrap, alpha=alpha)
        sd_improvement = float(np.std(improvements, ddof=1)) if improvements.size > 1 else float("nan")
        cohen_dz = float(np.mean(improvements) / sd_improvement) if sd_improvement and np.isfinite(sd_improvement) else float("nan")

        final = dict(row)
        final.update(
            {
                "month_labels": list(month_labels),
                "ours_month_mean": float(np.mean(ours_values)),
                "baseline_month_mean": float(np.mean(baseline_values)),
                "mean_raw_diff_ours_minus_baseline": float(np.mean(raw_diffs)),
                "raw_diff_t_ci_low": raw_diff_t_ci_low,
                "raw_diff_t_ci_high": raw_diff_t_ci_high,
                "mean_improvement_positive_is_ours_better": float(np.mean(improvements)),
                "improvement_t_ci_low": improvement_t_ci_low,
                "improvement_t_ci_high": improvement_t_ci_high,
                "median_improvement_positive_is_ours_better": float(np.median(improvements)),
                "improvement_bootstrap_ci_low": ci_low,
                "improvement_bootstrap_ci_high": ci_high,
                "cohen_dz": cohen_dz,
                "months_ours_better": int(np.sum(improvements > 0)),
                "months_tied": int(np.sum(np.isclose(improvements, 0.0))),
                "months_baseline_better": int(np.sum(improvements < 0)),
            }
        )
        final.update(tests)
        final["significant_t_two_sided_0p05"] = bool(final["paired_t_p_two_sided"] < alpha) if np.isfinite(final["paired_t_p_two_sided"]) else False
        final["significant_wilcoxon_two_sided_0p05"] = bool(final["wilcoxon_p_two_sided"] < alpha) if np.isfinite(final["wilcoxon_p_two_sided"]) else False
        final["significant_expected_direction_0p05"] = (
            bool(final["paired_t_p_expected_direction"] < alpha and final["wilcoxon_p_expected_direction"] < alpha)
            if np.isfinite(final["paired_t_p_expected_direction"]) and np.isfinite(final["wilcoxon_p_expected_direction"])
            else False
        )
        final_rows.append(final)

    return final_rows


def metric_value(row: Dict[str, Any], metric: str) -> float:
    if metric in row:
        return float(row[metric])
    return float(row[f"{metric}_mean"])


def paired_test_rows_generic(
    ours_rows: Sequence[Dict[str, Any]],
    baseline_rows: Sequence[Dict[str, Any]],
    ours_label: str,
    baseline_label: str,
    threshold: float,
    n_bootstrap: int,
    alpha: float,
    pairing_dimension: str,
    pair_key_fields: Sequence[str],
    pair_label_field: str,
) -> List[Dict[str, Any]]:
    baseline_map = {tuple(row[field] for field in pair_key_fields): row for row in baseline_rows}
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for ours_row in ours_rows:
        key = tuple(ours_row[field] for field in pair_key_fields)
        baseline_row = baseline_map.get(key)
        if baseline_row is None:
            continue
        split = str(ours_row["split"])
        pair_label = str(ours_row[pair_label_field])

        for metric, direction in METRIC_DIRECTIONS.items():
            if direction == "target_match":
                continue
            group_key = (split, metric)
            row = grouped.get(group_key)
            if row is None:
                row = {
                    "ours_label": ours_label,
                    "baseline_label": baseline_label,
                    "pairing_dimension": pairing_dimension,
                    "split": split,
                    "metric": metric,
                    "better_direction": direction,
                    "threshold_norm": float(threshold),
                    "_ours_values": [],
                    "_baseline_values": [],
                    "_pair_labels": [],
                    "_raw_diffs": [],
                    "_improvements": [],
                }
                grouped[group_key] = row

            ours_value = metric_value(ours_row, metric)
            baseline_value = metric_value(baseline_row, metric)
            raw_diff = ours_value - baseline_value
            improvement = baseline_value - ours_value if direction == "lower" else raw_diff

            row["_ours_values"].append(ours_value)
            row["_baseline_values"].append(baseline_value)
            row["_pair_labels"].append(pair_label)
            row["_raw_diffs"].append(raw_diff)
            row["_improvements"].append(improvement)

    final_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(grouped.values()):
        ours_values = np.asarray(row.pop("_ours_values"), dtype=np.float64)
        baseline_values = np.asarray(row.pop("_baseline_values"), dtype=np.float64)
        raw_diffs = np.asarray(row.pop("_raw_diffs"), dtype=np.float64)
        improvements = np.asarray(row.pop("_improvements"), dtype=np.float64)
        pair_labels = row.pop("_pair_labels")

        tests = try_scipy_tests(improvements)
        raw_diff_t_ci_low, raw_diff_t_ci_high = paired_t_ci(raw_diffs, confidence=1.0 - alpha)
        improvement_t_ci_low, improvement_t_ci_high = paired_t_ci(improvements, confidence=1.0 - alpha)
        ci_low, ci_high = bootstrap_ci(improvements, rng_seed=2026 + idx, n_bootstrap=n_bootstrap, alpha=alpha)
        sd_improvement = float(np.std(improvements, ddof=1)) if improvements.size > 1 else float("nan")
        cohen_dz = float(np.mean(improvements) / sd_improvement) if sd_improvement and np.isfinite(sd_improvement) else float("nan")

        final = dict(row)
        final.update(
            {
                "n_pairs": int(improvements.size),
                "pair_labels": list(pair_labels),
                "ours_pair_mean": float(np.mean(ours_values)),
                "baseline_pair_mean": float(np.mean(baseline_values)),
                "mean_raw_diff_ours_minus_baseline": float(np.mean(raw_diffs)),
                "raw_diff_t_ci_low": raw_diff_t_ci_low,
                "raw_diff_t_ci_high": raw_diff_t_ci_high,
                "mean_improvement_positive_is_ours_better": float(np.mean(improvements)),
                "improvement_t_ci_low": improvement_t_ci_low,
                "improvement_t_ci_high": improvement_t_ci_high,
                "median_improvement_positive_is_ours_better": float(np.median(improvements)),
                "improvement_bootstrap_ci_low": ci_low,
                "improvement_bootstrap_ci_high": ci_high,
                "cohen_dz": cohen_dz,
                "pairs_ours_better": int(np.sum(improvements > 0)),
                "pairs_tied": int(np.sum(np.isclose(improvements, 0.0))),
                "pairs_baseline_better": int(np.sum(improvements < 0)),
            }
        )
        final.update(tests)
        final["significant_t_two_sided_0p05"] = bool(final["paired_t_p_two_sided"] < alpha) if np.isfinite(final["paired_t_p_two_sided"]) else False
        final["significant_wilcoxon_two_sided_0p05"] = bool(final["wilcoxon_p_two_sided"] < alpha) if np.isfinite(final["wilcoxon_p_two_sided"]) else False
        final["significant_expected_direction_0p05"] = (
            bool(final["paired_t_p_expected_direction"] < alpha and final["wilcoxon_p_expected_direction"] < alpha)
            if np.isfinite(final["paired_t_p_expected_direction"]) and np.isfinite(final["wilcoxon_p_expected_direction"])
            else False
        )
        final_rows.append(final)

    return final_rows


def build_combined_monthly_rows(ours_rows: Sequence[Dict[str, Any]], baseline_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline_map = {(row["split"], row["month_index"]): row for row in baseline_rows}
    combined: List[Dict[str, Any]] = []
    for ours_row in ours_rows:
        baseline_row = baseline_map[(ours_row["split"], ours_row["month_index"])]
        row = {
            "split": ours_row["split"],
            "month_index": ours_row["month_index"],
            "month_label": ours_row["month_label"],
        }
        for metric in METRIC_DIRECTIONS:
            if metric == "target_hotspot_ratio":
                row[f"{metric}_target"] = float(ours_row[f"{metric}_mean"])
                continue
            ours_value = float(ours_row[f"{metric}_mean"])
            baseline_value = float(baseline_row[f"{metric}_mean"])
            row[f"ours_{metric}"] = ours_value
            row[f"baseline_{metric}"] = baseline_value
            if METRIC_DIRECTIONS[metric] == "lower":
                row[f"improvement_{metric}"] = baseline_value - ours_value
            elif METRIC_DIRECTIONS[metric] == "higher":
                row[f"improvement_{metric}"] = ours_value - baseline_value
        combined.append(row)
    return combined


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def build_markdown_summary(rows: Sequence[Dict[str, Any]]) -> str:
    columns = [
        "pairing_dimension",
        "split",
        "metric",
        "n_pairs",
        "mean_raw_diff_ours_minus_baseline",
        "raw_diff_t_ci_low",
        "raw_diff_t_ci_high",
        "mean_improvement_positive_is_ours_better",
        "improvement_t_ci_low",
        "improvement_t_ci_high",
        "pairs_ours_better",
        "paired_t_p_two_sided",
        "wilcoxon_p_two_sided",
    ]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        if row["metric"] not in PRIMARY_METRICS:
            continue
        line_values = []
        for column in columns:
            value = row[column]
            if column.endswith("_p_two_sided"):
                line_values.append(format_p(float(value)))
            elif isinstance(value, float):
                line_values.append(f"{value:.4f}")
            else:
                line_values.append(str(value))
        lines.append("| " + " | ".join(line_values) + " |")
    return "\n".join(lines) + "\n"


def build_publication_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    public_rows: List[Dict[str, Any]] = []
    for row in rows:
        if row["metric"] not in PRIMARY_METRICS:
            continue
        public_rows.append(
            {
                "pairing_dimension": row["pairing_dimension"],
                "split": row["split"],
                "metric": row["metric"],
                "n_pairs": row["n_pairs"],
                "mean_delta_predrnn_gpr_minus_predrnn": row["mean_raw_diff_ours_minus_baseline"],
                "delta_95ci_low": row["raw_diff_t_ci_low"],
                "delta_95ci_high": row["raw_diff_t_ci_high"],
                "mean_improvement_positive_is_predrnn_gpr_better": row["mean_improvement_positive_is_ours_better"],
                "improvement_95ci_low": row["improvement_t_ci_low"],
                "improvement_95ci_high": row["improvement_t_ci_high"],
                "pairs_predrnn_gpr_better": row["pairs_ours_better"],
                "paired_t_p_two_sided": row["paired_t_p_two_sided"],
                "wilcoxon_p_two_sided": row["wilcoxon_p_two_sided"],
            }
        )
    return public_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monthly paired significance tests between two spatial prediction models.")
    parser.add_argument("--ours-dir", default=str(DEFAULT_OURS_DIR), help="PredRNN-GPR checkpoint/output directory.")
    parser.add_argument("--baseline-dir", default=str(DEFAULT_BASELINE_DIR), help="Baseline checkpoint/output directory.")
    parser.add_argument("--ours-label", default="PredRNN-GPR", help="Label for the candidate model.")
    parser.add_argument("--baseline-label", default="PredRNN", help="Label for the reference baseline.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Feature directory containing AIS test times.")
    parser.add_argument("--mask-path", default=str(DEFAULT_MASK_PATH), help="Shared ocean mask path.")
    parser.add_argument("--threshold", type=float, default=0.3175, help="Fixed normalized hotspot threshold for CSI/F1.")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="Comma-separated shared seed ids.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for output CSV/JSON/Markdown files.")
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Bootstrap resamples for mean-improvement CI.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ours_dir = resolve_path(args.ours_dir)
    baseline_dir = resolve_path(args.baseline_dir)
    data_dir = resolve_path(args.data_dir)
    mask_path = resolve_path(args.mask_path)
    output_dir = resolve_path(args.output_dir)
    seeds = parse_seed_list(args.seeds)

    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    mask_2d = np.load(mask_path).astype(bool)

    all_ours_monthly: List[Dict[str, Any]] = []
    all_baseline_monthly: List[Dict[str, Any]] = []
    all_ours_seed_rows: List[Dict[str, Any]] = []
    all_baseline_seed_rows: List[Dict[str, Any]] = []
    all_ours_pooled_seed_rows: List[Dict[str, Any]] = []
    all_baseline_pooled_seed_rows: List[Dict[str, Any]] = []
    for split in SPLITS:
        sample_preds, _ = load_seed_arrays(ours_dir, split, seeds[0])
        month_labels = load_month_labels(data_dir, sample_preds.shape[0])
        ours_monthly, ours_seed_rows = compute_monthly_seed_metrics(
            ours_dir, args.ours_label, split, seeds, mask_2d, args.threshold, month_labels
        )
        baseline_monthly, baseline_seed_rows = compute_monthly_seed_metrics(
            baseline_dir, args.baseline_label, split, seeds, mask_2d, args.threshold, month_labels
        )
        ours_pooled_seed_rows = compute_pooled_seed_metrics(
            ours_dir, args.ours_label, split, seeds, mask_2d, args.threshold
        )
        baseline_pooled_seed_rows = compute_pooled_seed_metrics(
            baseline_dir, args.baseline_label, split, seeds, mask_2d, args.threshold
        )
        all_ours_monthly.extend(ours_monthly)
        all_baseline_monthly.extend(baseline_monthly)
        all_ours_seed_rows.extend(ours_seed_rows)
        all_baseline_seed_rows.extend(baseline_seed_rows)
        all_ours_pooled_seed_rows.extend(ours_pooled_seed_rows)
        all_baseline_pooled_seed_rows.extend(baseline_pooled_seed_rows)

    month_test_rows = paired_test_rows_generic(
        all_ours_monthly,
        all_baseline_monthly,
        args.ours_label,
        args.baseline_label,
        args.threshold,
        args.n_bootstrap,
        args.alpha,
        pairing_dimension="month_macro",
        pair_key_fields=("split", "month_index"),
        pair_label_field="month_label",
    )
    seed_test_rows = paired_test_rows_generic(
        all_ours_pooled_seed_rows,
        all_baseline_pooled_seed_rows,
        args.ours_label,
        args.baseline_label,
        args.threshold,
        args.n_bootstrap,
        args.alpha,
        pairing_dimension="seed_pooled_micro",
        pair_key_fields=("split", "seed"),
        pair_label_field="pair_label",
    )
    test_rows = [*seed_test_rows, *month_test_rows]
    publication_rows = build_publication_rows(test_rows)
    monthly_rows = build_combined_monthly_rows(all_ours_monthly, all_baseline_monthly)
    tag = f"{args.ours_label.lower().replace('-', '').replace(' ', '_')}_vs_{args.baseline_label.lower().replace('-', '').replace(' ', '_')}_threshold_{threshold_tag(args.threshold)}"

    tests_csv = output_dir / f"monthly_paired_tests_{tag}.csv"
    tests_json = output_dir / f"monthly_paired_tests_{tag}.json"
    publication_csv = output_dir / f"paired_tests_publication_{tag}.csv"
    monthly_csv = output_dir / f"monthly_metrics_{tag}.csv"
    seed_csv = output_dir / f"monthly_seed_metrics_{tag}.csv"
    pooled_seed_csv = output_dir / f"pooled_seed_metrics_{tag}.csv"
    md_path = output_dir / f"monthly_paired_tests_{tag}.md"

    write_csv(tests_csv, test_rows)
    write_json(tests_json, {"config": vars(args), "tests": test_rows})
    write_csv(publication_csv, publication_rows)
    write_csv(monthly_csv, monthly_rows)
    write_csv(seed_csv, [*all_ours_seed_rows, *all_baseline_seed_rows])
    write_csv(pooled_seed_csv, [*all_ours_pooled_seed_rows, *all_baseline_pooled_seed_rows])
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown_summary(test_rows), encoding="utf-8")

    print(f"[OK] Paired tests CSV: {tests_csv}")
    print(f"[OK] Paired tests JSON: {tests_json}")
    print(f"[OK] Publication paired tests CSV: {publication_csv}")
    print(f"[OK] Monthly metrics CSV: {monthly_csv}")
    print(f"[OK] Per-seed monthly metrics CSV: {seed_csv}")
    print(f"[OK] Pooled seed metrics CSV: {pooled_seed_csv}")
    print(f"[OK] Markdown summary: {md_path}")
    print(build_markdown_summary(test_rows))


if __name__ == "__main__":
    main()
