from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DATA_DIR = PROJECT_ROOT / "data" / "ST_FishNet_Features"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "sigma_sensitivity"
DEFAULT_AIS_DATA_DIR = PROJECT_ROOT / "data" / "ais"
AIS_SCRIPT_PATH = PROJECT_ROOT / "process" / "Ais处理.py"


def parse_sigma_list(raw: str) -> List[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one sigma value is required.")
    return values


def sigma_tag(value: float) -> str:
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    if "." not in text:
        text += ".0"
    return text.replace("-", "neg_").replace(".", "p")


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def is_ais_file(path: Path) -> bool:
    return path.is_file() and path.name.startswith("ais_")


def copy_shared_feature_files(base_data_dir: Path, target_data_dir: Path, overwrite: bool) -> int:
    if not base_data_dir.is_dir():
        raise FileNotFoundError(f"Base feature directory not found: {base_data_dir}")

    target_data_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(base_data_dir.iterdir()):
        if src.is_dir() or is_ais_file(src):
            continue
        dst = target_data_dir / src.name
        if dst.exists() and not overwrite:
            continue
        shutil.copy2(src, dst)
        copied += 1
    return copied


def load_ais_preprocess_module() -> Any:
    if not AIS_SCRIPT_PATH.exists():
        raise FileNotFoundError(f"AIS preprocessing script not found: {AIS_SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("isolated_ais_preprocess", AIS_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load AIS preprocessing script: {AIS_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_ais_preprocess(module: Any, target_data_dir: Path, sigma: float, ais_data_dir: Path, allow_missing_months: bool) -> None:
    module.AIS_DATA_DIR = str(ais_data_dir)
    module.SMOOTH_SIGMA = float(sigma)
    module.STRICT_MISSING_MONTHS = not allow_missing_months
    module.configure_output_dir(str(target_data_dir))
    module.preprocess_ais()


def write_manifest(output_root: Path, rows: List[Dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "sigma_sensitivity_manifest.json"
    manifest_path.write_text(json.dumps({"runs": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote manifest: {manifest_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create isolated ST-FishNet feature directories for AIS smoothing-sigma sensitivity runs."
    )
    parser.add_argument("--sigmas", default="0,0.5,1.0,1.5", help="Comma-separated sigma values.")
    parser.add_argument("--base-data-dir", default=str(DEFAULT_BASE_DATA_DIR), help="Existing clean feature directory to copy non-AIS files from.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for isolated sigma feature directories.")
    parser.add_argument("--ais-data-dir", default=str(DEFAULT_AIS_DATA_DIR), help="Directory containing raw monthly AIS CSV files.")
    parser.add_argument("--overwrite-shared-files", action="store_true", help="Overwrite copied non-AIS feature files if they already exist.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Only copy shared feature files; do not regenerate AIS tensors.")
    parser.add_argument("--allow-missing-months", action="store_true", help="Pass through to AIS preprocessing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sigmas = parse_sigma_list(args.sigmas)
    base_data_dir = resolve_path(args.base_data_dir)
    output_root = resolve_path(args.output_root)
    ais_data_dir = resolve_path(args.ais_data_dir)

    ais_module = None if args.skip_preprocess else load_ais_preprocess_module()
    rows: List[Dict[str, Any]] = []

    for sigma in sigmas:
        tag = sigma_tag(sigma)
        target_data_dir = output_root / f"sigma_{tag}" / "ST_FishNet_Features"
        copied = copy_shared_feature_files(base_data_dir, target_data_dir, args.overwrite_shared_files)
        print(f"[OK] sigma={sigma:g}: copied {copied} shared files to {target_data_dir}")

        if ais_module is not None:
            print(f"[INFO] sigma={sigma:g}: regenerating isolated AIS tensors...")
            run_ais_preprocess(
                module=ais_module,
                target_data_dir=target_data_dir,
                sigma=sigma,
                ais_data_dir=ais_data_dir,
                allow_missing_months=args.allow_missing_months,
            )

        rows.append(
            {
                "sigma": float(sigma),
                "tag": tag,
                "data_dir": str(target_data_dir),
                "recommended_save_dir": str(PROJECT_ROOT / "model_outcomes" / "sigma_sensitivity" / f"sigma_{tag}" / "checkpoints_predrnn_gpr_final"),
                "recommended_threshold_output_dir": str(PROJECT_ROOT / "model_outcomes" / "sigma_sensitivity" / f"sigma_{tag}" / "threshold_selection"),
            }
        )

    write_manifest(output_root, rows)


if __name__ == "__main__":
    main()
