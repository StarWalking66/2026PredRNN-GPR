import argparse
import importlib.util
import os
import json
import random
import sys
from typing import Dict, Optional, Tuple, List

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.output_clamp import apply_output_clamp
from utils.multi_seed_experiment import (
    DEFAULT_SEEDS,
    build_seed_run_row,
    finalize_multi_seed_experiment,
    resolve_seed_save_dir,
    save_additional_threshold_evaluations,
)

from process.dataset import STFishNetUltimateDataset


def load_predrnn_gpr_class():
    model_path = os.path.join(CURRENT_DIR, "PredRNN-GPR.py")
    spec = importlib.util.spec_from_file_location("main_model.PredRNN_GPR", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load PredRNN-GPR model from {model_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredRNNGPR


PredRNNGPR = load_predrnn_gpr_class()


def parse_csv_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_int_list(raw: str) -> List[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    return values or list(DEFAULT_SEEDS)


def parse_float_list(raw: str) -> List[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PredRNN-GPR.")
    parser.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data", "ST_FishNet_Features"), help="Feature directory containing env and AIS .npy files.")
    parser.add_argument("--mask-path", default="", help="Optional explicit mask path. Defaults to all_vars_train_mask_intersection.npy under --data-dir.")
    parser.add_argument("--save-dir", default=os.path.join(PROJECT_ROOT, "model_outcomes", "checkpoints_predrnn_gpr_final"), help="Output checkpoint/metric directory.")
    parser.add_argument("--env-vars", default="thetao,chl,uo,vo,so,zos,o2", help="Comma-separated environmental variables.")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="Comma-separated random seeds.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=2, help="Training/evaluation batch size.")
    parser.add_argument("--accumulation-steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--seq-len", type=int, default=12, help="Input sequence length.")
    parser.add_argument("--pred-len", type=int, default=1, help="Prediction length.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Model hidden dimension.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument("--train-loss", default="mse", choices=["mse", "mae"], help="Training loss.")
    parser.add_argument("--hotspot-threshold", type=float, default=0.2755, help="Primary normalized hotspot threshold for CSI/F1.")
    parser.add_argument("--extra-hotspot-thresholds", default="0.3175", help="Comma-separated extra thresholds to recompute from saved predictions.")
    parser.add_argument("--rollout-horizon", type=int, default=12, help="Autoregressive rollout horizon.")
    parser.add_argument("--rollout-start-index", type=int, default=144, help="Start index for the 2024 rollout in the full time series.")
    parser.add_argument("--device", default="", help="Torch device override, e.g. cpu or cuda.")
    return parser.parse_args()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj: Dict, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def expand_mask_like(ref_tensor: torch.Tensor, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    mask = mask.float().to(ref_tensor.device)
    if mask.ndim == 2:
        while mask.ndim < ref_tensor.ndim:
            mask = mask.unsqueeze(0)
    elif mask.ndim == 3:
        if ref_tensor.ndim == 4:
            mask = mask.unsqueeze(1)
        elif ref_tensor.ndim == 5:
            mask = mask.unsqueeze(1).unsqueeze(1)
    return (mask > 0).float().expand_as(ref_tensor)


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return torch.mean((pred - target) ** 2)
    expanded_mask = expand_mask_like(pred, mask)
    diff2 = ((pred - target) ** 2) * expanded_mask
    return diff2.sum() / expanded_mask.sum().clamp_min(1.0)


def masked_mae_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return torch.mean(torch.abs(pred - target))
    expanded_mask = expand_mask_like(pred, mask)
    diff1 = torch.abs(pred - target) * expanded_mask
    return diff1.sum() / expanded_mask.sum().clamp_min(1.0)


def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    mask_tensor: Optional[torch.Tensor] = None,
    hotspot_threshold: float = 0.2755,
) -> Dict[str, float]:
    preds_t = torch.from_numpy(preds).float()
    targets_t = torch.from_numpy(targets).float()

    valid_mask = torch.ones_like(preds_t) if mask_tensor is None else expand_mask_like(preds_t, mask_tensor.cpu())
    valid_mask_bool = valid_mask > 0.5

    p = preds_t[valid_mask_bool].numpy().astype(np.float64)
    t = targets_t[valid_mask_bool].numpy().astype(np.float64)

    if p.size == 0:
        return {"MAE": 0.0, "MSE": 0.0, "RMSE": 0.0, "R2": 0.0, "SSIM": 0.0, "CSI": 0.0, "F1": 0.0}

    diff = p - t
    mae, mse = float(np.abs(diff).mean()), float((diff ** 2).mean())
    rmse = float(np.sqrt(mse))

    ss_res, ss_tot = np.sum(diff ** 2), np.sum((t - np.mean(t)) ** 2) + 1e-8
    r2 = float(1.0 - ss_res / ss_tot)

    mu_x, mu_y, var_x, var_y = np.mean(p), np.mean(t), np.var(p), np.var(t)
    cov_xy = np.mean((p - mu_x) * (t - mu_y))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = float(((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))

    pred_bin, target_bin = (p >= hotspot_threshold).astype(np.uint8), (t >= hotspot_threshold).astype(np.uint8)
    tp = np.sum((pred_bin == 1) & (target_bin == 1))
    fp = np.sum((pred_bin == 1) & (target_bin == 0))
    fn = np.sum((pred_bin == 0) & (target_bin == 1))

    csi = float(tp / (tp + fp + fn + 1e-8))
    precision, recall = float(tp / (tp + fp + 1e-8)), float(tp / (tp + fn + 1e-8))
    f1 = float(2 * precision * recall / (precision + recall + 1e-8))
    pred_hotspot_ratio = float(np.mean(pred_bin))
    target_hotspot_ratio = float(np.mean(target_bin))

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
        "pred_hotspot_ratio": pred_hotspot_ratio,
        "target_hotspot_ratio": target_hotspot_ratio,
    }


def evaluate(model, loader, device, loss_name, mask_tensor=None):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            preds = apply_output_clamp(model(inputs))
            loss = masked_mae_loss(preds, targets, mask_tensor) if loss_name.lower() == "mae" else masked_mse_loss(preds, targets, mask_tensor)
            total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def test_and_save_one_step(model, loader, device, save_dir, mask_tensor, hotspot_threshold, file_prefix):
    model.eval()
    all_preds, all_targets, all_inputs = [], [], []
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc=f"[{file_prefix.upper()}] Inference"):
            inputs, targets = inputs.to(device), targets.to(device)
            preds = apply_output_clamp(model(inputs))
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_inputs.append(inputs.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_inputs = np.concatenate(all_inputs, axis=0)

    np.save(os.path.join(save_dir, f"{file_prefix}_preds.npy"), all_preds)
    np.save(os.path.join(save_dir, f"{file_prefix}_targets.npy"), all_targets)
    np.save(os.path.join(save_dir, f"{file_prefix}_inputs.npy"), all_inputs)

    metrics = compute_metrics(all_preds, all_targets, mask_tensor, hotspot_threshold)
    save_json(metrics, os.path.join(save_dir, f"{file_prefix}_metrics.json"))
    return metrics, all_preds, all_targets


def save_example_predictions(save_dir, preds, targets, num_examples=5, prefix="example"):
    num_examples = min(num_examples, preds.shape[0])
    example_dir = os.path.join(save_dir, f"{prefix}_samples")
    os.makedirs(example_dir, exist_ok=True)
    for i in range(num_examples):
        np.save(os.path.join(example_dir, f"{prefix}_{i}_pred.npy"), preds[i])
        np.save(os.path.join(example_dir, f"{prefix}_{i}_target.npy"), targets[i])


def load_full_series(data_dir: str, env_vars: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    env_list = [np.concatenate([np.load(os.path.join(data_dir, f"{var}_train.npy")), np.load(os.path.join(data_dir, f"{var}_val.npy")), np.load(os.path.join(data_dir, f"{var}_test.npy"))], axis=0) for var in env_vars]
    env_full = np.concatenate(env_list, axis=1).astype(np.float32)
    ais_full = np.concatenate([np.load(os.path.join(data_dir, "ais_train.npy")), np.load(os.path.join(data_dir, "ais_val.npy")), np.load(os.path.join(data_dir, "ais_test.npy"))], axis=0).astype(np.float32)
    return env_full, ais_full


def rollout_predict_2024(model, data_dir, env_vars, device, seq_len, horizon, start_idx, mask_np):
    model.eval()
    env_full, ais_full = load_full_series(data_dir, env_vars)
    hist_env, hist_ais = env_full[start_idx - seq_len: start_idx].copy(), ais_full[start_idx - seq_len: start_idx].copy()
    preds, targets = [], []

    with torch.no_grad():
        for step in range(horizon):
            current_input = np.concatenate([hist_env, hist_ais], axis=1)
            pred = apply_output_clamp(model(torch.from_numpy(current_input[None]).float().to(device)))
            pred_step = pred[0, 0].cpu().numpy()
            if mask_np is not None:
                pred_step[:, mask_np == 0] = 0.0
            preds.append(pred_step)
            targets.append(ais_full[start_idx + step])
            hist_env = np.concatenate([hist_env[1:], env_full[start_idx + step][None]], axis=0)
            hist_ais = np.concatenate([hist_ais[1:], pred_step[None]], axis=0)

    return np.stack(preds, axis=0).astype(np.float32), np.stack(targets, axis=0).astype(np.float32)


def save_rollout_results(save_dir, preds, targets, mask_tensor, hotspot_threshold, file_prefix):
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"{file_prefix}_preds.npy"), preds)
    np.save(os.path.join(save_dir, f"{file_prefix}_targets.npy"), targets)
    metrics = compute_metrics(preds, targets, mask_tensor, hotspot_threshold)
    save_json(metrics, os.path.join(save_dir, f"{file_prefix}_metrics.json"))
    return metrics


def main():
    args = parse_args()
    MODEL_NAME = "PredRNN-GPR"
    DATA_DIR = os.path.abspath(args.data_dir)
    MASK_PATH = os.path.abspath(args.mask_path) if args.mask_path else os.path.join(DATA_DIR, "all_vars_train_mask_intersection.npy")
    SAVE_DIR = os.path.abspath(args.save_dir)
    BEST_CHECKPOINT_FILENAME = "best_predrnn_gpr.pth"

    ENV_VARS = parse_csv_list(args.env_vars)
    SEQ_LEN, PRED_LEN = int(args.seq_len), int(args.pred_len)
    ROLLOUT_2024_HORIZON, ROLLOUT_START_INDEX = int(args.rollout_horizon), int(args.rollout_start_index)
    BATCH_SIZE, ACCUMULATION_STEPS = int(args.batch_size), int(args.accumulation_steps)
    EPOCHS = int(args.epochs)
    HIDDEN_DIM = int(args.hidden_dim)
    LEARNING_RATE, WEIGHT_DECAY = float(args.learning_rate), float(args.weight_decay)
    SEEDS, TRAIN_LOSS, HOTSPOT_THRESHOLD = parse_int_list(args.seeds), args.train_loss, float(args.hotspot_threshold)
    EXTRA_HOTSPOT_THRESHOLDS = parse_float_list(args.extra_hotspot_thresholds)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    os.makedirs(SAVE_DIR, exist_ok=True)

    save_json(
        {
            "model_name": MODEL_NAME,
            "data_dir": DATA_DIR,
            "mask_path": MASK_PATH,
            "save_dir": SAVE_DIR,
            "env_vars": ENV_VARS,
            "seeds": SEEDS,
            "seq_len": SEQ_LEN,
            "pred_len": PRED_LEN,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "accumulation_steps": ACCUMULATION_STEPS,
            "hidden_dim": HIDDEN_DIM,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "train_loss": TRAIN_LOSS,
            "hotspot_threshold": HOTSPOT_THRESHOLD,
            "extra_hotspot_thresholds": EXTRA_HOTSPOT_THRESHOLDS,
            "rollout_horizon": ROLLOUT_2024_HORIZON,
            "rollout_start_index": ROLLOUT_START_INDEX,
            "device": str(device),
        },
        os.path.join(SAVE_DIR, "experiment_config.json"),
    )

    mask_tensor = torch.from_numpy(np.load(MASK_PATH).astype(np.float32)).to(device) if os.path.exists(MASK_PATH) else None

    run_rows = []
    for seed in SEEDS:
        set_seed(seed)
        scaler = torch.amp.GradScaler(enabled=use_amp)
        run_save_dir = resolve_seed_save_dir(SAVE_DIR, seed, SEEDS)
        os.makedirs(run_save_dir, exist_ok=True)

        train_dataset = STFishNetUltimateDataset(DATA_DIR, ENV_VARS, "train", SEQ_LEN, PRED_LEN)
        val_dataset = STFishNetUltimateDataset(DATA_DIR, ENV_VARS, "val", SEQ_LEN, PRED_LEN)
        test_dataset = STFishNetUltimateDataset(DATA_DIR, ENV_VARS, "test", SEQ_LEN, PRED_LEN)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

        model = PredRNNGPR(in_chans=len(ENV_VARS) + 1, hidden_dim=HIDDEN_DIM, img_size=(64, 96), num_layers=2).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6)

        best_val_loss = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        history = {"train_loss": [], "val_loss": [], "lr": []}
        best_model_path = os.path.join(run_save_dir, BEST_CHECKPOINT_FILENAME)

        print(f"Starting {MODEL_NAME} training with seed={seed}...")
        for epoch in range(EPOCHS):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(train_loader, desc=f"Seed {seed} | Epoch {epoch + 1}/{EPOCHS} [Train]")

            for i, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(device), targets.to(device)

                with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                    preds = model(inputs)
                    loss = masked_mae_loss(preds, targets, mask=mask_tensor) if TRAIN_LOSS.lower() == "mae" else masked_mse_loss(preds, targets, mask=mask_tensor)
                    loss = loss / ACCUMULATION_STEPS

                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if ((i + 1) % ACCUMULATION_STEPS == 0) or ((i + 1) == len(train_loader)):
                    if use_amp:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                real_loss = loss.item() * ACCUMULATION_STEPS
                running_loss += real_loss
                pbar.set_postfix({"loss": f"{real_loss:.6f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

            avg_train_loss = running_loss / max(len(train_loader), 1)
            avg_val_loss = evaluate(model, val_loader, device, TRAIN_LOSS, mask_tensor)
            scheduler.step(avg_val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])

            history["train_loss"].append(float(avg_train_loss))
            history["val_loss"].append(float(avg_val_loss))
            history["lr"].append(current_lr)

            print(f"\nSeed {seed} | Epoch {epoch + 1:03d} | Train Loss = {avg_train_loss:.6f} | Val Loss = {avg_val_loss:.6f} | LR = {current_lr:.2e}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch + 1
                no_improve_epochs = 0
                torch.save(model.state_dict(), best_model_path)
                print(f"Best model updated: {best_model_path}")
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= 20:
                    print(f"Early stopping triggered at epoch {epoch + 1}.")
                    break

        save_json(history, os.path.join(run_save_dir, "training_history.json"))

        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.to(device)

        one_step_metrics, one_step_preds, one_step_targets = test_and_save_one_step(model, test_loader, device, run_save_dir, mask_tensor, HOTSPOT_THRESHOLD, "test_one_step")
        save_example_predictions(run_save_dir, one_step_preds, one_step_targets, prefix="test_one_step_example")

        mask_np = mask_tensor.detach().cpu().numpy() if mask_tensor is not None else None
        rollout_preds, rollout_targets = rollout_predict_2024(model, DATA_DIR, ENV_VARS, device, SEQ_LEN, ROLLOUT_2024_HORIZON, ROLLOUT_START_INDEX, mask_np)
        rollout_metrics = save_rollout_results(run_save_dir, rollout_preds, rollout_targets, mask_tensor, HOTSPOT_THRESHOLD, "rollout_2024")
        save_example_predictions(run_save_dir, rollout_preds, rollout_targets, prefix="rollout_2024_example")
        run_row = build_seed_run_row(seed, best_val_loss, best_epoch, one_step_metrics, rollout_metrics)
        save_json(run_row, os.path.join(run_save_dir, "run_summary.json"))
        run_rows.append(run_row)

        print(f"\n{MODEL_NAME} final one-step test metrics:")
        for k, v in one_step_metrics.items():
            print(f"  {k}: {v:.6f}")
        print(f"\n{MODEL_NAME} final 2024 rollout metrics:")
        for k, v in rollout_metrics.items():
            print(f"  {k}: {v:.6f}")

    finalize_multi_seed_experiment(
        base_save_dir=SAVE_DIR,
        seeds=SEEDS,
        run_rows=run_rows,
        mask_path=MASK_PATH,
        hotspot_threshold=HOTSPOT_THRESHOLD,
        best_checkpoint_filename=BEST_CHECKPOINT_FILENAME,
    )
    save_additional_threshold_evaluations(
        base_save_dir=SAVE_DIR,
        seeds=SEEDS,
        mask_path=MASK_PATH,
        hotspot_thresholds=EXTRA_HOTSPOT_THRESHOLDS,
    )


if __name__ == "__main__":
    main()
