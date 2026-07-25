from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, *args, **kwargs):
            return None

    def tqdm(iterable, **kwargs):
        return _TqdmFallback(iterable, **kwargs)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from main_model.train_PredRNN_GPR import (
    compute_metrics,
    evaluate,
    expand_mask_like,
    load_full_series,
    masked_mae_loss,
    masked_mse_loss,
    parse_csv_list,
    parse_float_list,
    parse_int_list,
    rollout_predict_2024,
    save_example_predictions,
    save_json,
    save_rollout_results,
    set_seed,
    test_and_save_one_step,
)
from process.dataset import STFishNetUltimateDataset
from utils.multi_seed_experiment import (
    DEFAULT_SEEDS,
    build_seed_run_row,
    finalize_multi_seed_experiment,
    resolve_seed_save_dir,
    save_additional_threshold_evaluations,
)


ModelBuilder = Callable[[argparse.Namespace, List[str], Tuple[int, int]], nn.Module]
ModelArgHook = Callable[[argparse.ArgumentParser], None]


def parse_img_size(raw: str) -> Tuple[int, int]:
    parts = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--img-size must look like '64,96'")
    return parts[0], parts[1]


def build_parser(
    *,
    model_name: str,
    default_save_dir: str,
    add_model_args: Optional[ModelArgHook] = None,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Train and evaluate {model_name} baseline.")
    parser.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data", "ST_FishNet_Features"))
    parser.add_argument("--mask-path", default="")
    parser.add_argument("--save-dir", default=default_save_dir)
    parser.add_argument("--env-vars", default="thetao,chl,uo,vo,so,zos,o2")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--pred-len", type=int, default=1)
    parser.add_argument("--img-size", type=parse_img_size, default=(64, 96))
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-loss", default="mse", choices=["mse", "mae"])
    parser.add_argument("--hotspot-threshold", type=float, default=0.2755)
    parser.add_argument("--extra-hotspot-thresholds", default="0.3175")
    parser.add_argument("--rollout-horizon", type=int, default=12)
    parser.add_argument("--rollout-start-index", type=int, default=144)
    parser.add_argument("--device", default="")
    if add_model_args is not None:
        add_model_args(parser)
    return parser


def make_loader(
    dataset: STFishNetUltimateDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def train_recent_heavy_baseline(
    *,
    model_name: str,
    checkpoint_filename: str,
    default_save_dir: str,
    build_model: ModelBuilder,
    add_model_args: Optional[ModelArgHook] = None,
) -> None:
    args = build_parser(
        model_name=model_name,
        default_save_dir=default_save_dir,
        add_model_args=add_model_args,
    ).parse_args()

    data_dir = os.path.abspath(args.data_dir)
    mask_path = (
        os.path.abspath(args.mask_path)
        if args.mask_path
        else os.path.join(data_dir, "all_vars_train_mask_intersection.npy")
    )
    save_dir = os.path.abspath(args.save_dir)
    env_vars = parse_csv_list(args.env_vars)
    seeds = parse_int_list(args.seeds)
    extra_thresholds = parse_float_list(args.extra_hotspot_thresholds)
    img_size = tuple(args.img_size)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    os.makedirs(save_dir, exist_ok=True)

    save_json(
        {
            "model_name": model_name,
            "data_dir": data_dir,
            "mask_path": mask_path,
            "save_dir": save_dir,
            "env_vars": env_vars,
            "seeds": seeds,
            "seq_len": int(args.seq_len),
            "pred_len": int(args.pred_len),
            "img_size": list(img_size),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "accumulation_steps": int(args.accumulation_steps),
            "num_workers": int(args.num_workers),
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "train_loss": args.train_loss,
            "hotspot_threshold": float(args.hotspot_threshold),
            "extra_hotspot_thresholds": extra_thresholds,
            "rollout_horizon": int(args.rollout_horizon),
            "rollout_start_index": int(args.rollout_start_index),
            "device": str(device),
            "model_args": vars(args),
        },
        os.path.join(save_dir, "experiment_config.json"),
    )

    mask_tensor = torch.from_numpy(np.load(mask_path).astype(np.float32)).to(device) if os.path.exists(mask_path) else None
    run_rows = []

    for seed in seeds:
        set_seed(seed)
        scaler = torch.amp.GradScaler(enabled=use_amp)
        run_save_dir = resolve_seed_save_dir(save_dir, seed, seeds)
        os.makedirs(run_save_dir, exist_ok=True)

        train_dataset = STFishNetUltimateDataset(data_dir, env_vars, "train", args.seq_len, args.pred_len)
        val_dataset = STFishNetUltimateDataset(data_dir, env_vars, "val", args.seq_len, args.pred_len)
        test_dataset = STFishNetUltimateDataset(data_dir, env_vars, "test", args.seq_len, args.pred_len)

        train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers, device)
        val_loader = make_loader(val_dataset, args.batch_size, False, args.num_workers, device)
        test_loader = make_loader(test_dataset, args.batch_size, False, args.num_workers, device)

        model = build_model(args, env_vars, img_size).to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=8,
            min_lr=1e-6,
        )

        total_params = sum(param.numel() for param in model.parameters())
        print(f"Starting {model_name} training with seed={seed}...")
        print(f"{model_name} parameters: {total_params / 1e6:.3f}M")

        best_val_loss = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "lr": []}
        best_model_path = os.path.join(run_save_dir, checkpoint_filename)

        for epoch in range(args.epochs):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(train_loader, desc=f"Seed {seed} | Epoch {epoch + 1}/{args.epochs} [Train]")

            for i, (inputs, targets) in enumerate(pbar):
                inputs = inputs.to(device)
                targets = targets.to(device)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    preds = model(inputs)
                    if args.train_loss.lower() == "mae":
                        loss = masked_mae_loss(preds, targets, mask=mask_tensor)
                    else:
                        loss = masked_mse_loss(preds, targets, mask=mask_tensor)
                    loss = loss / args.accumulation_steps

                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                should_step = ((i + 1) % args.accumulation_steps == 0) or ((i + 1) == len(train_loader))
                if should_step:
                    if use_amp:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                real_loss = loss.item() * args.accumulation_steps
                running_loss += real_loss
                pbar.set_postfix({"loss": f"{real_loss:.6f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

            avg_train_loss = running_loss / max(len(train_loader), 1)
            avg_val_loss = evaluate(model, val_loader, device, args.train_loss, mask_tensor)
            scheduler.step(avg_val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])

            history["train_loss"].append(float(avg_train_loss))
            history["val_loss"].append(float(avg_val_loss))
            history["lr"].append(current_lr)

            print(
                f"\nSeed {seed} | Epoch {epoch + 1:03d} | "
                f"Train Loss = {avg_train_loss:.6f} | "
                f"Val Loss = {avg_val_loss:.6f} | LR = {current_lr:.2e}"
            )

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

        one_step_metrics, one_step_preds, one_step_targets = test_and_save_one_step(
            model,
            test_loader,
            device,
            run_save_dir,
            mask_tensor,
            args.hotspot_threshold,
            "test_one_step",
        )
        save_example_predictions(run_save_dir, one_step_preds, one_step_targets, prefix="test_one_step_example")

        mask_np = mask_tensor.detach().cpu().numpy() if mask_tensor is not None else None
        rollout_preds, rollout_targets = rollout_predict_2024(
            model,
            data_dir,
            env_vars,
            device,
            args.seq_len,
            args.rollout_horizon,
            args.rollout_start_index,
            mask_np,
        )
        rollout_metrics = save_rollout_results(
            run_save_dir,
            rollout_preds,
            rollout_targets,
            mask_tensor,
            args.hotspot_threshold,
            "rollout_2024",
        )
        save_example_predictions(run_save_dir, rollout_preds, rollout_targets, prefix="rollout_2024_example")

        run_row = build_seed_run_row(seed, best_val_loss, best_epoch, one_step_metrics, rollout_metrics)
        save_json(run_row, os.path.join(run_save_dir, "run_summary.json"))
        run_rows.append(run_row)

        print(f"\n{model_name} final one-step test metrics:")
        for metric_name, metric_value in one_step_metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")
        print(f"\n{model_name} final 2024 rollout metrics:")
        for metric_name, metric_value in rollout_metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")

    finalize_multi_seed_experiment(
        base_save_dir=save_dir,
        seeds=seeds,
        run_rows=run_rows,
        mask_path=mask_path,
        hotspot_threshold=args.hotspot_threshold,
        best_checkpoint_filename=checkpoint_filename,
    )
    save_additional_threshold_evaluations(
        base_save_dir=save_dir,
        seeds=seeds,
        mask_path=mask_path,
        hotspot_thresholds=extra_thresholds,
    )
