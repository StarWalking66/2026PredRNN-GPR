from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baseline.models.predformer_model import PredFormer
from baseline.train.heavy_baseline_common import train_recent_heavy_baseline


def add_predformer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dim-head", type=int, default=32)
    parser.add_argument("--mlp-mult", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)


def build_model(args: argparse.Namespace, env_vars: List[str], img_size: Tuple[int, int]) -> PredFormer:
    return PredFormer(
        in_chans=len(env_vars) + 1,
        hidden_dim=args.hidden_dim,
        seq_len=args.seq_len,
        img_size=img_size,
        patch_size=args.patch_size,
        depth=args.depth,
        heads=args.heads,
        dim_head=args.dim_head,
        mlp_mult=args.mlp_mult,
        dropout=args.dropout,
        pred_len=args.pred_len,
    )


def main() -> None:
    train_recent_heavy_baseline(
        model_name="PredFormer",
        checkpoint_filename="best_predformer.pth",
        default_save_dir=os.path.join(PROJECT_ROOT, "model_outcomes", "checkpoints_predformer_baseline"),
        build_model=build_model,
        add_model_args=add_predformer_args,
    )


if __name__ == "__main__":
    main()
