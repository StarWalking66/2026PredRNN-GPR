from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.models.task_adapter import format_prediction_grid, validate_sequence_grid_input


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = dim * mult
        self.fc_x = nn.Linear(dim, hidden_dim)
        self.fc_gate = nn.Linear(dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc_gate(x)) * self.fc_x(x)
        x = self.dropout(x)
        x = self.fc_out(x)
        return self.dropout(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [
            item.view(b, n, self.heads, -1).transpose(1, 2).contiguous()
            for item in qkv
        ]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, -1)
        return self.to_out(out)


class GatedTransformer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_mult: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = Attention(dim=dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = FeedForward(dim=dim, mult=mlp_mult, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ff(self.ff_norm(x))
        return x


class PredFormerBlock(nn.Module):
    

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_mult: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.temporal_1 = GatedTransformer(dim, heads, dim_head, mlp_mult, dropout)
        self.spatial_1 = GatedTransformer(dim, heads, dim_head, mlp_mult, dropout)
        self.spatial_2 = GatedTransformer(dim, heads, dim_head, mlp_mult, dropout)
        self.temporal_2 = GatedTransformer(dim, heads, dim_head, mlp_mult, dropout)

    @staticmethod
    def _apply_temporal(x: torch.Tensor, block: nn.Module) -> torch.Tensor:
        b, t, n, c = x.shape
        y = x.permute(0, 2, 1, 3).contiguous().view(b * n, t, c)
        y = block(y)
        return y.view(b, n, t, c).permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def _apply_spatial(x: torch.Tensor, block: nn.Module) -> torch.Tensor:
        b, t, n, c = x.shape
        y = x.view(b * t, n, c)
        y = block(y)
        return y.view(b, t, n, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._apply_temporal(x, self.temporal_1)
        x = self._apply_spatial(x, self.spatial_1)
        x = self._apply_spatial(x, self.spatial_2)
        x = self._apply_temporal(x, self.temporal_2)
        return x


class PredFormer(nn.Module):
    

    def __init__(
        self,
        in_chans: int = 8,
        hidden_dim: int = 256,
        seq_len: int = 12,
        img_size: Tuple[int, int] = (64, 96),
        patch_size: int = 4,
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 32,
        mlp_mult: int = 4,
        dropout: float = 0.1,
        pred_len: int = 1,
    ) -> None:
        super().__init__()
        if img_size[0] % patch_size != 0 or img_size[1] % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")

        self.in_chans = in_chans
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.img_size = tuple(img_size)
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.patch_embed = nn.Conv2d(
            in_chans,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, self.num_patches, hidden_dim))
        self.temporal_pos = nn.Parameter(torch.zeros(1, seq_len + pred_len, 1, hidden_dim))
        self.future_tokens = nn.Parameter(torch.zeros(1, pred_len, self.num_patches, hidden_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                PredFormerBlock(
                    dim=hidden_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_mult=mlp_mult,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.patch_head = nn.Linear(hidden_dim, patch_size * patch_size)

        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        nn.init.trunc_normal_(self.future_tokens, std=0.02)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x.reshape(b, t, self.num_patches, self.hidden_dim)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        b, t, n, patch_area = x.shape
        gh, gw = self.grid_size
        p = self.patch_size
        if n != gh * gw or patch_area != p * p:
            raise ValueError("Invalid patch tensor shape for PredFormer decoding.")

        x = x.reshape(b, t, gh, gw, p, p)
        x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
        return x.reshape(b, t, gh * p, gw * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        validate_sequence_grid_input(
            x,
            model_name=self.__class__.__name__,
            seq_len=self.seq_len,
            in_chans=self.in_chans,
            img_size=self.img_size,
        )

        b = x.shape[0]
        observed = self._patchify(x)
        future = self.future_tokens.expand(b, -1, -1, -1)
        tokens = torch.cat([observed, future], dim=1)
        tokens = tokens + self.temporal_pos[:, : tokens.shape[1]] + self.spatial_pos
        tokens = self.pos_drop(tokens)

        for block in self.blocks:
            tokens = block(tokens)

        future_tokens = self.norm(tokens[:, -self.pred_len :])
        pred_patches = self.patch_head(future_tokens)
        pred = self._unpatchify(pred_patches)
        return format_prediction_grid(pred, model_name=self.__class__.__name__)


def build_predformer(
    in_chans: int = 8,
    seq_len: int = 12,
    pred_len: int = 1,
    img_size: Tuple[int, int] = (64, 96),
    **kwargs,
) -> PredFormer:
    return PredFormer(
        in_chans=in_chans,
        seq_len=seq_len,
        pred_len=pred_len,
        img_size=img_size,
        **kwargs,
    )
