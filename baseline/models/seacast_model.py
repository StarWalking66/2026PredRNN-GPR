from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from baseline.models.task_adapter import validate_sequence_grid_input


def _build_grid_node_index(mask_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ocean_mask = np.asarray(mask_2d, dtype=bool)
    coords = np.argwhere(ocean_mask)
    node_id = np.full(ocean_mask.shape, fill_value=-1, dtype=np.int64)
    for idx, (row, col) in enumerate(coords):
        node_id[row, col] = idx
    return coords, node_id


def _build_normalized_grid_edges(occupied_cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coords, node_id = _build_grid_node_index(occupied_cells)
    num_nodes = int(coords.shape[0])

    if num_nodes == 0:
        empty_index = np.zeros((2, 0), dtype=np.int64)
        empty_weight = np.zeros((0,), dtype=np.float32)
        return empty_index, empty_weight

    offsets = [
        (-1, -1, math.sqrt(2.0)),
        (-1, 0, 1.0),
        (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
    ]

    src_nodes = []
    dst_nodes = []
    raw_weights = []
    rows, cols = occupied_cells.shape

    for src_idx, (row, col) in enumerate(coords):
        src_nodes.append(src_idx)
        dst_nodes.append(src_idx)
        raw_weights.append(1.0)

        for d_row, d_col, distance in offsets:
            n_row = row + d_row
            n_col = col + d_col
            if not (0 <= n_row < rows and 0 <= n_col < cols):
                continue
            dst_idx = node_id[n_row, n_col]
            if dst_idx < 0:
                continue
            src_nodes.append(src_idx)
            dst_nodes.append(int(dst_idx))
            raw_weights.append(float(1.0 / distance))

    src_array = np.asarray(src_nodes, dtype=np.int64)
    dst_array = np.asarray(dst_nodes, dtype=np.int64)
    weight_array = np.asarray(raw_weights, dtype=np.float32)

    incoming_sum = np.zeros((num_nodes,), dtype=np.float32)
    np.add.at(incoming_sum, dst_array, weight_array)
    norm_weights = weight_array / np.maximum(incoming_sum[dst_array], 1e-6)

    edge_index = np.stack([src_array, dst_array], axis=0)
    return edge_index, norm_weights.astype(np.float32)


def _coarsen_occupied_cells(
    occupied_cells: np.ndarray,
    factor: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if factor < 2:
        raise ValueError(f"SeaCast coarsening factor must be >= 2, received {factor}.")

    coords, _ = _build_grid_node_index(occupied_cells)
    rows, cols = occupied_cells.shape
    coarse_rows = (rows + factor - 1) // factor
    coarse_cols = (cols + factor - 1) // factor
    coarse_occupied = np.zeros((coarse_rows, coarse_cols), dtype=bool)
    for row, col in coords:
        coarse_occupied[row // factor, col // factor] = True

    coarse_coords, coarse_node_id = _build_grid_node_index(coarse_occupied)
    source_to_coarse = np.asarray(
        [coarse_node_id[row // factor, col // factor] for row, col in coords],
        dtype=np.int64,
    )
    coarse_counts = np.bincount(
        source_to_coarse,
        minlength=int(coarse_coords.shape[0]),
    ).astype(np.float32)
    return coarse_occupied, source_to_coarse, np.maximum(coarse_counts, 1.0)


def build_seacast_graph(
    mask_2d: np.ndarray,
    coarse_factor: int = 3,
    mesh_levels: int = 3,
) -> Dict[str, Any]:
    ocean_mask = np.asarray(mask_2d, dtype=bool)
    coords, _ = _build_grid_node_index(ocean_mask)

    if coords.size == 0:
        raise ValueError("SeaCast graph construction requires at least one valid ocean cell.")
    if mesh_levels < 1:
        raise ValueError(f"SeaCast requires at least one mesh level, received {mesh_levels}.")

    height, width = ocean_mask.shape
    node_positions = (coords[:, 0] * width + coords[:, 1]).astype(np.int64)

    level_masks: List[np.ndarray] = []
    source_to_level: List[np.ndarray] = []
    level_counts: List[np.ndarray] = []
    source_mask = ocean_mask
    for _ in range(mesh_levels):
        level_mask, parent_index, counts = _coarsen_occupied_cells(source_mask, coarse_factor)
        level_masks.append(level_mask)
        source_to_level.append(parent_index)
        level_counts.append(counts)
        source_mask = level_mask

    level_edge_index = []
    level_edge_weight = []
    for level_mask in level_masks:
        edge_index, edge_weight = _build_normalized_grid_edges(level_mask)
        level_edge_index.append(torch.from_numpy(edge_index))
        level_edge_weight.append(torch.from_numpy(edge_weight))

    return {
        "height": torch.tensor(height, dtype=torch.long),
        "width": torch.tensor(width, dtype=torch.long),
        "num_levels": torch.tensor(mesh_levels, dtype=torch.long),
        "node_positions": torch.from_numpy(node_positions),
        "grid_to_mesh": torch.from_numpy(source_to_level[0]),
        "mesh_parent_index": [torch.from_numpy(index) for index in source_to_level[1:]],
        "mesh_counts": [torch.from_numpy(counts) for counts in level_counts],
        "level_edge_index": level_edge_index,
        "level_edge_weight": level_edge_weight,
    }


def _aggregate_neighbors(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> torch.Tensor:
    src_idx = edge_index[0]
    dst_idx = edge_index[1]
    edge_weight = edge_weight.to(dtype=x.dtype)
    messages = x[:, src_idx, :] * edge_weight.view(1, -1, 1)
    aggregated = x.new_zeros(x.shape)
    aggregated.index_add_(1, dst_idx, messages)
    return aggregated


def _pool_to_coarse(
    x: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    coarse_counts: torch.Tensor,
) -> torch.Tensor:
    coarse = x.new_zeros(x.size(0), coarse_counts.numel(), x.size(-1))
    coarse.index_add_(1, fine_to_coarse, x)
    coarse_counts = coarse_counts.to(dtype=x.dtype)
    coarse = coarse / coarse_counts.view(1, -1, 1).clamp_min(1.0)
    return coarse


class GraphMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.message_proj = nn.Linear(hidden_dim, hidden_dim)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        neighbor_state = _aggregate_neighbors(self.message_proj(x), edge_index, edge_weight)
        updated = self.update(torch.cat([x, neighbor_state], dim=-1))
        return self.norm(x + updated)


class StateFusionBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, state: torch.Tensor, incoming: torch.Tensor) -> torch.Tensor:
        update = self.update(torch.cat([state, incoming], dim=-1))
        return self.norm(state + update)


class HierarchicalGraphProcessor(nn.Module):
    def __init__(self, hidden_dim: int, num_levels: int = 3, num_layers: int = 3):
        super().__init__()
        self.num_levels = num_levels
        self.num_layers = num_layers
        self.up_graph_blocks = nn.ModuleList(
            nn.ModuleList(GraphMessageBlock(hidden_dim) for _ in range(num_levels))
            for _ in range(num_layers)
        )
        self.up_fusion_blocks = nn.ModuleList(
            nn.ModuleList(StateFusionBlock(hidden_dim) for _ in range(num_levels - 1))
            for _ in range(num_layers)
        )
        self.down_fusion_blocks = nn.ModuleList(
            nn.ModuleList(StateFusionBlock(hidden_dim) for _ in range(num_levels - 1))
            for _ in range(num_layers)
        )
        self.down_graph_blocks = nn.ModuleList(
            nn.ModuleList(GraphMessageBlock(hidden_dim) for _ in range(num_levels - 1))
            for _ in range(num_layers)
        )

    def forward(
        self,
        level_states: List[torch.Tensor],
        level_edge_index: List[torch.Tensor],
        level_edge_weight: List[torch.Tensor],
        parent_index: List[torch.Tensor],
        parent_counts: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        states = list(level_states)
        for layer_idx in range(self.num_layers):
            states[0] = self.up_graph_blocks[layer_idx][0](
                states[0],
                level_edge_index[0],
                level_edge_weight[0],
            )
            for level_idx in range(1, self.num_levels):
                pooled = _pool_to_coarse(
                    states[level_idx - 1],
                    parent_index[level_idx - 1],
                    parent_counts[level_idx - 1],
                )
                states[level_idx] = self.up_fusion_blocks[layer_idx][level_idx - 1](
                    states[level_idx],
                    pooled,
                )
                states[level_idx] = self.up_graph_blocks[layer_idx][level_idx](
                    states[level_idx],
                    level_edge_index[level_idx],
                    level_edge_weight[level_idx],
                )

            for level_idx in range(self.num_levels - 2, -1, -1):
                coarse_up = states[level_idx + 1][:, parent_index[level_idx], :]
                states[level_idx] = self.down_fusion_blocks[layer_idx][level_idx](
                    states[level_idx],
                    coarse_up,
                )
                states[level_idx] = self.down_graph_blocks[layer_idx][level_idx](
                    states[level_idx],
                    level_edge_index[level_idx],
                    level_edge_weight[level_idx],
                )
        return states


class SeaCast(nn.Module):
    """
    SeaCast-style adapted baseline for this project.

    The model keeps the core idea of ocean-graph forecasting:
    1. encode per-ocean-cell temporal histories,
    2. run hierarchical message passing on an ocean graph,
    3. decode the graph state back to a regular heatmap.

    This adaptation intentionally uses the same historical inputs and
    training/evaluation protocol as the other baselines for fair comparison.
    """

    def __init__(
        self,
        graph_data: Dict[str, Any],
        in_chans: int = 8,
        hidden_dim: int = 256,
        seq_len: int = 12,
        pred_len: int = 1,
        temporal_layers: int = 1,
        graph_blocks: int = 3,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.height = int(graph_data["height"].item())
        self.width = int(graph_data["width"].item())
        self.num_mesh_levels = int(graph_data["num_levels"].item())

        self.register_buffer("node_positions", graph_data["node_positions"].long(), persistent=False)
        self.register_buffer("grid_to_mesh", graph_data["grid_to_mesh"].long(), persistent=False)

        self.level_edge_index_names = []
        self.level_edge_weight_names = []
        self.mesh_count_names = []
        for level_idx in range(self.num_mesh_levels):
            edge_index_name = f"level_{level_idx}_edge_index"
            edge_weight_name = f"level_{level_idx}_edge_weight"
            count_name = f"level_{level_idx}_counts"
            self.register_buffer(
                edge_index_name,
                graph_data["level_edge_index"][level_idx].long(),
                persistent=False,
            )
            self.register_buffer(
                edge_weight_name,
                graph_data["level_edge_weight"][level_idx].float(),
                persistent=False,
            )
            self.register_buffer(
                count_name,
                graph_data["mesh_counts"][level_idx].float(),
                persistent=False,
            )
            self.level_edge_index_names.append(edge_index_name)
            self.level_edge_weight_names.append(edge_weight_name)
            self.mesh_count_names.append(count_name)

        self.mesh_parent_index_names = []
        for level_idx, parent in enumerate(graph_data["mesh_parent_index"]):
            parent_name = f"mesh_{level_idx}_to_{level_idx + 1}"
            self.register_buffer(parent_name, parent.long(), persistent=False)
            self.mesh_parent_index_names.append(parent_name)

        self.input_proj = nn.Sequential(
            nn.Linear(in_chans, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.temporal_encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
        )
        self.processor = HierarchicalGraphProcessor(
            hidden_dim=hidden_dim,
            num_levels=self.num_mesh_levels,
            num_layers=graph_blocks,
        )
        self.grid_mesh_fusion = StateFusionBlock(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, pred_len),
        )

    @classmethod
    def from_mask(
        cls,
        mask_2d: np.ndarray,
        *,
        coarse_factor: int = 3,
        mesh_levels: int = 3,
        **kwargs,
    ) -> "SeaCast":
        graph_data = build_seacast_graph(
            np.asarray(mask_2d, dtype=bool),
            coarse_factor=coarse_factor,
            mesh_levels=mesh_levels,
        )
        return cls(graph_data=graph_data, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, in_chans, height, width = validate_sequence_grid_input(
            x,
            model_name=self.__class__.__name__,
            seq_len=self.seq_len,
            in_chans=self.in_chans,
            img_size=(self.height, self.width),
        )

        flat = x.view(batch_size, seq_len, in_chans, height * width).permute(0, 1, 3, 2).contiguous()
        node_series = flat[:, :, self.node_positions, :]

        node_features = self.input_proj(node_series)
        node_features = node_features.permute(0, 2, 1, 3).contiguous()
        node_features = node_features.view(batch_size * self.node_positions.numel(), seq_len, self.hidden_dim)

        _, hidden = self.temporal_encoder(node_features)
        grid_state = hidden[-1].view(batch_size, self.node_positions.numel(), self.hidden_dim)

        mesh_counts = [getattr(self, name) for name in self.mesh_count_names]
        parent_index = [getattr(self, name) for name in self.mesh_parent_index_names]
        level_edge_index = [getattr(self, name) for name in self.level_edge_index_names]
        level_edge_weight = [getattr(self, name) for name in self.level_edge_weight_names]

        level_states = [_pool_to_coarse(grid_state, self.grid_to_mesh, mesh_counts[0])]
        for level_idx in range(1, self.num_mesh_levels):
            level_states.append(
                _pool_to_coarse(
                    level_states[-1],
                    parent_index[level_idx - 1],
                    mesh_counts[level_idx],
                )
            )

        level_states = self.processor(
            level_states,
            level_edge_index,
            level_edge_weight,
            parent_index,
            mesh_counts[1:],
        )

        mesh_on_grid = level_states[0][:, self.grid_to_mesh, :]
        decoded_grid_state = self.grid_mesh_fusion(grid_state, mesh_on_grid)
        node_delta = self.decoder(decoded_grid_state)
        last_observation = node_series[:, -1, :, -1:].to(dtype=node_delta.dtype)
        node_pred = (last_observation + node_delta).permute(0, 2, 1).contiguous()
        full_grid = x.new_zeros(batch_size, self.pred_len, self.height * self.width)
        node_pred = node_pred.to(dtype=full_grid.dtype)
        full_grid[:, :, self.node_positions] = node_pred
        full_grid = full_grid.view(batch_size, self.pred_len, self.height, self.width)
        return full_grid.unsqueeze(2).contiguous()
