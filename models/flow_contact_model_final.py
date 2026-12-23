"""Final seven-field geometry-aware Flow -> Contact model.

The model follows the architecture specified in ``docs/design/model_architecture.md``.
Candidate rows use the 14-dimensional boundary features and a topology-first
EdgeConv stack.  Complete geometry is encoded independently from
``geometry_points`` and ``ring_offset``.  Candidate tokens attend to the
geometry tokens before a relative-position graph Transformer produces one
score per candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .flow_contact_model import (
    BoundaryEdgeConv,
    BoundaryFeatureEncoder,
    GraphTransformerBlock,
    RelativeSelfAttention,
    _gather_nodes,
    _make_mlp,
)


@dataclass(frozen=True)
class FlowContactModelFinalConfig:
    point_count: int = 400
    geometry_count: int = 400
    base_point_count: int = 256
    input_feature_dim: int = 14
    local_width: int = 96
    hidden_width: int = 192
    transformer_layers: int = 4
    attention_heads: int = 6
    feed_forward_width: int = 384
    dropout: float = 0.1
    knn_neighbors: int = 12
    scale_epsilon: float = 1e-6


def _normalize_vectors(vectors: Tensor, epsilon: float) -> Tensor:
    lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    return vectors / lengths.clamp_min(epsilon)


class GeometryRingEncoder(nn.Module):
    """Encode all outer and inner rings without joining their boundaries."""

    def __init__(self, config: FlowContactModelFinalConfig) -> None:
        super().__init__()
        self.config = config
        self.input = _make_mlp(9, config.local_width, config.local_width, config.dropout)
        self.edge_conv_1 = BoundaryEdgeConv(
            config.local_width,
            config.local_width,
            geometry_width=6,
            dropout=config.dropout,
        )
        self.edge_conv_2 = BoundaryEdgeConv(
            config.local_width,
            config.hidden_width,
            geometry_width=6,
            dropout=config.dropout,
        )

    @staticmethod
    def _ring_neighbours(
        ring_offset: Tensor, point_count: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size = ring_offset.shape[0]
        starts = ring_offset[:, :-1]
        ends = ring_offset[:, 1:]
        positions = torch.arange(point_count, device=ring_offset.device).view(1, -1)
        positions = positions.expand(batch_size, -1)
        in_ring = (positions.unsqueeze(1) >= starts.unsqueeze(-1)) & (
            positions.unsqueeze(1) < ends.unsqueeze(-1)
        )
        ring_id = in_ring.to(torch.int64).argmax(dim=1)
        point_starts = torch.gather(starts, 1, ring_id)
        point_ends = torch.gather(ends, 1, ring_id)
        previous = torch.where(
            positions > point_starts,
            positions - 1,
            point_ends - 1,
        )
        following = torch.where(
            positions + 1 < point_ends,
            positions + 1,
            point_starts,
        )
        denominator = max(1, ring_offset.shape[1] - 2)
        ring_position = ring_id.to(torch.float32) / float(denominator)
        outer_ring = (ring_id == 0).to(torch.float32)
        return previous, following, ring_position, outer_ring

    def _graph(
        self,
        points: Tensor,
        previous: Tensor,
        following: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, point_count, _ = points.shape
        topology = torch.zeros(
            batch_size,
            point_count,
            point_count,
            dtype=torch.bool,
            device=points.device,
        )
        rows = torch.arange(point_count, device=points.device).view(1, -1)
        rows = rows.expand(batch_size, -1)
        batch_rows = torch.arange(batch_size, device=points.device).view(-1, 1)
        topology[batch_rows, rows, previous] = True
        topology[batch_rows, rows, following] = True
        identity = torch.eye(point_count, dtype=torch.bool, device=points.device).unsqueeze(0)
        topology = topology & ~identity

        distances = torch.cdist(points, points)
        # The ring neighbours are selected first. Remaining slots are filled
        # by Euclidean neighbours. Every geometry row is valid.
        priority = distances.masked_fill(topology, -1.0)
        priority = priority.masked_fill(identity, float("inf"))
        k = min(max(1, self.config.knn_neighbors), max(1, point_count - 1))
        indices = torch.topk(priority, k=k, dim=-1, largest=False).indices
        neighbor_mask = torch.isfinite(torch.gather(distances, dim=2, index=indices))
        topology_selected = torch.gather(topology, dim=2, index=indices) & neighbor_mask
        return indices, neighbor_mask, topology_selected

    def forward(
        self,
        geometry_points: Tensor,
        ring_offset: Tensor,
        scale: Tensor,
    ) -> tuple[Tensor, Tensor]:
        geometry = geometry_points / scale.unsqueeze(-1)
        previous, following, ring_position, outer_ring = self._ring_neighbours(
            ring_offset, geometry.shape[1]
        )
        previous_points = torch.gather(
            geometry, 1, previous.unsqueeze(-1).expand(-1, -1, geometry.shape[-1])
        )
        following_points = torch.gather(
            geometry, 1, following.unsqueeze(-1).expand(-1, -1, geometry.shape[-1])
        )
        previous_edge = geometry - previous_points
        following_edge = following_points - geometry
        previous_spacing = torch.linalg.vector_norm(previous_edge, dim=-1, keepdim=True)
        following_spacing = torch.linalg.vector_norm(following_edge, dim=-1, keepdim=True)
        tangent = _normalize_vectors(
            previous_edge + following_edge, self.config.scale_epsilon
        )
        previous_tangent = _normalize_vectors(previous_edge, self.config.scale_epsilon)
        following_tangent = _normalize_vectors(following_edge, self.config.scale_epsilon)
        curvature = 1.0 - (previous_tangent * following_tangent).sum(dim=-1, keepdim=True)
        ring_features = torch.cat(
            (
                geometry,
                tangent,
                previous_spacing,
                following_spacing,
                curvature,
                ring_position.unsqueeze(-1),
                outer_ring.unsqueeze(-1),
            ),
            dim=-1,
        )
        edge_geometry = torch.cat(
            (geometry, tangent, ring_position.unsqueeze(-1), outer_ring.unsqueeze(-1)),
            dim=-1,
        )
        node_features = self.input(ring_features)
        neighbor_indices, neighbor_mask, topology_mask = self._graph(
            geometry, previous, following
        )
        all_valid = torch.ones(
            geometry.shape[:2], dtype=torch.bool, device=geometry.device
        )
        node_features = self.edge_conv_1(
            node_features,
            edge_geometry,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            all_valid,
        )
        node_features = self.edge_conv_2(
            node_features,
            edge_geometry,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            all_valid,
        )
        return node_features, edge_geometry


class FlowContactModelFinal(nn.Module):
    """Final model for the seven-field contact prediction interface."""

    def __init__(self, config: FlowContactModelFinalConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowContactModelFinalConfig()
        if self.config.input_feature_dim != 14:
            raise ValueError("The final candidate encoder requires 14 features")
        if self.config.point_count < self.config.base_point_count:
            raise ValueError("point_count must be at least base_point_count")
        if self.config.hidden_width % self.config.attention_heads:
            raise ValueError("hidden_width must divide evenly by attention_heads")

        candidate_config = self.config
        self.feature_encoder = BoundaryFeatureEncoder(candidate_config)
        self.input_projection = nn.Sequential(
            nn.Linear(self.config.input_feature_dim, self.config.local_width),
            nn.LayerNorm(self.config.local_width),
            nn.GELU(),
        )
        self.edge_conv_1 = BoundaryEdgeConv(
            self.config.local_width,
            self.config.local_width,
            geometry_width=6,
            dropout=self.config.dropout,
        )
        self.edge_conv_2 = BoundaryEdgeConv(
            self.config.local_width,
            self.config.hidden_width,
            geometry_width=6,
            dropout=self.config.dropout,
        )
        self.geometry_encoder = GeometryRingEncoder(self.config)
        self.geometry_to_candidate = nn.MultiheadAttention(
            self.config.hidden_width,
            self.config.attention_heads,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.global_token = nn.Parameter(
            torch.zeros(1, 1, self.config.hidden_width)
        )
        nn.init.normal_(self.global_token, mean=0.0, std=0.02)
        self.global_projection = _make_mlp(
            self.config.hidden_width * 2 + 2,
            self.config.hidden_width,
            self.config.hidden_width,
            self.config.dropout,
        )
        self.transformer = nn.ModuleList(
            GraphTransformerBlock(
                hidden_width=self.config.hidden_width,
                attention_heads=self.config.attention_heads,
                feed_forward_width=self.config.feed_forward_width,
                dropout=self.config.dropout,
            )
            for _ in range(self.config.transformer_layers)
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(self.config.hidden_width * 2),
            nn.Linear(self.config.hidden_width * 2, self.config.hidden_width),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_width, 1),
        )

    def _validate_inputs(
        self,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
        candidate_mask: Tensor,
        geometry_points: Tensor,
        ring_offset: Tensor,
        moment_per_mass: Tensor,
    ) -> tuple[Tensor, ...]:
        unbatched = points_local.ndim == 2
        if unbatched:
            points_local = points_local.unsqueeze(0)
            normals_local = normals_local.unsqueeze(0)
            flow_ref = flow_ref.unsqueeze(0)
            candidate_mask = candidate_mask.unsqueeze(0)
            geometry_points = geometry_points.unsqueeze(0)
            ring_offset = ring_offset.unsqueeze(0)
            moment_per_mass = moment_per_mass.unsqueeze(0)
        if points_local.ndim != 3 or points_local.shape[-1] != 2:
            raise ValueError("points_local must have shape [B, 400, 2]")
        batch_size, point_count, _ = points_local.shape
        if point_count > self.config.point_count or point_count < self.config.base_point_count:
            raise ValueError("candidate count is outside the configured range")
        if normals_local.shape != points_local.shape or flow_ref.shape != points_local.shape:
            raise ValueError("normals_local and flow_ref must match points_local")
        if candidate_mask.shape != (batch_size, point_count):
            raise ValueError("candidate_mask must match the candidate table")
        if geometry_points.shape != (batch_size, self.config.geometry_count, 2):
            raise ValueError("geometry_points must have shape [B, 400, 2]")
        if ring_offset.ndim != 2 or ring_offset.shape[0] != batch_size or ring_offset.shape[1] < 2:
            raise ValueError("ring_offset must have shape [B, K + 1]")
        if ring_offset.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("ring_offset must be an integer tensor")
        if not bool((ring_offset[:, 0] == 0).all()) or not bool(
            (ring_offset[:, -1] == self.config.geometry_count).all()
        ):
            raise ValueError("ring_offset must start at 0 and end at 400")
        if bool((ring_offset[:, 1:] < ring_offset[:, :-1]).any()):
            raise ValueError("ring_offset cannot decrease")
        if moment_per_mass.shape != (batch_size, 1):
            raise ValueError("moment_per_mass must have shape [B, 1]")
        candidate_mask = candidate_mask.bool()
        if not bool(candidate_mask.any(dim=1).all()):
            raise ValueError("each sample must contain a valid candidate")
        return (
            points_local,
            normals_local,
            flow_ref,
            candidate_mask,
            geometry_points,
            ring_offset.long(),
            moment_per_mass,
            unbatched,
        )

    def forward(
        self,
        *,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
        candidate_mask: Tensor,
        geometry_points: Tensor,
        ring_offset: Tensor,
        moment_per_mass: Tensor,
    ) -> dict[str, Tensor]:
        (
            points_local,
            normals_local,
            flow_ref,
            candidate_mask,
            geometry_points,
            ring_offset,
            moment_per_mass,
            unbatched,
        ) = self._validate_inputs(
            points_local,
            normals_local,
            flow_ref,
            candidate_mask,
            geometry_points,
            ring_offset,
            moment_per_mass,
        )
        (
            node_features,
            candidate_geometry,
            arc_position,
            log_scale,
            _tangents,
            parent_indices,
        ) = self.feature_encoder(
            points_local, normals_local, flow_ref, candidate_mask
        )
        neighbor_indices, neighbor_mask, topology_mask = self._candidate_graph(
            candidate_geometry,
            candidate_mask,
            parent_indices,
        )
        encoded = self.input_projection(node_features)
        encoded = self.edge_conv_1(
            encoded,
            candidate_geometry,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            candidate_mask,
        )
        encoded = self.edge_conv_2(
            encoded,
            candidate_geometry,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            candidate_mask,
        )
        scale = log_scale.exp()
        geometry_tokens, _geometry_edge_features = self.geometry_encoder(
            geometry_points, ring_offset, scale
        )
        cross_attention, _ = self.geometry_to_candidate(
            encoded,
            geometry_tokens,
            geometry_tokens,
            need_weights=False,
        )
        encoded = (encoded + cross_attention).masked_fill(
            ~candidate_mask.unsqueeze(-1), 0.0
        )
        geometry_mean = geometry_tokens.mean(dim=1)
        geometry_max = geometry_tokens.amax(dim=1)
        normalized_inertia = moment_per_mass / scale.square()
        global_features = torch.cat(
            (
                geometry_mean,
                geometry_max,
                log_scale,
                normalized_inertia.clamp_min(self.config.scale_epsilon).log(),
            ),
            dim=-1,
        )
        global_token = self.global_token + self.global_projection(global_features).unsqueeze(1)
        tokens = torch.cat((global_token, encoded), dim=1)
        for block in self.transformer:
            tokens = block(tokens, candidate_geometry, arc_position, candidate_mask)
        point_tokens = tokens[:, 1:]
        global_features = tokens[:, :1].expand(-1, point_tokens.shape[1], -1)
        logits = self.output_head(torch.cat((point_tokens, global_features), dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~candidate_mask, 0.0)
        outputs = {
            "contact_logits": logits,
            "contact_score": torch.sigmoid(logits).masked_fill(~candidate_mask, 0.0),
        }
        if unbatched:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs

    def _candidate_graph(
        self,
        points: Tensor,
        point_mask: Tensor,
        parent_indices: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, point_count, _ = points.shape
        base_count = min(self.config.base_point_count, point_count)
        topology = torch.zeros(
            batch_size,
            point_count,
            point_count,
            dtype=torch.bool,
            device=points.device,
        )
        batch_indices = torch.arange(batch_size, device=points.device).view(batch_size, 1)
        base_rows = torch.arange(base_count, device=points.device).view(1, -1)
        base_rows = base_rows.expand(batch_size, -1)
        topology[batch_indices, base_rows, (base_rows - 1) % max(1, base_count)] = True
        topology[batch_indices, base_rows, (base_rows + 1) % max(1, base_count)] = True
        if point_count > base_count:
            extra_rows = torch.arange(base_count, point_count, device=points.device).view(1, -1)
            extra_rows = extra_rows.expand(batch_size, -1)
            parent = parent_indices[:, base_count:]
            topology[batch_indices, extra_rows, parent] = True
            topology[batch_indices, extra_rows, (parent - 1) % max(1, base_count)] = True
            topology[batch_indices, extra_rows, (parent + 1) % max(1, base_count)] = True
        identity = torch.eye(point_count, dtype=torch.bool, device=points.device).unsqueeze(0)
        valid_pairs = point_mask.unsqueeze(1) & point_mask.unsqueeze(2)
        topology = topology & valid_pairs & ~identity
        distances = torch.cdist(points, points)
        distances = distances.masked_fill(~valid_pairs | identity, float("inf"))
        priority = distances.masked_fill(topology, -1.0)
        k = min(max(1, self.config.knn_neighbors), max(1, point_count - 1))
        indices = torch.topk(priority, k=k, dim=-1, largest=False).indices
        flat_indices = indices.reshape(batch_size, -1)
        neighbor_mask = _gather_nodes(
            point_mask.unsqueeze(-1).to(points.dtype), flat_indices
        ).reshape(batch_size, point_count, k).bool()
        neighbor_mask = neighbor_mask & torch.isfinite(
            torch.gather(distances, dim=2, index=indices)
        )
        topology_selected = torch.gather(topology, dim=2, index=indices) & neighbor_mask
        return indices, neighbor_mask, topology_selected


def count_trainable_parameters_final(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = [
    "FlowContactModelFinal",
    "FlowContactModelFinalConfig",
    "count_trainable_parameters_final",
]
