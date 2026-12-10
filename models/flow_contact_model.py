"""Boundary-aware Flow → Contact model for the 2D contact data format.

The model consumes the four geometric arrays defined in ``data_format.md``
and predicts one independent contact score for each of the 256 boundary
points. It does not generate robot actions or use world-frame poses.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class FlowContactModelConfig:
    """Architecture configuration from ``model_architecture.md``."""

    point_count: int = 256
    input_feature_dim: int = 12
    local_width: int = 64
    hidden_width: int = 128
    transformer_layers: int = 3
    attention_heads: int = 4
    feed_forward_width: int = 256
    dropout: float = 0.1
    edge_offsets: tuple[int, ...] = (-2, -1, 1, 2)
    scale_epsilon: float = 1e-6


def _make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def _normalize_vectors(vectors: Tensor, epsilon: float) -> Tensor:
    lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    return vectors / lengths.clamp_min(epsilon)


class BoundaryFeatureEncoder(nn.Module):
    """Build normalized point, normal, Flow, and boundary features."""

    def __init__(self, config: FlowContactModelConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        scale = torch.cdist(points_local, points_local).amax(dim=(-2, -1))
        scale = scale.clamp_min(self.config.scale_epsilon)
        scale_column = scale.view(-1, 1, 1)

        points_normalized = points_local / scale_column
        flow_normalized = flow_ref / scale_column
        normals = _normalize_vectors(
            normals_local,
            self.config.scale_epsilon,
        )

        previous_points = torch.roll(points_normalized, shifts=1, dims=1)
        next_points = torch.roll(points_normalized, shifts=-1, dims=1)
        previous_edges = points_normalized - previous_points
        next_edges = next_points - points_normalized
        previous_spacing = torch.linalg.vector_norm(
            previous_edges,
            dim=-1,
            keepdim=True,
        )
        next_spacing = torch.linalg.vector_norm(
            next_edges,
            dim=-1,
            keepdim=True,
        )

        tangents = _normalize_vectors(
            previous_edges + next_edges,
            self.config.scale_epsilon,
        )
        flow_normal = (flow_normalized * normals).sum(dim=-1, keepdim=True)
        flow_tangent = (flow_normalized * tangents).sum(dim=-1, keepdim=True)
        flow_magnitude = torch.linalg.vector_norm(
            flow_normalized,
            dim=-1,
            keepdim=True,
        )

        previous_tangent = _normalize_vectors(
            previous_edges,
            self.config.scale_epsilon,
        )
        next_tangent = _normalize_vectors(
            next_edges,
            self.config.scale_epsilon,
        )
        curvature = 1.0 - (previous_tangent * next_tangent).sum(
            dim=-1,
            keepdim=True,
        )

        node_features = torch.cat(
            (
                points_normalized,
                normals,
                flow_normalized,
                flow_normal,
                flow_tangent,
                flow_magnitude,
                previous_spacing,
                next_spacing,
                curvature,
            ),
            dim=-1,
        )

        geometry_features = torch.cat(
            (points_normalized, normals, flow_normalized),
            dim=-1,
        )

        cumulative_spacing = torch.cumsum(previous_spacing.squeeze(-1), dim=1)
        perimeter = cumulative_spacing[:, -1:].clamp_min(
            self.config.scale_epsilon
        )
        arc_position = cumulative_spacing / perimeter
        return (
            node_features,
            geometry_features,
            arc_position,
            scale.log().unsqueeze(-1),
            tangents,
        )


class BoundaryEdgeConv(nn.Module):
    """Message passing over cyclic boundary neighbors."""

    def __init__(
        self,
        hidden_width: int,
        output_width: int,
        geometry_width: int,
        edge_offsets: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        self.edge_offsets = edge_offsets
        edge_input_width = hidden_width * 2 + geometry_width + 1
        self.message = _make_mlp(
            edge_input_width,
            output_width,
            output_width,
            dropout,
        )
        self.residual = (
            nn.Identity()
            if hidden_width == output_width
            else nn.Linear(hidden_width, output_width)
        )
        self.output_norm = nn.LayerNorm(output_width)

    def forward(self, node_features: Tensor, geometry_features: Tensor) -> Tensor:
        messages: list[Tensor] = []
        center_geometry = geometry_features
        for offset in self.edge_offsets:
            neighbor_features = torch.roll(
                node_features,
                shifts=-offset,
                dims=1,
            )
            neighbor_geometry = torch.roll(
                geometry_features,
                shifts=-offset,
                dims=1,
            )
            relative_geometry = neighbor_geometry - center_geometry
            relative_distance = torch.linalg.vector_norm(
                relative_geometry[..., :2],
                dim=-1,
                keepdim=True,
            )
            message_input = torch.cat(
                (
                    node_features,
                    neighbor_features - node_features,
                    relative_geometry,
                    relative_distance,
                ),
                dim=-1,
            )
            messages.append(self.message(message_input))

        aggregated = torch.stack(messages, dim=2).amax(dim=2)
        return self.output_norm(aggregated + self.residual(node_features))


class RelativeSelfAttention(nn.Module):
    """Self-attention with a geometric bias on point-to-point entries."""

    def __init__(
        self,
        hidden_width: int,
        attention_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_width % attention_heads != 0:
            raise ValueError("hidden_width must divide evenly by attention_heads")
        self.hidden_width = hidden_width
        self.attention_heads = attention_heads
        self.head_width = hidden_width // attention_heads
        self.scale = self.head_width**-0.5
        self.qkv = nn.Linear(hidden_width, hidden_width * 3)
        self.output = nn.Linear(hidden_width, hidden_width)
        self.dropout = nn.Dropout(dropout)
        self.bias_encoder = nn.Sequential(
            nn.Linear(4, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, attention_heads),
        )

    def _relative_bias(
        self,
        geometry_features: Tensor,
        arc_position: Tensor,
    ) -> Tensor:
        points = geometry_features[..., :2]
        normals = geometry_features[..., 2:4]
        flow = geometry_features[..., 4:6]

        point_distance = torch.cdist(points, points)
        normal_cosine = torch.einsum("bid,bjd->bij", normals, normals)
        flow_difference = torch.cdist(flow, flow)
        arc_difference = torch.abs(
            arc_position.unsqueeze(2) - arc_position.unsqueeze(1)
        )
        arc_difference = torch.minimum(arc_difference, 1.0 - arc_difference)

        pair_features = torch.stack(
            (
                point_distance,
                arc_difference,
                1.0 - normal_cosine,
                flow_difference,
            ),
            dim=-1,
        )
        bias = self.bias_encoder(pair_features)
        return bias.permute(0, 3, 1, 2)

    def forward(
        self,
        tokens: Tensor,
        geometry_features: Tensor,
        arc_position: Tensor,
    ) -> Tensor:
        batch_size, token_count, _ = tokens.shape
        qkv = self.qkv(tokens)
        qkv = qkv.reshape(
            batch_size,
            token_count,
            3,
            self.attention_heads,
            self.head_width,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        attention = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        point_bias = self._relative_bias(geometry_features, arc_position)
        attention[:, :, 1:, 1:] = attention[:, :, 1:, 1:] + point_bias
        attention = attention.softmax(dim=-1)
        attention = self.dropout(attention)

        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).reshape(batch_size, token_count, -1)
        return self.output(output)


class GraphTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_width: int,
        attention_heads: int,
        feed_forward_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_width)
        self.attention = RelativeSelfAttention(
            hidden_width,
            attention_heads,
            dropout,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(hidden_width)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_width, feed_forward_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feed_forward_width, hidden_width),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: Tensor,
        geometry_features: Tensor,
        arc_position: Tensor,
    ) -> Tensor:
        normalized = self.attention_norm(tokens)
        tokens = tokens + self.attention_dropout(
            self.attention(normalized, geometry_features, arc_position)
        )
        tokens = tokens + self.feed_forward(self.feed_forward_norm(tokens))
        return tokens


class FlowContactModel(nn.Module):
    """Predict one Contact score for every sampled 2D boundary point."""

    def __init__(self, config: FlowContactModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowContactModelConfig()
        if self.config.point_count != 256:
            raise ValueError("The current data contract requires 256 points")
        if self.config.input_feature_dim != 12:
            raise ValueError("The current feature encoder produces 12 features")

        self.feature_encoder = BoundaryFeatureEncoder(self.config)
        self.input_projection = nn.Sequential(
            nn.Linear(self.config.input_feature_dim, self.config.local_width),
            nn.LayerNorm(self.config.local_width),
            nn.GELU(),
        )
        self.edge_conv_1 = BoundaryEdgeConv(
            hidden_width=self.config.local_width,
            output_width=self.config.local_width,
            geometry_width=6,
            edge_offsets=self.config.edge_offsets,
            dropout=self.config.dropout,
        )
        self.edge_conv_2 = BoundaryEdgeConv(
            hidden_width=self.config.local_width,
            output_width=self.config.hidden_width,
            geometry_width=6,
            edge_offsets=self.config.edge_offsets,
            dropout=self.config.dropout,
        )
        self.global_token = nn.Parameter(
            torch.zeros(1, 1, self.config.hidden_width)
        )
        nn.init.normal_(self.global_token, mean=0.0, std=0.02)
        self.scale_projection = nn.Sequential(
            nn.Linear(1, self.config.hidden_width),
            nn.GELU(),
            nn.Linear(self.config.hidden_width, self.config.hidden_width),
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
    ) -> None:
        if points_local.ndim != 3 or points_local.shape[-2:] != (256, 2):
            raise ValueError("points_local must have shape [B, 256, 2]")
        if normals_local.shape != points_local.shape:
            raise ValueError("normals_local must match points_local shape")
        if flow_ref.shape != points_local.shape:
            raise ValueError("flow_ref must match points_local shape")

    def forward(
        self,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
        *,
        point_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        self._validate_inputs(points_local, normals_local, flow_ref)
        (
            node_features,
            geometry_features,
            arc_position,
            log_scale,
            _tangents,
        ) = self.feature_encoder(points_local, normals_local, flow_ref)

        encoded = self.input_projection(node_features)
        encoded = self.edge_conv_1(encoded, geometry_features)
        encoded = self.edge_conv_2(encoded, geometry_features)

        batch_size = encoded.shape[0]
        global_token = self.global_token.expand(batch_size, -1, -1)
        global_token = global_token + self.scale_projection(log_scale).unsqueeze(1)
        tokens = torch.cat((global_token, encoded), dim=1)
        for block in self.transformer:
            tokens = block(tokens, geometry_features, arc_position)

        point_tokens = tokens[:, 1:]
        global_feature = tokens[:, :1].expand(-1, self.config.point_count, -1)
        logits = self.output_head(
            torch.cat((point_tokens, global_feature), dim=-1)
        ).squeeze(-1)

        if point_mask is not None:
            if point_mask.shape != logits.shape:
                raise ValueError("point_mask must have shape [B, 256]")
            logits = logits.masked_fill(~point_mask.bool(), 0.0)

        return {
            "contact_logits": logits,
            "contact_score": torch.sigmoid(logits),
        }


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = [
    "FlowContactModel",
    "FlowContactModelConfig",
    "count_trainable_parameters",
]
