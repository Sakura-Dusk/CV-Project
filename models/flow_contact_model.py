"""Masked, boundary-aware Flow -> Contact model.

The semantic input for one query is one local geometry, one local boundary
normal per candidate, and one single-step Flow. The optional leading batch
dimension is only an implementation detail for PyTorch batching. Candidate
rows beyond the valid geometry are padding and must be ignored by every
reduction, message-passing operation, attention operation, and loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class FlowContactModelConfig:
    """Architecture and candidate-layout configuration."""

    point_count: int = 400
    base_point_count: int = 256
    input_feature_dim: int = 14
    local_width: int = 96
    hidden_width: int = 192
    transformer_layers: int = 4
    attention_heads: int = 6
    feed_forward_width: int = 384
    dropout: float = 0.1
    knn_neighbors: int = 12
    # Retained so old metadata can still be parsed. The current implementation
    # uses topology-prioritized edges with geometric KNN completion.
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


def _gather_nodes(values: Tensor, indices: Tensor) -> Tensor:
    """Gather ``values[B,N,D]`` at ``indices[B,M]``."""

    feature_dim = values.shape[-1]
    expanded = indices.unsqueeze(-1).expand(-1, -1, feature_dim)
    return torch.gather(values, dim=1, index=expanded)


class BoundaryFeatureEncoder(nn.Module):
    """Construct scale-normalized candidate and local-boundary features."""

    def __init__(self, config: FlowContactModelConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
        point_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch_size, point_count, _ = points_local.shape
        mask = point_mask.bool()
        valid_pair = mask.unsqueeze(1) & mask.unsqueeze(2)

        pair_distances = torch.cdist(points_local, points_local)
        pair_distances = pair_distances.masked_fill(~valid_pair, 0.0)
        scale = pair_distances.amax(dim=(-2, -1)).clamp_min(
            self.config.scale_epsilon
        )
        scale_column = scale.view(batch_size, 1, 1)

        points_normalized = points_local / scale_column
        flow_normalized = flow_ref / scale_column
        normals = _normalize_vectors(normals_local, self.config.scale_epsilon)

        base_count = min(self.config.base_point_count, point_count)
        base_points = points_normalized[:, :base_count]
        base_mask = mask[:, :base_count]

        # Extra corner-direction rows are attached to the nearest base row.
        # Their exact coincident position is retained and their normals stay
        # direction-specific in the candidate features.
        if point_count > base_count:
            extra_points = points_normalized[:, base_count:]
            extra_distances = torch.cdist(extra_points, base_points)
            extra_distances = extra_distances.masked_fill(
                ~base_mask.unsqueeze(1),
                float("inf"),
            )
            extra_parents = extra_distances.argmin(dim=-1)
            parent_indices = torch.cat(
                (
                    torch.arange(
                        base_count,
                        device=points_local.device,
                    ).view(1, -1).expand(batch_size, -1),
                    extra_parents,
                ),
                dim=1,
            )
        else:
            parent_indices = torch.arange(
                base_count,
                device=points_local.device,
            ).view(1, -1).expand(batch_size, -1)

        previous_base = torch.roll(base_points, shifts=1, dims=1)
        next_base = torch.roll(base_points, shifts=-1, dims=1)
        previous_points = _gather_nodes(previous_base, parent_indices)
        next_points = _gather_nodes(next_base, parent_indices)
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
        signed_turn = torch.atan2(
            previous_tangent[..., 0] * next_tangent[..., 1]
            - previous_tangent[..., 1] * next_tangent[..., 0],
            (previous_tangent * next_tangent).sum(dim=-1),
        ).unsqueeze(-1)
        extra_candidate = torch.zeros(
            batch_size,
            point_count,
            1,
            dtype=points_local.dtype,
            device=points_local.device,
        )
        if point_count > base_count:
            extra_candidate[:, base_count:, 0] = 1.0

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
                signed_turn,
                extra_candidate,
            ),
            dim=-1,
        )
        geometry_features = torch.cat(
            (points_normalized, normals, flow_normalized),
            dim=-1,
        )

        base_spacing = torch.linalg.vector_norm(
            base_points - previous_base,
            dim=-1,
        )
        base_spacing = base_spacing * base_mask.to(base_spacing.dtype)
        perimeter = base_spacing.sum(dim=1, keepdim=True).clamp_min(
            self.config.scale_epsilon
        )
        base_arc_position = torch.cumsum(base_spacing, dim=1) / perimeter
        arc_position = _gather_nodes(
            base_arc_position.unsqueeze(-1),
            parent_indices,
        ).squeeze(-1)

        valid_column = mask.unsqueeze(-1)
        node_features = node_features.masked_fill(~valid_column, 0.0)
        geometry_features = geometry_features.masked_fill(~valid_column, 0.0)
        arc_position = arc_position.masked_fill(~mask, 0.0)
        return (
            node_features,
            geometry_features,
            arc_position,
            scale.log().unsqueeze(-1),
            tangents,
            parent_indices,
        )


def _build_knn_graph(
    points: Tensor,
    point_mask: Tensor,
    neighbor_count: int,
) -> tuple[Tensor, Tensor]:
    """Build a masked geometric KNN graph for every candidate row."""

    batch_size, point_count, _ = points.shape
    distances = torch.cdist(points, points)
    valid_pairs = point_mask.unsqueeze(1) & point_mask.unsqueeze(2)
    identity = torch.eye(
        point_count,
        dtype=torch.bool,
        device=points.device,
    ).unsqueeze(0)
    distances = distances.masked_fill(
        ~valid_pairs | identity,
        float("inf"),
    )
    k = min(max(1, int(neighbor_count)), max(1, point_count - 1))
    indices = torch.topk(
        distances,
        k=k,
        dim=-1,
        largest=False,
    ).indices
    flat_indices = indices.reshape(batch_size, -1)
    neighbor_mask = _gather_nodes(
        point_mask.unsqueeze(-1).to(points.dtype),
        flat_indices,
    ).reshape(batch_size, point_count, k).bool()
    center_indices = torch.arange(
        point_count,
        device=points.device,
    ).view(1, point_count, 1)
    neighbor_mask = neighbor_mask & (indices != center_indices)
    return indices, neighbor_mask


def _build_boundary_graph(
    points: Tensor,
    point_mask: Tensor,
    parent_indices: Tensor,
    base_point_count: int,
    neighbor_count: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build a topology-prioritized graph for the candidate template.

    The first ``base_point_count`` rows are the ordered boundary samples. The
    graph always gives their previous and next boundary rows priority. Extra
    corner-direction rows connect to their parent boundary row and its two
    neighbors. Geometric KNN neighbors fill the remaining slots. This keeps
    concave boundary sides connected through the contour while retaining
    nearby geometric context.
    """

    batch_size, point_count, _ = points.shape
    base_count = min(int(base_point_count), point_count)
    topology = torch.zeros(
        batch_size,
        point_count,
        point_count,
        dtype=torch.bool,
        device=points.device,
    )
    batch_indices = torch.arange(
        batch_size,
        device=points.device,
    ).view(batch_size, 1)

    base_rows = torch.arange(
        base_count,
        device=points.device,
    ).view(1, base_count).expand(batch_size, -1)
    previous_rows = (base_rows - 1) % max(1, base_count)
    next_rows = (base_rows + 1) % max(1, base_count)
    topology[batch_indices, base_rows, previous_rows] = True
    topology[batch_indices, base_rows, next_rows] = True

    if point_count > base_count:
        extra_rows = torch.arange(
            base_count,
            point_count,
            device=points.device,
        ).view(1, -1).expand(batch_size, -1)
        extra_parents = parent_indices[:, base_count:]
        parent_previous = (extra_parents - 1) % max(1, base_count)
        parent_next = (extra_parents + 1) % max(1, base_count)
        topology[batch_indices, extra_rows, extra_parents] = True
        topology[batch_indices, extra_rows, parent_previous] = True
        topology[batch_indices, extra_rows, parent_next] = True

    identity = torch.eye(
        point_count,
        dtype=torch.bool,
        device=points.device,
    ).unsqueeze(0)
    valid_pairs = point_mask.unsqueeze(1) & point_mask.unsqueeze(2)
    topology = topology & valid_pairs & ~identity

    distances = torch.cdist(points, points)
    distances = distances.masked_fill(~valid_pairs | identity, float("inf"))
    priority_distances = distances.masked_fill(topology, -1.0)
    k = min(max(1, int(neighbor_count)), max(1, point_count - 1))
    indices = torch.topk(
        priority_distances,
        k=k,
        dim=-1,
        largest=False,
    ).indices
    neighbor_mask = _gather_nodes(
        point_mask.unsqueeze(-1).to(points.dtype),
        indices.reshape(batch_size, -1),
    ).reshape(batch_size, point_count, k).bool()
    neighbor_mask = neighbor_mask & torch.isfinite(
        torch.gather(distances, dim=2, index=indices)
    )
    topology_selected = torch.gather(
        topology,
        dim=2,
        index=indices,
    ) & neighbor_mask
    return indices, neighbor_mask, topology_selected


class BoundaryEdgeConv(nn.Module):
    """Shared message passing over geometric candidate neighbors."""

    def __init__(
        self,
        hidden_width: int,
        output_width: int,
        geometry_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        edge_input_width = hidden_width * 2 + geometry_width + 2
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

    def forward(
        self,
        node_features: Tensor,
        geometry_features: Tensor,
        neighbor_indices: Tensor,
        neighbor_mask: Tensor,
        topology_mask: Tensor,
        center_mask: Tensor,
    ) -> Tensor:
        batch_size, point_count, neighbor_count = neighbor_indices.shape
        hidden_width = node_features.shape[-1]
        geometry_width = geometry_features.shape[-1]

        flat_indices = neighbor_indices.reshape(batch_size, -1)
        neighbor_features = _gather_nodes(node_features, flat_indices)
        neighbor_features = neighbor_features.reshape(
            batch_size,
            point_count,
            neighbor_count,
            hidden_width,
        )
        neighbor_geometry = _gather_nodes(geometry_features, flat_indices)
        neighbor_geometry = neighbor_geometry.reshape(
            batch_size,
            point_count,
            neighbor_count,
            geometry_width,
        )

        center_features = node_features.unsqueeze(2)
        center_geometry = geometry_features.unsqueeze(2)
        relative_geometry = neighbor_geometry - center_geometry
        relative_distance = torch.linalg.vector_norm(
            relative_geometry[..., :2],
            dim=-1,
            keepdim=True,
        )
        message_input = torch.cat(
            (
                center_features.expand_as(neighbor_features),
                neighbor_features - center_features,
                relative_geometry,
                relative_distance,
                topology_mask.unsqueeze(-1).to(node_features.dtype),
            ),
            dim=-1,
        )
        messages = self.message(message_input)
        messages = messages.masked_fill(
            ~neighbor_mask.unsqueeze(-1),
            float("-inf"),
        )
        aggregated = messages.amax(dim=2)
        aggregated = torch.where(
            torch.isfinite(aggregated),
            aggregated,
            torch.zeros_like(aggregated),
        )
        output = self.output_norm(aggregated + self.residual(node_features))
        return output.masked_fill(~center_mask.unsqueeze(-1), 0.0)


class RelativeSelfAttention(nn.Module):
    """Self-attention with relative geometric bias and key masking."""

    def __init__(
        self,
        hidden_width: int,
        attention_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_width % attention_heads != 0:
            raise ValueError("hidden_width must divide evenly by attention_heads")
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
        point_mask: Tensor,
        bias_cache: dict[RelativeSelfAttention, Tensor] | None = None,
    ) -> Tensor:
        batch_size, token_count, hidden_width = tokens.shape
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

        attention_logits = torch.matmul(
            query,
            key.transpose(-2, -1),
        ) * self.scale
        point_bias = bias_cache.get(self) if bias_cache is not None else None
        if point_bias is None:
            point_bias = self._relative_bias(geometry_features, arc_position)
            if bias_cache is not None:
                bias_cache[self] = point_bias
        attention_logits = attention_logits.clone()
        attention_logits[:, :, 1:, 1:] = (
            attention_logits[:, :, 1:, 1:] + point_bias
        )

        token_mask = torch.cat(
            (
                torch.ones(
                    batch_size,
                    1,
                    dtype=torch.bool,
                    device=tokens.device,
                ),
                point_mask.bool(),
            ),
            dim=1,
        )
        attention_logits = attention_logits.masked_fill(
            ~token_mask[:, None, None, :],
            torch.finfo(attention_logits.dtype).min,
        )
        attention = attention_logits.softmax(dim=-1)
        attention = self.dropout(attention)

        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).reshape(
            batch_size,
            token_count,
            hidden_width,
        )
        output = self.output(output)
        return output.masked_fill(~token_mask.unsqueeze(-1), 0.0)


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
        point_mask: Tensor,
        bias_cache: dict[RelativeSelfAttention, Tensor] | None = None,
    ) -> Tensor:
        normalized = self.attention_norm(tokens)
        tokens = tokens + self.attention_dropout(
            self.attention(
                normalized,
                geometry_features,
                arc_position,
                point_mask,
                bias_cache,
            )
        )
        tokens = tokens + self.feed_forward(self.feed_forward_norm(tokens))
        token_mask = torch.cat(
            (
                torch.ones(
                    tokens.shape[0],
                    1,
                    dtype=torch.bool,
                    device=tokens.device,
                ),
                point_mask.bool(),
            ),
            dim=1,
        )
        return tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)


class FlowContactModel(nn.Module):
    """Predict one Contact score for every valid boundary configuration."""

    def __init__(self, config: FlowContactModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowContactModelConfig()
        if self.config.point_count < self.config.base_point_count:
            raise ValueError("point_count must be at least base_point_count")
        if self.config.input_feature_dim != 14:
            raise ValueError("The current feature encoder produces 14 features")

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
            dropout=self.config.dropout,
        )
        self.edge_conv_2 = BoundaryEdgeConv(
            hidden_width=self.config.local_width,
            output_width=self.config.hidden_width,
            geometry_width=6,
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
        point_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, bool]:
        unbatched = points_local.ndim == 2
        if unbatched:
            points_local = points_local.unsqueeze(0)
            normals_local = normals_local.unsqueeze(0)
            flow_ref = flow_ref.unsqueeze(0)
            if point_mask is not None:
                point_mask = point_mask.unsqueeze(0)

        if points_local.ndim != 3 or points_local.shape[-1] != 2:
            raise ValueError("points_local must have shape [N, 2] or [B, N, 2]")
        batch_size, point_count, _ = points_local.shape
        if point_count < self.config.base_point_count:
            raise ValueError(
                "input candidate count must be at least base_point_count"
            )
        if point_count > self.config.point_count:
            raise ValueError(
                f"input candidate count {point_count} exceeds configured "
                f"capacity {self.config.point_count}"
            )
        if normals_local.shape != points_local.shape:
            raise ValueError("normals_local must match points_local shape")
        if flow_ref.shape != points_local.shape:
            raise ValueError("flow_ref must match points_local shape")

        if point_mask is None:
            point_mask = torch.ones(
                batch_size,
                point_count,
                dtype=torch.bool,
                device=points_local.device,
            )
        elif point_mask.shape != (batch_size, point_count):
            raise ValueError(
                "point_mask must have shape [N] or [B, N] matching candidates"
            )
        else:
            point_mask = point_mask.bool()

        if not bool(point_mask.any(dim=1).all()):
            raise ValueError("every sample must contain at least one valid candidate")
        return (
            points_local,
            normals_local,
            flow_ref,
            point_mask,
            unbatched,
        )

    def forward(
        self,
        points_local: Tensor,
        normals_local: Tensor,
        flow_ref: Tensor,
        *,
        point_mask: Tensor | None = None,
        bias_cache: dict[RelativeSelfAttention, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Score a Flow. An optional inference cache is local to one geometry,
        mask and set of pairwise Flow distances. Clear it when any of these change.
        """
        if bias_cache is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("Relative bias caching requires evaluation without gradients")
        (
            points_local,
            normals_local,
            flow_ref,
            point_mask,
            unbatched,
        ) = self._validate_inputs(
            points_local,
            normals_local,
            flow_ref,
            point_mask,
        )
        (
            node_features,
            geometry_features,
            arc_position,
            log_scale,
            _tangents,
            parent_indices,
        ) = self.feature_encoder(
            points_local,
            normals_local,
            flow_ref,
            point_mask,
        )

        neighbor_indices, neighbor_mask, topology_mask = _build_boundary_graph(
            geometry_features[..., :2],
            point_mask,
            parent_indices,
            self.config.base_point_count,
            self.config.knn_neighbors,
        )
        encoded = self.input_projection(node_features)
        encoded = self.edge_conv_1(
            encoded,
            geometry_features,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            point_mask,
        )
        encoded = self.edge_conv_2(
            encoded,
            geometry_features,
            neighbor_indices,
            neighbor_mask,
            topology_mask,
            point_mask,
        )

        batch_size, point_count, _ = encoded.shape
        global_token = self.global_token.expand(batch_size, -1, -1)
        global_token = global_token + self.scale_projection(log_scale).unsqueeze(1)
        tokens = torch.cat((global_token, encoded), dim=1)
        for block in self.transformer:
            tokens = block(
                tokens,
                geometry_features,
                arc_position,
                point_mask,
                bias_cache,
            )

        point_tokens = tokens[:, 1:]
        global_feature = tokens[:, :1].expand(-1, point_count, -1)
        logits = self.output_head(
            torch.cat((point_tokens, global_feature), dim=-1)
        ).squeeze(-1)
        logits = logits.masked_fill(~point_mask, 0.0)

        outputs = {
            "contact_logits": logits,
            "contact_score": torch.sigmoid(logits).masked_fill(
                ~point_mask,
                0.0,
            ),
        }
        if unbatched:
            return {key: value[0] for key, value in outputs.items()}
        return outputs


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


__all__ = [
    "FlowContactModel",
    "FlowContactModelConfig",
    "count_trainable_parameters",
]
