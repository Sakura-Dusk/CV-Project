"""任意轮廓接入现有 gym 的小型可行性探针；不是正式导入器或采集环境。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pymunk
import shapely
from gym_pusht.envs.pusht import PushTEnv
from shapely import affinity
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union


class ProbeEnv(PushTEnv):
    def __init__(self, region: Polygon):
        self.region = orient(region, sign=1.0)
        super().__init__(obs_type="state", render_mode="rgb_array", damping=0.0)

    def _setup(self):
        # 仅在探针中复用默认初始化，再替换 T；正式版本应直接创建目标物体。
        super()._setup()
        self.space.remove(*self.block.shapes, self.block)
        walls = [s for s in self.space.shapes if isinstance(s, pymunk.Segment)]
        self.space.remove(*walls)
        self.pieces = list(shapely.constrained_delaunay_triangles(self.region).geoms)
        combined = unary_union(self.pieces)
        self.area_error = combined.symmetric_difference(self.region).area / self.region.area
        assert self.area_error < 1e-12
        assert abs(sum(p.area for p in self.pieces) - self.region.area) < 1e-9
        moment = sum(
            pymunk.moment_for_poly(p.area / self.region.area, list(p.exterior.coords)[:-1])
            for p in self.pieces
        )
        self.block = pymunk.Body(1.0, moment)
        self.block.position = (256.0, 256.0)
        self._block_shapes = [
            pymunk.Poly(self.block, list(p.exterior.coords)[:-1]) for p in self.pieces
        ]
        for shape in self._block_shapes:
            shape.friction = 0.0
            shape.elasticity = 0.0
        self.space.add(self.block, *self._block_shapes)
        self.goal_pose = np.array([256.0, 256.0, 0.0])
        self.agent.position = (100.0, 100.0)
        self.space.reindex_shapes_for_body(self.block)
        self.space.reindex_shapes_for_body(self.agent)

    def _region_at(self, pose):
        rotated = affinity.rotate(self.region, float(pose[2]), origin=(0, 0), use_radians=True)
        return affinity.translate(rotated, xoff=float(pose[0]), yoff=float(pose[1]))

    def _get_coverage(self):
        current = self._region_at([*self.block.position, self.block.angle])
        target = self._region_at(self.goal_pose)
        return current.intersection(target).area / target.area


def probe(name: str, raw: Polygon) -> dict:
    center = raw.centroid
    region = affinity.translate(raw, xoff=-center.x, yoff=-center.y)
    env = ProbeEnv(region)
    try:
        env._setup()
        same = env._get_coverage()
        env.goal_pose = np.array([1000.0, 1000.0, 0.0])
        disjoint = env._get_coverage()
        assert abs(same - 1.0) < 1e-12 and disjoint == 0.0
        env.goal_pose = np.array([256.0, 262.0, 0.0])
        coords = np.asarray(env.region.exterior.coords)[:2]
        edge = coords[1] - coords[0]
        outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
        contact = coords.mean(axis=0) + [256.0, 256.0]
        pre = contact + 17.0 * outward
        env.agent.position = tuple(pre)
        env.agent.velocity = (0.0, 0.0)
        env.space.reindex_shapes_for_body(env.agent)
        assert not env.space.shape_query(next(iter(env.agent.shapes)))
        initial = np.array([*env.block.position, env.block.angle])

        def advance(target):
            velocity = np.asarray(env.agent.velocity)
            acceleration = 50.0 * (target - np.asarray(env.agent.position)) - 14.0 * velocity
            env.agent.velocity = tuple(velocity + acceleration * 0.01)
            env.space.step(0.01)

        contact_step = None
        for step in range(60):
            target = pre - outward * (step // 3 + 1) * 0.3
            advance(target)
            if env.n_contact_points:
                contact_step = step + 1
                break
        assert contact_step is not None
        push_start = np.asarray(env.agent.position).copy()
        for cycle in range(1, 31):
            target = push_start - outward * 20.0 * cycle / 30.0
            for _ in range(3):
                advance(target)
        final = np.array([*env.block.position, env.block.angle])
        assert np.isfinite(final).all() and np.linalg.norm(final[:2] - initial[:2]) > 1.0
        obs, reward, terminated, truncated, _ = env.step(np.asarray(env.agent.position))
        frame = env.render()
        assert obs.shape == (5,) and np.isfinite(obs).all()
        assert 0.0 <= reward <= 1.0 and frame.ndim == 3
        return dict(
            name=name, holes=len(region.interiors), convex_pieces=len(env.pieces),
            relative_area_error=env.area_error, coverage_same_pose=same,
            coverage_disjoint=disjoint, first_contact_substep=contact_step,
            object_translation_after_push_px=float(np.linalg.norm(final[:2] - initial[:2])),
            object_rotation_after_push_rad=float(final[2] - initial[2]),
            observation_shape=list(obs.shape), render_shape=list(frame.shape),
            step_return_length=5, wall_count=sum(isinstance(s, pymunk.Segment) for s in env.space.shapes),
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    shapes = {
        "convex_trapezoid": Polygon([(-60, -40), (60, -40), (40, 40), (-40, 40)]),
        "concave_l": Polygon([(-60, -60), (60, -60), (60, -20), (-20, -20), (-20, 60), (-60, 60)]),
        "rectangular_ring": Polygon(
            [(-60, -60), (60, -60), (60, 60), (-60, 60)],
            [[(-30, -30), (-30, 30), (30, 30), (30, -30)]],
        ),
    }
    report = dict(
        scope="手工轮廓的 gym/Pymunk 可行性探针；未实现文件导入、256点、模型适配或正式环境",
        shapely_version=shapely.__version__, geos_version=shapely.geos_version_string,
        pymunk_version=pymunk.version, results=[probe(name, region) for name, region in shapes.items()],
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
