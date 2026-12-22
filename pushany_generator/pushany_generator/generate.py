"""PushAny 角点施力数据生成器，按两批各 6 个形状的采集配置合并。

使用 Linux x86-64 和 Python 3.12，在本目录运行
    python -m pip install -r requirements.txt
    chmod +x vendor/plan
    python generate.py --out data --samples 3000 --workers 14 --training-only

默认选择原任务的 12 个形状，--samples 按每个形状计数，省略时 random 每种生成 1 份。
默认 random，种子 20261210，follow，continuous，400 行，角点法向步长 30°。
每份 NPZ 只含 points_local、normals_local、flow_ref、candidate_mask 和 contact_score。
--training-only 写到 training/<模式>/pushany/<形状>/sample_NNN.npz。
省略该选项时写到 runs/pushany/<形状>/sample_NNN/<模式>/logit_T0.40_c0.90.npz。

仅生成指定形状或指定刚体位姿 (x, y, 弧度)
    python generate.py --out subset --shapes upper-Q lower-a --samples 1 --training-only
    python generate.py --out pair --shapes geo-star --start 220 210 0.2 --goal 270 250 -0.3

第二批默认读 assets/fixed 中的原始几何，修改字形或几何算法后加 --rebuild-geometry。
修改 bitstar/ 下的 C++ 后，重新编译并选择新程序
    bash bitstar/build.sh
    python generate.py --planner bitstar/build/plan --out local_data --shapes geo-star
场景种子只控制位姿采样，BIT* 搜索有独立随机源，绕行时首段可能变化。
"""

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import pymunk
import shapely as sh
from pymunk import Vec2d
from scipy.special import expit, logit
from shapely.errors import GEOSException

if __package__:
    from .vendor import analytic_geometry as v4
    from .vendor.analytic_env import AnalyticRawEnv
    from .vendor.analytic_import import import_source
else:
    from vendor import analytic_geometry as v4
    from vendor.analytic_env import AnalyticRawEnv
    from vendor.analytic_import import import_source

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
FONT = ASSETS / "fonts" / "DejaVuSans-Bold.ttf"
PILOT = json.loads((ASSETS / "pilot.json").read_text(encoding="utf8"))
PLAN = HERE / "vendor" / "plan"
PLAN_SHA = "7d99178b47f10374a1db943af407b859faa4084ec2fd9c1ada55972f06536cb7"

# 两次采集均从 sample_000 开始，形状顺序和工作进程数不参与随机种子计算。
FIRST_BATCH = ("geo-star", "upper-G", "upper-W", "upper-U", "square-ring", "upper-F")
SECOND_BATCH = ("upper-O", "lower-r", "lower-s", "upper-X", "upper-Q", "lower-a")
SHAPES = FIRST_BATCH + SECOND_BATCH
FILES = {"geo-star": "star.json", "square-ring": "square-ring.json"}
LETTERS = {key: key.split("-")[1] for key in SHAPES if key not in FILES}
RANDOM_SEED = 20261210

N = 256
GAP, STROKE = 2.0, 56.0
BANDS = {"near": (0.0, 64.0), "medium": (64.0, 192.0), "far": (192.0, 300.0), "across": (300.0, None)}
CYCLE = ("across", "near", "far", "medium", "across", "far")
YAW_DEG = ((90.0, 180.0), (0.0, 10.0), (10.0, 90.0))

DEFAULT_STEP = 30.0
TURN_THRESHOLD = 5.0

DEFAULT_CAPACITY = 400
VECTORS = ("points_local", "normals_local", "flow_ref")
INPUTS = (*VECTORS, "candidate_mask")
FIELDS = (*INPUTS, "contact_score")

DT = 0.01
CONTROL_HZ = 10
CONTROLS = 10
STEPS = CONTROLS * int(1 / (DT * CONTROL_HZ))
KP, KV = 100.0, 20.0
MODES = ("fixed", "follow")
PROFILES = ("continuous", "gym")
WALLS = (((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506)))

TEMPERATURE, SCORE_CENTER = 0.4, 0.9
SCORE = f"logit_T{TEMPERATURE:.2f}_c{SCORE_CENTER:.2f}"


# 1. 解析几何和角点方向。孔洞参与质量、碰撞和覆盖率计算，候选只取外轮廓。


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def world(local, pose):
    return np.asarray(local) @ rotation(pose[2]).T + pose[:2]


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def planner_outline(ring, count=64):
    """沿碰撞网格的外环等弧长取 64 点，首点为首顶点。"""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(edge, axis=1)
    ends = length.cumsum()
    arc = np.linspace(0, length.sum(), count, endpoint=False)
    i = np.searchsorted(ends, arc, side="right")
    return ring[i] + edge[i] * ((arc - np.r_[0.0, ends][i]) / length[i])[:, None]


@dataclass(frozen=True)
class Source:
    path: Path
    character: str | None = None
    component: int | None = None


def source_options(parser):
    parser.add_argument("--source", type=Path, help="自定义 JSON、SVG、图片、字体或 v4 资产目录")
    parser.add_argument("--character", help="从 TTF 或 OTF 字体中选取一个字符")
    parser.add_argument("--component-index", type=int, help="选择自定义轮廓的连通分量")


def parse_source(args, parser):
    if args.source is None:
        if args.character is not None or args.component_index is not None:
            parser.error("--character and --component-index require --source")
        return None
    if args.source.is_dir() and (args.character is not None or args.component_index is not None):
        parser.error("A v4 asset directory already identifies one shape")
    return Source(args.source.resolve(), args.character, args.component_index)


def build_geometry(key, source=None):
    """从 JSON、字体或外部输入构造 v4 质心坐标系、惯量、碰撞网格与采样点。"""
    config = v4.AnalyticConfig(corner_degrees=TURN_THRESHOLD, direction_step_degrees=DEFAULT_STEP)
    if key == "custom" and source:
        if source.path.is_dir():
            asset = v4.load_asset(source.path)
            config = replace(asset.config, corner_degrees=TURN_THRESHOLD, direction_step_degrees=DEFAULT_STEP)
            region = asset.source
        else:
            region, _ = import_source(
                source.path, character=source.character, component_index=source.component
            )
    elif key in FILES:
        region, _ = import_source(ASSETS / FILES[key])
    elif key in LETTERS:
        region, _ = import_source(FONT, character=LETTERS[key])
    else:
        raise ValueError(f"Unknown PushAny shape {key!r}")
    return v4.build_asset(region, config, exterior_only=True)


@dataclass(frozen=True)
class AnalyticShape:
    key: str
    asset: v4.AnalyticAsset
    normals: np.ndarray
    parents: np.ndarray

    @property
    def rings(self):
        return self.asset.rings

    @cached_property
    def center(self):
        # 这 12 个物体的规划中心均为材料质心，在 v4 局部系中为零。
        return np.zeros(2)

    @cached_property
    def outline64(self):
        return planner_outline(self.rings[0])


@dataclass(frozen=True)
class Candidates:
    shape: AnalyticShape
    n_max: int

    @cached_property
    def body_points(self):
        return self.shape.asset.candidates.parent_points_local[self.shape.parents]

    @property
    def body_normals(self):
        return self.shape.normals

    @property
    def n_valid(self):
        return len(self.body_normals)

    @property
    def arrays(self):
        points = np.zeros((self.n_max, 2), dtype=np.float32)
        normals = np.zeros_like(points)
        points[: self.n_valid] = self.body_points
        normals[: self.n_valid] = self.body_normals
        return {
            "points_local": points,
            "normals_local": normals,
            "candidate_mask": np.arange(self.n_max) < self.n_valid,
        }

    def fields(self, scene):
        if scene.shape is not self.shape:
            raise ValueError("Use this candidate set's shape to plan the scene")
        result = self.arrays
        pts = self.shape.asset.candidates.parent_points_local
        displacement = world(pts, scene.short_goal) - world(pts, scene.start)
        flow = np.zeros_like(result["points_local"])
        flow[: self.n_valid] = (displacement @ rotation(scene.start[2]))[self.shape.parents]
        return {
            "points_local": result["points_local"],
            "normals_local": result["normals_local"],
            "flow_ref": flow,
            "candidate_mask": result["candidate_mask"],
        }


def fixed_geometry(key):
    """读回第二批采集时固定的双精度几何，三角形索引按各环拼接后的顺序编号。"""
    data = json.loads((ASSETS / "fixed" / f"{key}.json").read_text(encoding="utf8"))
    rings = tuple(np.asarray(r, dtype=float) for r in data["rings"])
    vertices = np.vstack(rings)
    parts = tuple(vertices[np.asarray(data["triangles"], dtype=np.intp)])
    reference = data["reference_rings"]
    arrays = {
        name: np.asarray(values, dtype=dtype)
        for name, (dtype, values) in data["candidates"].items()
    }
    metadata = data["metadata"]
    metadata["centroid_source"] = np.asarray(metadata["centroid_source"])
    asset = v4.AnalyticAsset(
        config=v4.AnalyticConfig(**data["config"]),
        source=v4._restore_region(data["source"]),
        semantic=v4._restore_region(data["semantic"]),
        rings=rings,
        mesh_spans=tuple(np.asarray(s) for s in data["mesh_spans"]),
        convex_parts=parts,
        polygon=sh.Polygon(rings[0], rings[1:]),
        reference_polygon=sh.Polygon(reference[0], reference[1:]),
        candidates=v4.CandidateSet(**arrays),
        **metadata,
    )
    normals = np.asarray(data["normals"], dtype=float)
    parents = np.asarray(data["parents"], dtype=np.intp)
    for array in (*rings, *parts, *asset.mesh_spans, *arrays.values(), normals, parents, asset.centroid_source):
        array.setflags(write=False)
    return AnalyticShape(key, asset, normals, parents)


@lru_cache(maxsize=64)
def make_candidates(
    key, n_max=DEFAULT_CAPACITY, direction_step_deg=DEFAULT_STEP, *, source=None, rebuild_geometry=False
):
    """在 256 个外轮廓基础点后，按凸角和凹角的有符号转角补齐方向。"""
    if not np.isfinite(direction_step_deg) or not 0 < direction_step_deg <= 90:
        raise ValueError("Direction spacing must be in (0, 90] degrees")
    if not isinstance(n_max, (int, np.integer)) or n_max < N:
        raise ValueError(f"N_max must allow at least {N} base points")
    if key in SECOND_BATCH and not rebuild_geometry and direction_step_deg == 30.0 and n_max == 400:
        return Candidates(fixed_geometry(key), n_max)
    asset = build_geometry(key, source)
    base = asset.candidates
    if np.any(base.ring_id != 0) or asset.report["rings"][0]["base_count"] != N:
        raise ValueError("All 256 base rows and every corner must lie on the exterior")
    if asset.config.n_base != N or not base.candidate_mask.all() or not np.all(base.corner_id[:N] == -1):
        raise ValueError("Invalid v4 analytic base candidates")
    # 每个角包含两侧法向，中间取完整步长，最后一个间隔可短于指定步长。
    fans = []
    required = N
    for j in range(asset.report["corner_count"]):
        ids = np.flatnonzero(base.corner_id == j)
        left, right = base.normals_local[ids[[0, -1]]]
        cross = left[0] * right[1] - left[1] * right[0]
        turn = np.arctan2(cross, left @ right)
        if direction_step_deg * n_max < abs(np.rad2deg(turn)):
            raise ValueError("Direction spacing too small for N_max")
        count = 1 + int(np.ceil(abs(np.rad2deg(turn)) / direction_step_deg - 1e-12))
        required += count
        fans.append((base.parent_index[ids[0]], left, right, np.sign(turn), count))
    if n_max < required:
        raise ValueError(
            f"{key} requires {required} candidates, N_max={n_max}. "
            "Increase --n-max or --direction-step-deg. No rows were truncated."
        )
    parents = np.arange(required)
    normals = np.empty((required, 2), dtype=float)
    normals[:N] = base.normals_local[:N]
    first = N
    for parent, left, right, sign, count in fans:
        ids = slice(first, first + count)
        parents[ids] = parent
        angles = np.deg2rad(np.arange(count) * direction_step_deg * sign)
        normals[ids] = [rotation(a) @ left for a in angles]
        normals[first], normals[first + count - 1] = left, right
        first += count
    normals.setflags(write=False)
    parents.setflags(write=False)
    return Candidates(AnalyticShape(key, asset, normals, parents), n_max)


def check_native_mesh(env, shape):
    """The simulated body must cover exactly the v4 material, including all holes."""
    asset = shape.asset
    parts = [sh.Polygon(item.get_vertices()) for item in env.block.shapes]
    material = sh.union_all(parts)
    eps = asset.config.decomposition_tolerance * asset.polygon.area
    if not (
        len(parts) == len(asset.convex_parts)
        and material.is_valid
        and material.geom_type == "Polygon"
        and len(material.interiors) == len(asset.rings) - 1
        and material.symmetric_difference(asset.polygon).area <= eps
        and abs(sum(p.area for p in parts) - asset.polygon.area) <= eps
        and env.block.mass == asset.mass
        and env.block.moment == asset.moment
        and env.block.center_of_gravity == (0, 0)
    ):
        raise ValueError(f"PushAny Gym body differs from v4 geometry for {shape.key}")


# 2. 位姿采样、BIT* 规划和第一步参考目标。


@dataclass(frozen=True)
class Scene:
    shape: AnalyticShape
    sample: int
    seed: int
    start: np.ndarray
    final_goal: np.ndarray
    path: np.ndarray
    short_goal: np.ndarray
    source: str
    band: str
    attempts: int = 1
    rejections: int = 0

    @property
    def name(self):
        return f"sample_{self.sample:03d}"


def first_step(start, path, center):
    """首段在规划中心处最多平移 17 个桌面单位，转角最多 0.21 rad。"""
    here = world(center, start)
    delta = world(center, path[1]) - here
    xy = here + delta * min(1.0, 17.0 / max(np.linalg.norm(delta), 1e-8))
    angle = start[2] + np.clip(wrap(path[1, 2] - start[2]), -0.21, 0.21)
    return np.r_[xy - center @ rotation(angle).T, angle]


class NoPath(RuntimeError):
    pass


@lru_cache
def check_planner(executable=PLAN):
    executable = Path(executable).resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"BIT* executable not found: {executable}")
    # 只对随包原版核对固定哈希，显式指定的本地构建允许修改算法。
    if executable == PLAN.resolve() and sha256(executable.read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError(f"BIT* executable checksum mismatch: {executable}")
    if not os.access(executable, os.X_OK):
        raise PermissionError(f"Run chmod +x '{executable}' to enable BIT*")
    return executable


def plan(shape, start, goal, planner=PLAN):
    executable = check_planner(planner)
    a, b = [np.r_[world(shape.center, p) / 512, wrap(p[2])] for p in (start, goal)]
    xy = (shape.outline64 - shape.center) / 512
    # 第七项是整数轮廓点数，随后才是各点的 x、y。
    request = " ".join(map(str, [*a, *b, len(xy), *xy.ravel()]))
    ans = subprocess.run([executable], input=request, capture_output=True, text=True, timeout=8, check=False)
    if ans.returncode == 3:
        raise NoPath(ans.stderr[-300:] or "BIT* returned no feasible path")
    ans.check_returncode()
    path = np.array([list(map(float, line.split())) for line in ans.stdout.splitlines()])
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Malformed BIT* path")
    path[:, :2] *= 512
    for pose in path:
        pose[:2] -= shape.center @ rotation(pose[2]).T
    return path, first_step(start, path, shape.center)


def fits(shape, start, goal):
    blocks = np.vstack([world(shape.rings[0], p) for p in (start, goal)])
    return bool(np.all((blocks > 7) & (blocks < 504)))


def given_scene(shape, start, goal, seed=41, i=0, planner=PLAN):
    a, b = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if not all(x.shape == (3,) and np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Expected two finite Gym poses [x, y, radians]")
    if not fits(shape, a, b):
        raise ValueError("Object intersects a table wall at the supplied start or goal")
    return Scene(shape, i, seed + i, a, b, *plan(shape, a, b, planner), "given", "given")


def sample_scene(shape, i, seed, strategy="random", planner=PLAN):
    if strategy not in ("pilot", "random", "stratified"):
        raise ValueError(strategy)
    if strategy == "pilot":
        row = PILOT["scenes"][i]
        # 按规划中心迁移 pilot 的起终位姿，每个形状独立规划。
        shift = np.array(PILOT["planner_center"]) - shape.center
        a, b = [np.array(row[k]) for k in ("start", "final_goal")]
        for p in (a, b):
            p[:2] += shift @ rotation(p[2]).T
        fallback = "same_band_clearance"
        if fits(shape, a, b):
            try:
                return Scene(shape, i, seed + i, a, b, *plan(shape, a, b, planner), "pilot", row["distance_band"])
            except (NoPath, subprocess.TimeoutExpired):
                fallback = "same_band_planning"
        source = fallback
    else:
        source = strategy
    rng = np.random.default_rng([seed, i])
    block, slot = divmod(i, len(CYCLE))
    band = CYCLE[slot]
    low, high = BANDS[band]
    yaw_lo, yaw_hi = YAW_DEG[(slot + block) % 3]
    sign = 1 if (slot + block) % 2 == 0 else -1
    failed = 0
    for proposal in range(1, 20001):
        centers = rng.uniform(7.0, 504.0, size=(2, 2))
        if strategy == "random":
            angles = rng.uniform(-np.pi, np.pi, size=2)
        else:
            distance = np.linalg.norm(centers[1] - centers[0])
            if distance < low or (high is not None and distance >= high):
                continue
            yaw = rng.uniform(-np.pi, np.pi)
            angles = yaw, wrap(yaw + sign * np.deg2rad(rng.uniform(yaw_lo, yaw_hi)))
        a, b = [np.r_[xy - shape.center @ rotation(alpha).T, alpha] for xy, alpha in zip(centers, angles)]
        if not fits(shape, a, b):
            continue
        try:
            path, step = plan(shape, a, b, planner)
        except (NoPath, subprocess.TimeoutExpired):
            failed += 1
            if failed >= 12:
                raise NoPath(f"12 failed plans for {shape.key} sample {i}")
            continue
        return Scene(
            shape,
            i,
            seed + i,
            a,
            b,
            path,
            step,
            source,
            "random" if strategy == "random" else band,
            proposal,
            failed,
        )
    raise ValueError(f"No feasible pose pair for {shape.key} sample {i}")


def resolve_scene(candidates, idx, sampling="random", seed=None, start=None, goal=None, planner=PLAN):
    """随机或分层采样时，连续 12 次规划失败后按原任务规则换种子再试一组。"""
    if (start is None) != (goal is None):
        raise ValueError("Supply both --start and --goal")
    if seed is None:
        seed = RANDOM_SEED if sampling == "random" else PILOT["seed"]
    shape = candidates.shape
    if start is not None:
        return given_scene(shape, start, goal, seed, idx, planner)
    try:
        return sample_scene(shape, idx, seed, sampling, planner)
    except NoPath:
        strategy = "stratified" if sampling == "pilot" else sampling
        scene = sample_scene(shape, idx, seed + 1, strategy, planner)
        return replace(scene, source="same_band_planning" if sampling == "pilot" else strategy)


# 3. 每个候选独立建立同一初态的刚体，在同一材料点上执行 100 个物理子步。


@dataclass(frozen=True)
class ForceConfig:
    mode: Literal["fixed", "follow"]
    profile: Literal["continuous", "gym"] = "continuous"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Force direction must be one of {MODES}")
        if self.profile not in PROFILES:
            raise ValueError(f"Force timing must be one of {PROFILES}")


@lru_cache
def normal_profile(bias, slop, profile):
    """一维 PD 正推的等效接触速度，包含求解器消除穿透的偏置速度。

    所有形状与目标使用同一时序。Pymunk 先积分位置再更新速度，
    因而第 k 步施力产生的速度从第 k+1 步开始改变位置。
    """
    speed = np.zeros(STEPS + 1)
    motor = velocity = surface = 0.0
    beta = 1.0 - bias**DT
    for k in range(1, STEPS + 1):
        velocity += (KP * (GAP + STROKE - motor) - KV * velocity) * DT
        motor += velocity * DT
        surface += speed[k - 1] * DT
        penetration = motor - GAP - surface
        if penetration > 0:
            speed[k] = velocity + beta * max(penetration - slop, 0.0) / DT
    if profile == "continuous":
        # 平滑单步脱离，同时保留三步积分和首次接触的时刻。
        gaps = np.flatnonzero((speed[1:-1] == 0) & (speed[:-2] > 0) & (speed[2:] > 0)) + 1
        for gap in gaps:
            window = speed[gap - 1 : gap + 2]
            window[:] = window.mean()
        if not (speed[np.flatnonzero(speed)[0] :] > 0).all():
            raise RuntimeError("Unexpected multi-step gap in the pinned PD response")
    elif profile != "gym":
        raise ValueError(profile)
    speed.setflags(write=False)
    return speed


def _add_table(space):
    walls = [pymunk.Segment(space.static_body, a, b, 2.0) for a, b in WALLS]
    for wall in walls:
        wall.collision_type = 3
    space.add(*walls)


@contextmanager
def plant(scene):
    """原生 v4 刚体保留全部孔洞。开始仿真前移除圆形推杆。"""
    if pymunk.version != "6.11.1":
        raise RuntimeError(f"Pymunk 6.11.1 required, got {pymunk.version}")
    env = AnalyticRawEnv(
        scene.shape.asset,
        object_pose=scene.start,
        goal_pose=scene.short_goal,
        dt=DT,
        control_hz=CONTROL_HZ,
        k_p=KP,
        k_v=KV,
        damping=0.0,
    )
    try:
        space, block = env.space, env.block
        _add_table(space)
        if (
            space.damping != 0
            or space.gravity != (0, 0)
            or env.dt != DT
            or env.control_hz != CONTROL_HZ
            or (env.k_p, env.k_v) != (KP, KV)
        ):
            raise RuntimeError("Unexpected Gym control or damping settings")
        space.remove(*env.agent.shapes, env.agent)
        if len(space.bodies) != 1 or any(isinstance(s, pymunk.Circle) for s in space.shapes):
            raise RuntimeError("Unexpected tool in point-force simulation")
        if (
            block.velocity != (0, 0)
            or block.angular_velocity
            or block.torque
            or block.force != (0, 0)
            or not np.array_equal(env.current_pose(), scene.start)
        ):
            raise RuntimeError("Expected a stationary body at the same start pose")
        yield env
    finally:
        env.close()


def rollout(env, point, outward, config: ForceConfig):
    """独立推动一次。施力点和外法向均使用刚体局部坐标。"""
    b, sp = env.block, env.space
    if env.agent in sp.bodies:
        raise ValueError("rollout requires a tool-free plant")
    p, inward = Vec2d(*point), -Vec2d(*outward)
    if not np.isfinite(point).all() or not np.isclose(inward.length, 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("A finite material point and a unit normal are required")
    d0 = inward.rotated(b.angle)
    speeds = normal_profile(sp.collision_bias, sp.collision_slop, config.profile)
    pose = np.empty((STEPS + 1, 3))
    velocity = np.empty_like(pose)
    point_xy = np.empty((STEPS + 1, 2))
    point_xy[0] = b.local_to_world(p)
    force = np.zeros_like(point_xy)
    torque = np.zeros(STEPS + 1)
    coverage = np.empty(STEPS + 1)
    wall = np.zeros(STEPS + 1, dtype=bool)
    k = 0
    applied = 0

    def on_wall(arbiter, space, data):
        wall[k] = True

    sp.add_collision_handler(1, 3).post_solve = on_wall

    def apply(body, gravity, damping, dt):
        # 此回调在位置积分之后、桌壁求解之前执行。follow 使用这一子步的新姿态。
        nonlocal applied
        at = body.local_to_world(p)
        direction = d0 if config.mode == "fixed" else inward.rotated(body.angle)
        r = at - body.local_to_world(body.center_of_gravity)
        lever = r.cross(direction)
        inverse_mass = 1.0 / body.mass + lever * lever / body.moment
        # 沿施力方向的等效质量同时考虑平动和转动，再把目标速度换算成力。
        f = direction * (speeds[k] / (dt * inverse_mass))
        if speeds[k] > 0.0:
            body.apply_force_at_world_point(f, at)
        point_xy[k] = at
        force[k] = f
        torque[k] = body.torque
        pymunk.Body.update_velocity(body, gravity, damping, dt)
        applied += 1

    b.velocity_func = apply
    try:
        for k in range(STEPS + 1):
            if k:
                sp.step(DT)
                if applied != k:  # callback exceptions cannot cross the C boundary
                    raise RuntimeError(f"Failed to integrate the force at substep {k}")
            pose[k] = (*b.position, b.angle)
            velocity[k] = (*b.velocity, b.angular_velocity)
            coverage[k] = env.coverage()
    finally:
        b.velocity_func = pymunk.Body.update_velocity
    return {
        "block_pose": pose,
        "cog_velocity": velocity,
        "point_xy": point_xy,
        "force_xy": force,
        "torque": torque,
        "coverage": coverage,
        "wall_contact": wall,
    }


# 4. 取包含初态的 101 帧中相对 BIT* 第一步的峰值材料覆盖率，按原 Logit 参数评分。


def contact_scores(peaks):
    """Logit 变换保留精确的 0 和 1。"""
    scores = peaks.copy()
    interior = (peaks > 0) & (peaks < 1)
    center = logit(SCORE_CENTER)
    scores[interior] = expit(center + (logit(peaks[interior]) - center) / TEMPERATURE)
    return scores.astype(np.float32)


FRAME_SHAPES = {
    "block_pose": (3,),
    "cog_velocity": (3,),
    "point_xy": (2,),
    "force_xy": (2,),
    "torque": (),
    "coverage": (),
    "wall_contact": (),
}


def check_probe(trace, scene, speed):
    for k, dims in FRAME_SHAPES.items():
        value = trace[k]
        if value.shape != (STEPS + 1, *dims) or not np.isfinite(value).all():
            raise ValueError(f"Incomplete or nonfinite {k}")
    coverage = trace["coverage"]
    if coverage.min() < -1e-10 or coverage.max() > 1 + 1e-10:
        raise ValueError("Out-of-range coverage")
    if not np.allclose(trace["block_pose"][0], scene.start, rtol=0, atol=1e-9):
        raise ValueError("Wrong reset pose")
    if not np.array_equal(np.linalg.norm(trace["force_xy"], axis=-1) > 0, speed > 0):
        raise ValueError("Missing or unexpected force")


def measure(scene, point, normal, config):
    with plant(scene) as env:
        speed = normal_profile(env.space.collision_bias, env.space.collision_slop, config.profile)
        trace = rollout(env, point, normal, config)
        check_probe(trace, scene, speed)
        return trace


def _peak_coverage(scene, point, normal, config):
    return np.clip(measure(scene, point, normal, config)["coverage"].max(), 0, 1)


def collect(scene, candidates, config, *, simulate_one=_peak_coverage):
    """仅对有效候选仿真。任何真实候选失败都会终止该场景。"""
    sample = candidates.fields(scene)
    peaks = np.zeros(candidates.n_max, dtype=float)
    for i in np.flatnonzero(sample["candidate_mask"]):
        try:
            peak = simulate_one(scene, candidates.body_points[i], candidates.body_normals[i], config)
            if not np.isfinite(peak) or not 0 <= peak <= 1:
                raise ValueError("Invalid peak coverage")
            peaks[i] = peak
        except (RuntimeError, ValueError, ArithmeticError, GEOSException, AssertionError) as error:
            raise RuntimeError(
                f"{scene.shape.key} {scene.name} {config.mode} candidate {i} failed"
            ) from error
    sample["contact_score"] = contact_scores(peaks)
    return sample


# 5. 按原字段顺序保存每份 NPZ。有效行由几何决定，分数为零的真实点仍保留。


def corner_groups(points, count):
    """Group adjacent equal positions after the base rows. A smooth object has no fans."""
    if count == N:
        return []
    edges = np.flatnonzero(np.any(np.diff(points[N:count], axis=0), axis=1)) + 1
    return np.split(np.arange(N, count), edges)


def validate_sample(sample, *, n_max=DEFAULT_CAPACITY):
    """Reject malformed data before writing or using it. Zero is a possible real score."""
    if set(sample) != set(FIELDS):
        raise ValueError(f"Expected exactly {FIELDS}, got {tuple(sample)}")
    for key in FIELDS:
        a = sample[key]
        shape = (n_max, 2) if key in VECTORS else (n_max,)
        dtype = np.bool_ if key == "candidate_mask" else np.float32
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype:
            raise ValueError(f"{key} must be {np.dtype(dtype)} with shape {shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite values in {key}")

    mask = sample["candidate_mask"]
    count = int(mask.sum())
    if count < N or not mask[:count].all():
        raise ValueError("candidate_mask must cover all base and corner rows followed by padding")
    points = sample["points_local"]
    groups = corner_groups(points, count)
    if len(np.unique(points[:count], axis=0)) != N + len(groups):
        raise ValueError("Only adjacent directions at a corner can repeat a position")
    for ids in groups:
        if len(ids) < 2 or len(np.unique(sample["normals_local"][ids], axis=0)) != len(ids):
            raise ValueError("Each corner needs at least two distinct normals and no duplicates")
        if not np.all(sample["flow_ref"][ids] == sample["flow_ref"][ids[0]]):
            raise ValueError("Each corner must share one flow_ref across its directions")
        x, y = sample["normals_local"][ids].astype(float).T
        angles = np.unwrap(np.arctan2(y, x))
        turns = np.diff(angles)
        if not (np.all(turns > 0) or np.all(turns < 0)) or np.any(np.abs(turns) > np.pi / 2 + 1e-6):
            raise ValueError("Corner normals must follow a signed fan")
    for key in (*VECTORS, "contact_score"):
        if np.any(sample[key][~mask] != 0):
            raise ValueError(f"Nonzero padding in {key}")
    if not np.allclose(np.linalg.norm(sample["normals_local"][mask], axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("Expected unit normals on all real candidates")
    score = sample["contact_score"]
    if np.any((score < 0) | (score > 1)):
        raise ValueError("contact_score must be within [0, 1]")


def save_sample(path, sample, *, n_max=DEFAULT_CAPACITY):
    validate_sample(sample, n_max=n_max)
    np.savez_compressed(path, **{k: sample[k] for k in FIELDS})


def run_scene(job):
    args, key, idx = job
    candidates = make_candidates(
        key, args.n_max, args.direction_step_deg,
        source=args.source, rebuild_geometry=args.rebuild_geometry,
    )
    scene = resolve_scene(
        candidates, idx, args.sampling, args.seed, args.start, args.goal, args.planner
    )
    with plant(scene) as env:
        check_native_mesh(env, candidates.shape)
    modes = MODES if args.mode == "both" else (args.mode,)
    group = Path("pushany") / key
    folder = Path("runs") / group / scene.name
    # 同一场景请求的模式全部计算成功后再写入正式目录。
    with tempfile.TemporaryDirectory(dir=args.out) as td:
        tmp = Path(td)
        for mode in modes:
            sample = collect(scene, candidates, ForceConfig(mode, args.profile))
            if args.training_only:
                path = Path("training") / mode / group / (scene.name + ".npz")
            else:
                path = folder / mode / (SCORE + ".npz")
            (tmp / path).parent.mkdir(parents=True)
            save_sample(tmp / path, sample, n_max=args.n_max)
        if args.training_only:
            for path in tmp.rglob("*.npz"):
                dest = args.out / path.relative_to(tmp)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)
        else:
            (args.out / folder.parent).mkdir(parents=True, exist_ok=True)
            (tmp / folder).rename(args.out / folder)
    print(key, scene.name, scene.source, f"{candidates.n_valid}/{args.n_max}", *modes, flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="指定尚未创建的输出目录")
    parser.add_argument("--env", choices=["pushany"], default="pushany", help=argparse.SUPPRESS)
    parser.add_argument("--planner", type=Path, default=PLAN, help="BIT* 程序，默认 vendor/plan")
    parser.add_argument(
        "--shapes", nargs="+", choices=(*SHAPES, "all"), metavar="SHAPE",
        help="默认选取两批共 12 个形状，可指定子集。可选 " + " ".join(SHAPES),
    )
    parser.add_argument("--samples", type=int, help="每个形状的场景数，random 默认 1，原任务为 3000")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数，默认 4，原任务为 14")
    parser.add_argument("--seed", type=int, help="场景采样种子，random 默认 20261210，其他默认 41")
    parser.add_argument("--sampling", choices=("random", "stratified", "pilot"), help="默认 random")
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "RAD"))
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "RAD"))
    parser.add_argument(
        "--mode", choices=(*MODES, "both"), default="follow",
        help="follow 跟随当前内法向，fixed 固定初始方向，both 同时生成两种模式",
    )
    parser.add_argument("--profile", choices=PROFILES, default="continuous", help="默认 continuous")
    parser.add_argument("--n-max", type=int, default=DEFAULT_CAPACITY, help="补齐后的行数，默认 400")
    parser.add_argument("--direction-step-deg", type=float, default=DEFAULT_STEP, help="角点步长，默认 30°")
    parser.add_argument(
        "--rebuild-geometry", action="store_true",
        help="从字体重建第二批几何。修改候选容量或法向步长后也会自动重建",
    )
    parser.add_argument(
        "--training-only", action="store_true",
        help="按采集目录 training/<模式>/pushany/<形状>/sample_NNN.npz 保存",
    )
    source_options(parser)
    a = parser.parse_args(argv)
    a.source = parse_source(a, parser)
    if a.source:
        if a.shapes:
            parser.error("--source 和 --shapes 只能指定一个")
        a.shapes = ["custom"]
    elif not a.shapes or a.shapes == ["all"]:
        a.shapes = list(SHAPES)
    elif "all" in a.shapes or len(a.shapes) != len(set(a.shapes)):
        parser.error("形状名不可重复，all 需要单独使用")
    if (a.start is None) != (a.goal is None):
        parser.error("--start 和 --goal 需要同时指定")
    if a.start is not None:
        if a.samples is not None or a.sampling is not None or len(a.shapes) != 1:
            parser.error("指定起终位姿时请选择单个形状，省略 --samples 和 --sampling")
        a.sampling = "given"
    elif a.sampling is None:
        a.sampling = "random"
    if a.seed is None:
        a.seed = RANDOM_SEED if a.sampling == "random" else PILOT["seed"]
    if a.samples is None:
        a.samples = len(PILOT["scenes"]) if a.sampling == "pilot" else 1
    if a.samples < 1 or a.workers < 1 or a.seed < 0:
        parser.error("样本数和进程数应为正整数，种子应为非负整数")
    if a.sampling == "pilot" and a.samples > len(PILOT["scenes"]):
        parser.error("pilot 只有六组位姿，需要更多场景时请选 random 或 stratified")
    if a.out.exists():
        parser.error(f"输出目录已存在，请改用新路径 {a.out}")
    return a


def generate(args):
    args.planner = check_planner(args.planner)
    for key in args.shapes:
        make_candidates(
            key, args.n_max, args.direction_step_deg,
            source=args.source, rebuild_geometry=args.rebuild_geometry,
        )
    args.out.mkdir(parents=True, exist_ok=False)
    # 原任务按样本编号轮流处理各形状，随机采样使用 [seed, i]。
    jobs = ((args, key, i) for i in range(args.samples) for key in args.shapes)
    workers = min(args.workers, len(args.shapes) * args.samples)
    if workers == 1:
        for job in jobs:
            run_scene(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(run_scene, jobs):
                pass


def main():
    generate(parse())


if __name__ == "__main__":
    main()
