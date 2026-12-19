"""PushT 角点施力数据生成器。每个场景、每个模式只写一份五字段 NPZ。

使用 Linux x86-64 和 Python 3.12，保留同级 vendor 目录。在本脚本所在目录运行
    python -m pip install -r requirements.txt
    chmod +x vendor/plan
    python generate.py --out data --sampling random --samples 1 --mode follow --training-only

指定起终位姿时用 Gym 刚体坐标 (x, y, 弧度)
    python generate.py --out pair --start 220 210 0.2 --goal 270 250 -0.3 --mode both

修改 bitstar/ 中的 C++ 源码后，重新编译并显式选择新程序
    bash bitstar/build.sh
    python generate.py --planner bitstar/build/plan --out local_data --samples 1 --mode follow

默认 400 行中，前 256 行是轮廓中点，随后 8 个角各有 4 个方向，剩余 112 行补零。
训练输入为 points_local、normals_local、flow_ref、candidate_mask，监督为 contact_score。
默认路径为 runs/pusht/sample_NNN/<模式>/logit_T0.40_c0.90.npz。
--training-only 路径为 training/<模式>/pusht/sample_NNN.npz。
"""

import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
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
    from .vendor.gym_pusht.envs import PushTEnv
else:
    from vendor.gym_pusht.envs import PushTEnv

# 原生 T 的局部轮廓、训练用面积质心和 BIT* 规划中心。物理质心由 Gym 设置。
RING = np.array(
    [
        [-60.0, 0.0],
        [60.0, 0.0],
        [60.0, 30.0],
        [15.0, 30.0],
        [15.0, 120.0],
        [-15.0, 120.0],
        [-15.0, 30.0],
        [-60.0, 30.0],
    ],
    dtype=float,
)
CENTROID = np.array(sh.Polygon(RING).centroid.coords[0])
PLANNER_CENTER = np.array([-1.6853450836878983, 41.12754656982146])

# 内置的六组起终位姿供 --sampling pilot 使用。
PILOT = (
    (
        [161.71130442144593, 334.6589790581616, 2.6809419752403967],
        [353.53280130481096, 87.94501347452267, -1.4841578752600597],
    ),
    (
        [223.17388898209185, 158.89153287220213, -2.749207228744588],
        [253.93168469906834, 164.66032737330735, -2.8545204562294244],
    ),
    (
        [97.00312331611667, 447.00244419011176, -2.83300025193545],
        [60.09351135801941, 143.77695322205653, -1.6912294313415508],
    ),
    (
        [395.5096300791686, 239.25640003175934, 0.8506321344631003],
        [268.65553237155547, 400.05964754945785, -1.8673373216771432],
    ),
    (
        [319.97955726765406, 344.9510489389643, 0.26976600794087346],
        [94.48592496931552, 102.13400297920097, 0.35838119243494626],
    ),
    (
        [251.23927065152267, 178.6633731410356, 0.8752510943739358],
        [92.33375115159278, 359.23172993692697, 0.19300533948005016],
    ),
)

HERE = Path(__file__).resolve().parent
PLAN = HERE / "vendor/plan"
PLAN_SHA = "7d99178b47f10374a1db943af407b859faa4084ec2fd9c1ada55972f06536cb7"

N_BASE = 256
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

TEMPERATURE, SCORE_CENTER = 0.4, 0.9
SCORE = f"logit_T{TEMPERATURE:.2f}_c{SCORE_CENTER:.2f}"


# 1. 采样刚体位姿并调用 BIT*。参考目标取第一个后继路点，限制平移与转角。


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def world(local, pose):
    return np.asarray(local) @ rotation(pose[2]).T + pose[:2]


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def boundary(ring, count=N_BASE, midpoint=True):
    """训练候选用等弧长区间中点，BIT* 用起点在首顶点的 64 个轮廓点。"""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(edge, axis=1)
    ends = length.cumsum()
    if midpoint:
        arc = (np.arange(count) + 0.5) * length.sum() / count
        i = np.searchsorted(ends, arc)
        tangent = edge[i] / length[i, None]
        p = ring[i] + tangent * (arc - (ends - length)[i])[:, None]
        return p, np.column_stack((tangent[:, 1], -tangent[:, 0]))
    arc = np.linspace(0, length.sum(), count, endpoint=False)
    i = np.searchsorted(ends, arc, side="right")
    return ring[i] + edge[i] * ((arc - np.r_[0.0, ends][i]) / length[i])[:, None]


@dataclass(frozen=True)
class Scene:
    sample: int
    seed: int
    start: np.ndarray
    short_goal: np.ndarray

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


def plan(start, goal, planner=PLAN):
    executable = check_planner(planner)
    a, b = [np.r_[world(PLANNER_CENTER, p) / 512, wrap(p[2])] for p in (start, goal)]
    xy = (boundary(RING, 64, midpoint=False) - PLANNER_CENTER) / 512
    # 第七项必须是整数点数，随后才是各点的 x、y。
    request = " ".join(map(str, [*a, *b, len(xy), *xy.ravel()]))
    ans = subprocess.run(
        [executable], input=request, capture_output=True, text=True, timeout=8, check=False
    )
    if ans.returncode == 3:
        raise NoPath(ans.stderr[-300:] or "BIT* returned no feasible path")
    ans.check_returncode()
    path = np.array([list(map(float, line.split())) for line in ans.stdout.splitlines()])
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Malformed BIT* path")
    path[:, :2] *= 512
    for pose in path:
        pose[:2] -= PLANNER_CENTER @ rotation(pose[2]).T
    return first_step(start, path, PLANNER_CENTER)


def fits(start, goal):
    blocks = np.vstack([world(RING, p) for p in (start, goal)])
    return bool(np.all((blocks > 7) & (blocks < 504)))


def given_scene(start, goal, seed, planner=PLAN):
    a, b = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if not all(x.shape == (3,) and np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Expected two finite Gym poses [x, y, radians]")
    if not fits(a, b):
        raise ValueError("Object intersects a table wall at the supplied start or goal")
    return Scene(0, seed, a, plan(a, b, planner))


def sample_scene(i, seed, strategy, planner=PLAN):
    if strategy not in ("pilot", "stratified", "random"):
        raise ValueError(strategy)
    if strategy == "pilot":
        a, b = map(np.asarray, PILOT[i])
        if fits(a, b):
            try:
                return Scene(i, seed + i, a, plan(a, b, planner))
            except (NoPath, subprocess.TimeoutExpired):
                pass  # 沿用相同的距离和转角分组重新采样。
    # 种子决定候选位姿。BIT* 有独立随机源，绕行时中间路点可能变化。
    rng = np.random.default_rng([seed, i])
    block, slot = divmod(i, len(CYCLE))
    band = CYCLE[slot]
    low, high = BANDS[band]
    yaw_lo, yaw_hi = YAW_DEG[(slot + block) % 3]
    sign = 1 if (slot + block) % 2 == 0 else -1
    failed = 0
    for _ in range(20000):
        centers = rng.uniform(7.0, 504.0, size=(2, 2))
        if strategy == "random":
            angles = rng.uniform(-np.pi, np.pi, size=2)
        else:
            distance = np.linalg.norm(centers[1] - centers[0])
            if distance < low or (high is not None and distance >= high):
                continue
            yaw = rng.uniform(-np.pi, np.pi)
            angles = yaw, wrap(yaw + sign * np.deg2rad(rng.uniform(yaw_lo, yaw_hi)))
        a, b = [np.r_[xy - PLANNER_CENTER @ rotation(alpha).T, alpha] for xy, alpha in zip(centers, angles)]
        if not fits(a, b):
            continue
        try:
            step = plan(a, b, planner)
        except (NoPath, subprocess.TimeoutExpired):
            failed += 1
            if failed >= 12:
                raise NoPath(f"12 failed plans for PushT sample {i}")
            continue
        return Scene(i, seed + i, a, step)
    raise ValueError(f"No feasible pose pair for PushT sample {i}")


# 2. 沿外轮廓取等弧长中点，在凸角和凹角补齐两侧法向之间的方向。


@dataclass(frozen=True)
class Candidates:
    # 物理仿真保留双精度。仅在写入训练字段时转换为 float32。
    body_points: np.ndarray
    body_normals: np.ndarray
    n_max: int

    @property
    def n_valid(self):
        return len(self.body_points)

    @property
    def arrays(self):
        """掩码仅由几何决定，零分也可以是有效候选。"""
        points = np.zeros((self.n_max, 2), dtype=np.float32)
        normals = np.zeros_like(points)
        points[: self.n_valid] = self.body_points - CENTROID
        normals[: self.n_valid] = self.body_normals
        return {
            "points_local": points,
            "normals_local": normals,
            "candidate_mask": np.arange(self.n_max) < self.n_valid,
        }

    def fields(self, scene):
        result = self.arrays
        # 位移投影到初态物体坐标系。同一角点的多条法向共享位置和参考位移。
        pts, inverse = np.unique(self.body_points, axis=0, return_inverse=True)
        displacement = world(pts, scene.short_goal) - world(pts, scene.start)
        flow = np.zeros_like(result["points_local"])
        flow[: self.n_valid] = (displacement @ rotation(scene.start[2]))[inverse.reshape(-1)]
        return {
            "points_local": result["points_local"],
            "normals_local": result["normals_local"],
            "flow_ref": flow,
            "candidate_mask": result["candidate_mask"],
        }


def make_candidates(n_max=DEFAULT_CAPACITY, direction_step_deg=DEFAULT_STEP):
    """先排轮廓中点，再依次沿有符号转角展开法向，两侧端点都保留。"""
    if not np.isfinite(direction_step_deg) or not 0 < direction_step_deg <= 90:
        raise ValueError("Direction spacing must be in (0, 90] degrees")
    if not isinstance(n_max, (int, np.integer)) or n_max < N_BASE:
        raise ValueError("N_max must be an integer large enough for the full candidate set")
    v = RING
    poly = sh.Polygon(v)
    if not poly.is_valid or not poly.exterior.is_ccw or len(v) != 8 or poly.area != 6300:
        raise ValueError("Expected the native counterclockwise PushT boundary")
    edge = np.roll(v, -1, axis=0) - v
    lengths = np.linalg.norm(edge, axis=1)
    if np.any(lengths <= 2 * poly.length / N_BASE):
        raise ValueError("Line too short for the stable tangent windows")
    tangent = edge / lengths[:, None]
    side_normals = tangent[:, [1, 0]] * [1.0, -1.0]
    prev = np.roll(tangent, 1, axis=0)
    cross = prev[:, 0] * tangent[:, 1] - prev[:, 1] * tangent[:, 0]
    turns = np.rad2deg(np.arctan2(cross, (prev * tangent).sum(axis=1)))
    if np.any(np.abs(turns) <= TURN_THRESHOLD) or (turns < 0).sum() != 2:
        raise ValueError("Expected six convex and two reentrant PushT corners")
    if direction_step_deg * n_max < min(abs(turns)):
        raise ValueError("Direction spacing is too small for N_max")
    counts = [1 + int(np.ceil(abs(turn) / direction_step_deg - 1e-12)) for turn in turns]
    required = N_BASE + sum(counts)
    if n_max < required:
        raise ValueError(
            f"N_max={n_max} cannot fit {required} candidates. Increase --n-max or --direction-step-deg."
        )
    pts, normals = np.empty((2, required, 2), dtype=np.float64)
    pts[:N_BASE], normals[:N_BASE] = boundary(RING)
    first = N_BASE
    for j, (turn, count) in enumerate(zip(turns, counts, strict=True)):
        ids = slice(first, first + count)
        pts[ids] = v[j]
        # 最后一段可以短于指定步长。端点直接使用两条邻边的法向。
        angles = np.arange(count) * direction_step_deg * np.sign(turn)
        angles[-1] = turn
        normals[ids] = [rotation(a) @ side_normals[j - 1] for a in np.deg2rad(angles)]
        normals[first] = side_normals[j - 1]
        normals[first + count - 1] = side_normals[j]
        first += count
    return Candidates(pts, normals, n_max)


def check_native_mesh(env):
    """确认 Gym 两块凸碰撞形状的并集与 T 形轮廓一致。"""
    parts = [sh.Polygon(part.get_vertices()) for part in env.block.shapes]
    original = sh.Polygon(RING)
    material = sh.union_all(parts)
    if not (
        len(parts) == 2
        and all(p.is_valid and p.equals(p.convex_hull) for p in parts)
        and material.is_valid
        and material.equals(original)
        and abs(sum(p.area for p in parts) - original.area) <= 1e-10
    ):
        raise ValueError("Native collision geometry differs from the analytic T")


# 3. 每个真实候选从同一初态独立仿真。移除圆杆，保留原生 T 刚体和桌壁。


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
    """用原 Gym 的正推 PD 控制和穿透修正计算法向速度时序。

    Pymunk 先积分位置，再更新速度，第 k 步的速度在第 k+1 步产生位移。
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
        # 平滑三个孤立断触点，保持每个三步窗口的总推进量和起推时刻。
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


@contextmanager
def plant(start, target, seed):
    """每个候选都重建原生 Gym 环境并移除圆杆。"""
    if pymunk.version != "6.11.1":
        raise RuntimeError(f"Pymunk 6.11.1 required, got {pymunk.version}")
    env = PushTEnv(obs_type="state")
    env.reset(seed=seed, options={"reset_to_state": [60.0, 60.0, 256.0, 256.0, 0.0]})
    try:
        space, block = env.space, env.block
        if (
            space.damping != 0
            or space.gravity != (0, 0)
            or env.dt != DT
            or env.control_hz != CONTROL_HZ
            or (env.k_p, env.k_v) != (KP, KV)
        ):
            raise RuntimeError("The point-force calibration assumes the pinned global-pilot Gym settings")
        space.remove(*env.agent.shapes, env.agent)
        if len(space.bodies) != 1 or any(isinstance(s, pymunk.Circle) for s in space.shapes):
            raise RuntimeError("Unexpected tool in the force simulation")
        env.goal_pose = np.array(target, dtype=float)
        # 旋转会移动刚体原点，需要先设角度再设位置。
        block.angle = float(start[2])
        block.position = tuple(start[:2])
        block.velocity = block.force = (0.0, 0.0)
        block.angular_velocity = block.torque = 0.0
        space.reindex_shapes_for_body(block)
        yield env
    finally:
        env.close()


def rollout(env, point, outward, config: ForceConfig):
    """固定同一个材料点。fixed 固定初始世界方向，follow 随刚体旋转。"""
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

    env.collision_handeler.post_solve = on_wall

    def apply(body, gravity, damping, dt):
        # 在位置积分后、碰墙求解前计算当前作用点和方向，避免沿用上一帧姿态。
        nonlocal applied
        at = body.local_to_world(p)
        direction = d0 if config.mode == "fixed" else inward.rotated(body.angle)
        r = at - body.local_to_world(body.center_of_gravity)
        lever = r.cross(direction)
        inverse_mass = 1.0 / body.mass + lever * lever / body.moment
        # 按有效质量把参考法向速度换成力，平动和转动响应由 Pymunk 积分。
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
                if applied != k:  # 防止底层回调失败后继续写分数
                    raise RuntimeError(f"Failed to integrate the force at substep {k}")
            pose[k] = (*b.position, b.angle)
            velocity[k] = (*b.velocity, b.angular_velocity)
            coverage[k] = env._get_coverage()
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


# 4. 取含初态的 101 帧峰值覆盖率，做逐点评分。只给真实候选施力，填充行保持零。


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


def _peak_coverage(scene, point, normal, config):
    # 轨迹只在内存中用于计算和检查。
    with plant(scene.start, scene.short_goal, scene.seed) as env:
        speed = normal_profile(env.space.collision_bias, env.space.collision_slop, config.profile)
        trace = rollout(env, point, normal, config)
        check_probe(trace, scene, speed)
        return np.clip(trace["coverage"].max(), 0.0, 1.0)


def collect(scene, candidates, config):
    """逐点计算峰值覆盖率，真实候选失败时终止该场景。"""
    sample = candidates.fields(scene)
    peaks = np.zeros(candidates.n_max, dtype=np.float64)
    for i in np.flatnonzero(sample["candidate_mask"]):
        try:
            peak = _peak_coverage(scene, candidates.body_points[i], candidates.body_normals[i], config)
            if not np.isfinite(peak) or not 0 <= peak <= 1:
                raise ValueError("Invalid peak coverage")
            peaks[i] = peak
        except (RuntimeError, ValueError, ArithmeticError, GEOSException, AssertionError) as error:
            raise RuntimeError(f"{scene.name} {config.mode} candidate {i} failed") from error
    sample["contact_score"] = contact_scores(peaks)
    return sample


# 5. 严格检查五个字段。双模式下两份样本都通过才发布该场景。


def validate_sample(sample, *, n_max=DEFAULT_CAPACITY):
    """核对维度、类型、法向、角点分组和掩码，填充行的数值字段必须为零。"""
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
    # 每个角至少包含两侧的单位外法向。
    base, corners = N_BASE, len(RING)
    if count < base + corners * 2 or (count - base) % corners or not mask[:count].all():
        raise ValueError("candidate_mask must cover all base and corner rows followed by padding")
    for key in ("points_local", "flow_ref"):
        groups = sample[key][base:count].reshape(corners, -1, 2)
        if not np.all(groups == groups[:, :1]):
            raise ValueError(f"Each corner must share one {key} across its directions")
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
    args, idx = job
    scene = (
        sample_scene(idx, args.seed, args.sampling, args.planner)
        if args.start is None
        else given_scene(args.start, args.goal, args.seed, args.planner)
    )
    candidates = make_candidates(args.n_max, args.direction_step_deg)
    modes = MODES if args.mode == "both" else (args.mode,)
    folder = Path("runs") / "pusht" / scene.name
    # 先写入临时目录，确保两种模式都算完后才移动到正式路径。
    with tempfile.TemporaryDirectory(dir=args.out) as td:
        tmp = Path(td)
        for mode in modes:
            sample = collect(scene, candidates, ForceConfig(mode, args.profile))
            if args.training_only:
                path = Path("training") / mode / "pusht" / (scene.name + ".npz")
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
    print(scene.name, *modes, flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="指定一个尚未创建的输出目录")
    parser.add_argument(
        "--planner", type=Path, default=PLAN, metavar="PATH", help="BIT* 可执行文件，默认 vendor/plan"
    )
    parser.add_argument("--env", choices=["pusht"], default="pusht", help=argparse.SUPPRESS)
    parser.add_argument(
        "--mode",
        choices=(*MODES, "both"),
        default="both",
        help="fixed 固定初始施力方向，follow 跟随当前法向，默认两种都生成",
    )
    parser.add_argument(
        "--profile", choices=PROFILES, default="continuous", help="施力时序，默认 continuous"
    )
    parser.add_argument(
        "--n-max", type=int, default=DEFAULT_CAPACITY, help="补齐后的总行数，默认 %(default)s"
    )
    parser.add_argument(
        "--direction-step-deg", type=float, default=DEFAULT_STEP, help="角点法向间隔，默认 30 度"
    )
    parser.add_argument(
        "--sampling",
        choices=("pilot", "stratified", "random"),
        default="pilot",
        help="内置、分层或随机采样，默认 pilot",
    )
    parser.add_argument("--samples", type=int, help="场景数，pilot 默认 6，其余默认 1")
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "RAD"))
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "RAD"))
    parser.add_argument("--seed", type=int, help="采样种子，random 默认 20261210，其余默认 41")
    parser.add_argument("--workers", type=int, default=4, help="并行场景数，默认 4")
    parser.add_argument(
        "--training-only", action="store_true", help="按 training/<模式>/pusht/sample_NNN.npz 保存"
    )
    a = parser.parse_args(argv)
    if (a.start is None) != (a.goal is None):
        parser.error("--start 和 --goal 需要同时指定")
    if a.start is not None:
        if a.samples is not None or a.sampling != "pilot":
            parser.error("指定起终位姿时请省略 --samples 和 --sampling")
        a.sampling = "given"
    if a.seed is None:
        a.seed = 20261210 if a.sampling == "random" else 41
    if a.samples is None:
        a.samples = len(PILOT) if a.sampling == "pilot" else 1
    if a.samples < 1 or a.workers < 1 or a.seed < 0:
        parser.error("样本数和进程数应为正整数，种子应为非负整数")
    if a.sampling == "pilot" and a.samples > len(PILOT):
        parser.error("pilot 只有六组位姿，需要更多场景时请选 random 或 stratified")
    if a.out.exists():
        parser.error(f"输出目录已存在，请改用新路径 {a.out}")
    try:
        make_candidates(a.n_max, a.direction_step_deg)
    except ValueError as e:
        parser.error(str(e))
    return a


def generate(args):
    args.planner = check_planner(args.planner)
    make_candidates(args.n_max, args.direction_step_deg)
    origin = np.array([256.0, 200.0, 0.0])
    with plant(origin, origin, args.seed) as env:
        check_native_mesh(env)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(args, idx) for idx in range(args.samples)]
    if len(jobs) == 1 or args.workers == 1:
        for job in jobs:
            run_scene(job)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            list(pool.map(run_scene, jobs))


def main():
    generate(parse())


if __name__ == "__main__":
    main()
