"""真实采集固定T的2/5/10px短推，逐元素复用20px库并验收多尺度响应。"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import flow_contact_bank as base


DISTANCES_PX = np.array([2.0, 5.0, 10.0, 20.0])
ENVIRONMENT_ID = "pusht_legacy_no_wall_v1"
PRIMITIVE_ID = "normal_approach_then_distance_90substeps_v1"
SCHEMA_VERSION = 1


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def push_targets(center: np.ndarray, inward: np.ndarray, distance: float) -> np.ndarray:
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("命令推进距离必须为有限正数")
    center, inward = np.asarray(center, dtype=float), np.asarray(inward, dtype=float)
    if center.shape != (2,) or inward.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("圆心和推向须为有限二维向量")
    if not np.isfinite(inward).all() or not np.isclose(np.linalg.norm(inward), 1):
        raise ValueError("推向须为单位向量")
    return center + np.arange(1, base.PUSH_TARGETS + 1)[:, None] / base.PUSH_TARGETS * distance * inward


def run_push(geometry: dict, candidate: int, pose: np.ndarray,
             distance: float) -> tuple[base.Recorder, dict]:
    """同原采集器时钟和初态；仅接触后目标距离改变，不缩放已有响应。"""
    if float(distance) not in DISTANCES_PX:
        raise ValueError("此版本只采2/5/10/20px原语")
    local = geometry["candidates_local"][candidate]
    normal = base.rotation(float(pose[2])) @ geometry["candidate_normals_local"][candidate]
    contact = base.rotation(float(pose[2])) @ local + pose[:2]
    pre, inward = contact + (base.RADIUS + base.EPS) * normal, -normal
    recorder = base.Recorder(geometry["material_points_local"], pose, pre)
    initial = recorder.points()
    if recorder.env.space.shape_query(recorder.agent_shape):
        raise RuntimeError("预接触初始化发生形状重叠")
    first_step = first_state = first_points = first_error = old_target = None
    status = "no_contact_timeout"
    for cycle in range(1, base.APPROACH_MAX // base.TARGET_SUBSTEPS + 1):
        target = pre + inward * base.APPROACH_SPEED * base.DT * base.TARGET_SUBSTEPS * cycle
        for _ in range(base.TARGET_SUBSTEPS):
            before = len(recorder.events)
            recorder.advance(target, phase=0)
            if len(recorder.events) > before:
                first_events = recorder.events[before:]
                first_step, first_state = recorder.step_number, recorder.state().copy()
                first_points, old_target = recorder.points(), target.copy()
                local_points = np.array([p for e in first_events for p in e["object_points_local"]])
                first_error = float(np.min(np.linalg.norm(local_points - local, axis=1)))
                multi = sum(len(e["distances"]) for e in first_events) != 1
                status = ("contact_mismatch" if first_error > base.CONTACT_TOLERANCE
                          else "initial_multi_contact" if multi else "ok")
                break
        if first_step is not None:
            break
    center = None if first_state is None else first_state[6:8].copy()
    if status == "ok":
        for target in push_targets(center, inward, distance):
            for _ in range(base.TARGET_SUBSTEPS):
                recorder.advance(target, phase=1)
        last_contact = max((event["step"] for event in recorder.events), default=-1)
        if last_contact < recorder.step_number - 9:
            status = "early_detach"
    states = np.array(recorder.states)
    distances = [d for event in recorder.events for d in event["distances"]]
    min_distance = min(distances, default=0.)
    result = dict(
        candidate_id=int(candidate), distance_px=float(distance),
        initial_pose=states[0, :3].tolist(), end_pose=states[-1, :3].tolist(), status=status,
        numeric_valid=bool(np.isfinite(states).all() and min_distance >= -2.),
        contact_success=status in ("ok", "early_detach"),
        n_approach=first_step if first_step is not None else base.APPROACH_MAX,
        n_push=recorder.step_number - first_step if first_step is not None else 0,
        n_total=recorder.step_number, first_contact_substep=first_step,
        first_contact_local_error_px=first_error,
        first_contact_state=None if first_state is None else first_state.tolist(),
        first_contact_center=None if center is None else center.tolist(),
        previous_pd_target=None if old_target is None else old_target.tolist(),
        min_contact_distance_px=float(min_distance), event_count=len(recorder.events),
        contact_point_count=len(distances), initial_points=initial,
        flow_exec=recorder.points() - initial,
        flow_approach=None if first_points is None else first_points - initial,
        flow_post=None if first_points is None else recorder.points() - first_points,
    )
    return recorder, result


def build_arrays(original: dict, generated: dict[tuple[int, int], dict],
                 rollout_ids: dict[tuple[int, int], str]) -> dict:
    count, scales, points = len(original["flow_exec"]), len(DISTANCES_PX), original["flow_exec"].shape[1]
    fields = dict(
        flow_exec=np.full((count, scales, points, 2), np.nan),
        flow_approach=np.full((count, scales, points, 2), np.nan),
        flow_post=np.full((count, scales, points, 2), np.nan),
        end_poses=np.full((count, scales, 3), np.nan),
        observed_mask=np.zeros((count, scales), dtype=bool),
        numeric_valid_mask=np.zeros((count, scales), dtype=bool),
        contact_success=np.zeros((count, scales), dtype=bool),
        status=np.full((count, scales), "unknown", dtype="U32"),
        n_total=np.zeros((count, scales), dtype=np.int32),
        n_approach=np.zeros((count, scales), dtype=np.int32),
        n_push=np.zeros((count, scales), dtype=np.int32),
        first_contact_error=np.full((count, scales), np.nan),
        rollout_id=np.full((count, scales), "", dtype="U80"),
        provenance=np.full((count, scales), "new_real_execution", dtype="U24"),
    )
    for name in fields:
        if name in original:
            fields[name][:, -1] = original[name]
    fields["provenance"][:, -1] = "reused_base_20px"
    for (candidate, scale), result in generated.items():
        for name in ("flow_exec", "flow_approach", "flow_post"):
            if result[name] is not None:
                fields[name][candidate, scale] = result[name]
        fields["end_poses"][candidate, scale] = result["end_pose"]
        fields["observed_mask"][candidate, scale] = True
        fields["numeric_valid_mask"][candidate, scale] = result["numeric_valid"]
        fields["contact_success"][candidate, scale] = result["contact_success"]
        for name in ("status", "n_total", "n_approach", "n_push"):
            fields[name][candidate, scale] = result[name]
        if result["first_contact_local_error_px"] is not None:
            fields["first_contact_error"][candidate, scale] = result["first_contact_local_error_px"]
        fields["rollout_id"][candidate, scale] = rollout_ids[candidate, scale]
    fields["valid_mask"] = fields["observed_mask"] & fields["numeric_valid_mask"]
    fields["flow_hold_by_window"] = original["hold_flow_trajectory"][fields["n_total"]]
    fields["flow_hold"] = original["hold_flow_trajectory"][133].copy()
    fields["hold_flow_trajectory"] = original["hold_flow_trajectory"].copy()
    fields["initial_pose"] = original["initial_pose"].copy()
    fields["distances_px"] = DISTANCES_PX.copy()
    return fields


def validate_rollout(raw: dict, result: dict, geometry: dict, pose: np.ndarray) -> dict:
    states = raw["states"]
    points = geometry["material_points_local"]
    errors = {}
    if len(states) != result["n_total"] + 1 or len(raw["pd_targets"]) != result["n_total"]:
        raise RuntimeError("子步日志长度与记录不一致")
    if np.any(states[0, [3, 4, 5, 9, 10, 11]]):
        raise RuntimeError("初始速度非零")
    if not np.array_equal(raw["time"], np.arange(len(states)) * base.DT):
        raise RuntimeError("时间网格不一致")
    initial = points @ base.rotation(float(states[0, 2])).T + states[0, :2]
    end = points @ base.rotation(float(states[-1, 2])).T + states[-1, :2]
    errors["initial_material_px"] = float(np.max(np.abs(initial - (points @ base.rotation(float(pose[2])).T + pose[:2]))))
    errors["flow_reconstruction_px"] = float(np.max(np.abs(end - initial - result["flow_exec"])))
    errors["tool_integration_px"] = float(np.max(np.abs(np.diff(states[:, 6:8], axis=0) - states[1:, 9:11] * base.DT)))
    predicted_velocity = states[:-1, 9:11] + (
        base.KP * (raw["pd_targets"] - states[:-1, 6:8]) - base.KV * states[:-1, 9:11]) * base.DT
    errors["tool_pd_px_s"] = float(np.max(np.abs(predicted_velocity - states[1:, 9:11])))
    if result["contact_success"]:
        tc = result["first_contact_substep"]
        if result["n_push"] != 90 or result["n_total"] != tc + 90 or (raw["phase"] == 1).sum() != 90:
            raise RuntimeError("接触后未完整执行90子步")
        candidate = result["candidate_id"]
        normal = base.rotation(float(pose[2])) @ geometry["candidate_normals_local"][candidate]
        pre = base.rotation(float(pose[2])) @ geometry["candidates_local"][candidate] + pose[:2] + (base.RADIUS + base.EPS) * normal
        approach = np.array([pre - normal * base.APPROACH_SPEED * base.DT * base.TARGET_SUBSTEPS * (i // 3 + 1) for i in range(tc)])
        push = np.repeat(push_targets(states[tc, 6:8], -normal, result["distance_px"]), 3, axis=0)
        errors["target_sequence_px"] = float(np.max(np.abs(raw["pd_targets"] - np.vstack([approach, push]))))
        errors["flow_additivity_px"] = float(np.max(np.abs(result["flow_exec"] - result["flow_approach"] - result["flow_post"])))
    if max(errors.values(), default=0) > 1e-9:
        raise RuntimeError(f"轨迹数值验收失败：{errors}")
    return errors


def collect(base_dir: Path, output: Path) -> dict:
    base_dir, output = base_dir.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出非空，禁止覆盖或重复采集：{output}")
    manifest = json.loads((base_dir / "manifest-bank.json").read_text())
    if manifest.get("passed") is not True or manifest.get("environment_id") != ENVIRONMENT_ID:
        raise ValueError("需要已经验收的固定T原响应库")
    for name, expected in manifest["files"].items():
        if base.sha256(base_dir / name) != expected:
            raise ValueError(f"原库哈希校验失败：{name}")
    geometry, original = load_npz(base_dir / "geometry.npz"), load_npz(base_dir / "response_bank.npz")
    if original["flow_exec"].shape != (64, 128, 2) or not original["numeric_valid_mask"].all():
        raise ValueError("此版本需要完整数值有效的64×128原库")
    base_context = json.loads((base_dir / "context.json").read_text())
    sources = {str(base_dir / name): base.sha256(base_dir / name) for name in (
        "manifest-bank.json", "geometry.npz", "response_bank.npz", "context.json")}
    sources[str(Path(base.__file__).resolve())] = base.sha256(Path(base.__file__))
    env_source = Path(__import__("gym_pusht.envs.pusht", fromlist=["__file__"]).__file__)
    sources[str(env_source)] = base.sha256(env_source)
    (output / "rollouts").mkdir(parents=True)
    (output / "qc").mkdir()
    (output / "source").mkdir()
    shutil.copyfile(base_dir / "geometry.npz", output / "geometry.npz")
    shutil.copyfile(Path(__file__), output / "source/flow_contact_multiscale_at_collection.py")
    source_hash = base.sha256(Path(__file__))
    generated, names, qc, validation = {}, {}, [], []
    executions = 0
    journal = output / "execution-journal.jsonl"

    def execute(candidate: int, scale: int, pose: np.ndarray, role: str):
        nonlocal executions
        executions += 1
        distance = float(DISTANCES_PX[scale])
        name = f"{executions:03d}-{role}-c{candidate:02d}-d{int(distance):02d}"
        with journal.open("a") as handle:
            handle.write(json.dumps(dict(id=name, status="started", candidate_id=candidate,
                                         distance_px=distance, role=role)) + "\n")
        recorder, result = run_push(geometry, candidate, pose, distance)
        raw = dict(states=np.array(recorder.states), pd_targets=np.array(recorder.targets),
                   phase=np.array(recorder.phases), time=np.arange(len(recorder.states)) * base.DT)
        errors = validate_rollout(raw, result, geometry, pose)
        validation.append(errors)
        base.save_push(recorder, result, output / "rollouts" / f"{name}.npz", dict(
            execution_id=name, role=role, distance_px=distance,
            primitive_id=PRIMITIVE_ID, collector_sha256=source_hash,
            reused_recorder_sha256=sources[str(Path(base.__file__).resolve())],
            base_response_bank_sha256=sources[str(base_dir / "response_bank.npz")],
        ))
        with journal.open("a") as handle:
            handle.write(json.dumps(dict(id=name, status="finished", outcome=result["status"],
                                         n_total=result["n_total"])) + "\n")
        print(json.dumps(dict(execution=name, status=result["status"], numeric_valid=result["numeric_valid"],
                              contact_step=result["first_contact_substep"], n_total=result["n_total"])), flush=True)
        return name, result

    for scale in range(3):
        for candidate in range(64):
            name, result = execute(candidate, scale, geometry["initial_pose"], "bank")
            generated[candidate, scale], names[candidate, scale] = result, name

    arrays = build_arrays(original, generated, names)
    reused_fields = ("flow_exec", "flow_approach", "flow_post", "end_poses", "observed_mask",
                     "numeric_valid_mask", "contact_success", "status", "n_total", "n_approach", "n_push",
                     "first_contact_error", "rollout_id")
    for field in reused_fields:
        if not np.array_equal(arrays[field][:, 3], original[field], equal_nan=original[field].dtype.kind == "f"):
            raise RuntimeError(f"20px复用改变原字段：{field}")
    np.savez_compressed(output / "multiscale_bank.npz", **arrays)

    repeats = [(0, 8), (0, 45), (1, 24), (1, 48), (2, 40), (2, 56)]
    transforms = [(0, 8, .37, [23., -17.]), (1, 32, -.83, [-31., 12.]),
                  (2, 40, 1.29, [10., 25.]), (3, 56, -1.11, [-19., -21.])]
    for scale, candidate, angle, shift, role in (
        [(scale, candidate, 0., [0., 0.], "repeat") for scale, candidate in repeats]
        + [(scale, candidate, angle, shift, "equivariance") for scale, candidate, angle, shift in transforms]
    ):
        pose = geometry["initial_pose"].copy()
        pose[:2] += shift
        pose[2] += angle
        name, result = execute(candidate, scale, pose, role)
        restored = result["flow_exec"] @ base.rotation(angle)
        difference = float(np.sqrt(np.mean(np.sum((restored - arrays["flow_exec"][candidate, scale]) ** 2, axis=1))))
        qc.append(dict(execution=name, role=role, candidate_id=candidate, distance_px=float(DISTANCES_PX[scale]),
                       rotation=angle, translation=shift, flow_rms_difference_px=difference,
                       passed=bool(difference <= 1e-4 * float(geometry["length_scale"])
                                   and result["numeric_valid"] and result["contact_success"]
                                   and result["n_push"] == 90)))
    rms = np.sqrt(np.mean(np.sum(arrays["flow_exec"] ** 2, axis=-1), axis=-1))
    nonlinearity = np.sqrt(np.mean(np.sum((arrays["flow_exec"][:, :3]
                                          - original["flow_exec"][:, None] * (DISTANCES_PX[:3] / 20.)[None, :, None, None]) ** 2, axis=-1), axis=-1))
    reports = []
    for scale, distance in enumerate(DISTANCES_PX):
        statuses = arrays["status"][:, scale]
        reports.append(dict(distance_px=float(distance), provenance="reused_base" if scale == 3 else "new_real_execution",
                            observed=int(arrays["observed_mask"][:, scale].sum()),
                            numeric_valid=int(arrays["numeric_valid_mask"][:, scale].sum()),
                            contact_success=int(arrays["contact_success"][:, scale].sum()),
                            status_counts={str(s): int(np.sum(statuses == s)) for s in np.unique(statuses)},
                            rms_flow_px=dict(min=float(rms[:, scale].min()), median=float(np.median(rms[:, scale])),
                                             max=float(rms[:, scale].max())),
                            total_substeps=sorted(set(map(int, arrays["n_total"][:, scale]))),
                            linear_scaling_error_rms_px=None if scale == 3 else dict(
                                min=float(nonlinearity[:, scale].min()), median=float(np.median(nonlinearity[:, scale])),
                                max=float(nonlinearity[:, scale].max()))))
    passed = bool(arrays["valid_mask"].all() and arrays["contact_success"].all()
                  and np.all(arrays["n_push"] == 90) and all(item["passed"] for item in qc)
                  and base.sha256(output / "geometry.npz") == base.sha256(base_dir / "geometry.npz"))
    context = copy.deepcopy(base_context)
    context.update(schema_version=SCHEMA_VERSION, environment_id=ENVIRONMENT_ID, primitive_id=PRIMITIVE_ID,
                   base_bank_dir=str(base_dir), base_bank_directory=str(base_dir),
                   base_bank_physical_context=base_context["physical_parameters"], base_source_hashes=sources,
                   collection_source_sha256=source_hash,
                   base_context_id=base_context["primitive_id"],
                   collection_note="192条新尺度真实响应+10条真实QC，20px的64条逐元素复用原库；原库保持只读",
                   rollout_resolution="20px的rollout_id引用base_bank_directory/rollouts，其余与QC引用本目录rollouts")
    context["primitive"].pop("post_contact_target_distance_px", None)
    context["primitive"]["post_contact_target_distances_px"] = DISTANCES_PX.tolist()
    context["primitive"]["distances_px"] = DISTANCES_PX.tolist()
    context["primitive"]["distance_is_commanded_center_advance"] = True
    context["versions"] = {package: importlib.metadata.version(package) for package in ("gym-pusht", "pymunk", "numpy", "shapely")}
    base.json_write(output / "context.json", context)
    report = dict(passed=passed, schema_version=SCHEMA_VERSION,
                  counts=dict(candidate_contacts=64, distance_scales=4, responses=256,
                              new_response_executions=192, reused_20px_responses=64,
                              repeat_qc_executions=6, equivariance_qc_executions=4,
                              qc_executions=10, total_new_physics_executions=executions,
                              new_hold_executions=0, debug_pushes=0),
                  distance_reports=reports, qc=qc,
                  max_trajectory_validation_errors={key: max(v.get(key, 0) for v in validation)
                                                    for key in set().union(*(v.keys() for v in validation))},
                  twenty_px_reused_fields_exact=reused_fields,
                  geometry_byte_identical=True,
                  hold_note="flow_hold取原实测hold轨迹第133步；flow_hold_by_window保留每个响应n_total的严格同窗值；原静止hold全为0",
                  all_windows_equal=bool(np.all(arrays["n_total"] == 133)),
                  physical_scaling_note="2/5/10px响应全部真实执行；和20px线性缩放的差值仅用于诊断，不参与标签生成",
                  source_input_sha256=sources,
                  limitations=["固定T/固定物理/静止初态；多推距是控制原语扩展，不是新物理上下文",
                               "本响应覆盖完整90子步终态；中途命中提前结束与制动停稳需闭环单独评测",
                               "原始arbiter冲量保留solver缓存语义，仅用于诊断，不能直接按事件累加净冲量"])
    base.json_write(output / "qc/multiscale_report.json", report)
    lines = ["# 固定T多尺度短推：实际采集与验收", "",
             f"共256个响应：2/5/10px新增192次真实采集，20px逐元素复用原64响应；另6复测、4等变质检，共{executions}次新物理执行。", "",
             f"总体验收：{'通过' if passed else '未通过'}。几何文件与原库逐字节相同，旧库未修改。", "",
             "| 命令推距 | 响应数 | 数值有效/初触成功 | 实际flow RMS范围(px) | 相对20px线性缩放的RMS差范围(px) |",
             "|---:|---:|---:|---:|---:|"]
    for entry in reports:
        motion, delta = entry["rms_flow_px"], entry["linear_scaling_error_rms_px"]
        linear = "复用原响应" if delta is None else f"{delta['min']:.6g}–{delta['max']:.6g}"
        lines.append(f"| {entry['distance_px']:g} | 64 | {entry['numeric_valid']}/{entry['contact_success']} | {motion['min']:.6g}–{motion['max']:.6g} | {linear} |")
    lines += ["", "接近原语、增益、物理步长不变；初触后均30个目标×3子步，只改变圆心目标推进距离。",
              "flow_exec形状为[64,4,128,2]，轴顺序为contact、推距、材料点、xy。",
              "所有新尺度响应来自真实积分，没有用线性缩放代替测量；hold复用原真实完整轨迹。", "",
              "| QC | 推距 | contact | flow RMS差(px) | 通过 |", "|---|---:|---:|---:|---|"]
    lines += [f"| {item['role']} | {item['distance_px']:g} | {item['candidate_id']} | {item['flow_rms_difference_px']:.8g} | {item['passed']} |" for item in qc]
    (output / "qc/multiscale_report.md").write_text("\n".join(lines) + "\n")
    if any(base.sha256(Path(path)) != expected for path, expected in sources.items()):
        raise RuntimeError("只读源文件在运行期间发生改变")
    manifest = dict(
        passed=passed, schema_version=SCHEMA_VERSION, environment_id=ENVIRONMENT_ID, primitive_id=PRIMITIVE_ID,
        created_at_utc=datetime.now(timezone.utc).isoformat(), base_bank_directory=str(base_dir),
        counts=report["counts"], distances_px=DISTANCES_PX.tolist(),
        source_input_sha256=sources, collector_sha256=source_hash,
        files={str(path.relative_to(output)): base.sha256(path) for path in sorted(output.rglob("*")) if path.is_file()},
    )
    base.json_write(output / "manifest-multiscale.json", manifest)
    return report


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bank-dir", type=Path, default=root / "data/flow_contact/pilot_t_v1")
    parser.add_argument("--output", type=Path, default=root / "data/flow_contact/pilot_t_multiscale_v1")
    args = parser.parse_args()
    report = collect(args.base_bank_dir, args.output)
    print(json.dumps({key: report[key] for key in ("passed", "counts", "distance_reports")}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("多尺度响应已保存但未通过质检，不可作为正式教师库")


if __name__ == "__main__":
    main()
