"""只读核查多推距闭环、在线首次命中、真实停止probe及对应实测响应。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from flow_contact_paths import verify_provenance_inputs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def rotation(angle: float):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def points(local: np.ndarray, pose: np.ndarray):
    return local @ rotation(pose[2]).T + pose[:2]


def audit(directory: Path, base_dir: Path, multiscale_dir: Path,
          original_fixed_run: Path | None = None) -> dict:
    directory, base_dir, multiscale_dir = directory.resolve(), base_dir.resolve(), multiscale_dir.resolve()
    base_bank, multi = read_npz(base_dir / "response_bank.npz"), read_npz(multiscale_dir / "multiscale_bank.npz")
    geometry = read_npz(base_dir / "geometry.npz")
    material, outline, length = geometry["material_points_local"], geometry["outline_local"], float(geometry["length_scale"])
    source_hashes = {}
    for folder, names in ((base_dir, ("geometry.npz", "response_bank.npz", "context.json", "manifest-bank.json")),
                          (multiscale_dir, ("geometry.npz", "multiscale_bank.npz", "context.json", "manifest-multiscale.json"))):
        for name in names:
            source_hashes[str(folder / name)] = sha256(folder / name)
    maxima = Counter()
    violations, rows, episodes = [], [], []
    phase_contacts, checked_counts = Counter(), Counter()
    complete_rmses = []
    excluded_truncated = 0
    fixed_prefix_checks = []

    def check(condition, message):
        if not bool(condition):
            violations.append(message)

    def maximum(name, value):
        maxima[name] = max(maxima[name], float(np.max(np.abs(value))))

    bank_integrity = {}
    for label, folder, manifest_name in (("original_20px", base_dir, "manifest-bank.json"),
                                         ("multiscale", multiscale_dir, "manifest-multiscale.json")):
        manifest = read_json(folder / manifest_name)
        failures, verified = [], 0
        if not manifest.get("passed"):
            failures.append("manifest未通过采集验收")
        for relative, expected in manifest["files"].items():
            path = folder / relative
            if not path.is_file():
                failures.append(f"缺少文件:{relative}")
                continue
            actual = sha256(path)
            source_hashes[str(path)] = actual
            if actual != expected:
                failures.append(f"文件哈希不一致:{relative}")
            else:
                verified += 1
        resolved_provenance = {}
        try:
            resolved_provenance = verify_provenance_inputs(manifest, folder)
        except ValueError as error:
            failures.append(str(error))
        for path in resolved_provenance.values():
            source_hashes[str(path)] = sha256(path)
        bank_integrity[label] = dict(passed=not failures, manifest=str(folder / manifest_name),
                                     files_expected=len(manifest["files"]), files_verified=verified,
                                     collection_source_inputs_verified=len(resolved_provenance),
                                     recorded_to_resolved_provenance={key: str(value) for key, value in resolved_provenance.items()},
                                     failures=failures)
        check(not failures, f"{label}:响应库manifest完整性失败:{failures}")

    reuse_fields = ("flow_exec", "flow_approach", "flow_post", "end_poses", "observed_mask",
                    "numeric_valid_mask", "contact_success", "status", "n_total", "n_approach",
                    "n_push", "first_contact_error", "rollout_id")
    reuse_equality = {}
    for name in reuse_fields:
        reused, original = multi[name][:, 3], base_bank[name]
        reuse_equality[name] = bool(np.array_equal(reused, original, equal_nan=True)
                                    if np.issubdtype(reused.dtype, np.inexact)
                                    else np.array_equal(reused, original))
    reuse_equality["geometry_byte_identical"] = sha256(base_dir / "geometry.npz") == sha256(multiscale_dir / "geometry.npz")
    reuse_equality["distance_order_2_5_10_20"] = bool(np.array_equal(multi["distances_px"], [2., 5., 10., 20.]))
    reuse_equality["all_256_observed_and_numeric_valid"] = bool(multi["observed_mask"].shape == (64, 4)
                                                               and multi["observed_mask"].all()
                                                               and multi["numeric_valid_mask"].all())
    reuse_equality["initial_pose"] = bool(np.array_equal(multi["initial_pose"], base_bank["initial_pose"]))
    reuse_equality["hold_flow_trajectory"] = bool(np.array_equal(multi["hold_flow_trajectory"], base_bank["hold_flow_trajectory"]))
    reuse_equality["hold_20px_windows"] = bool(np.array_equal(multi["flow_hold_by_window"][:, 3], base_bank["flow_hold"]))
    reuse_validation = dict(passed=all(reuse_equality.values()), responses_checked=64,
                            exact_equality_checks=reuse_equality)
    check(reuse_validation["passed"], "多尺度库20px复用数据或几何与原始库不完全相同")

    for summary_path in sorted((directory / "episodes").glob("*/summary.json")):
        episode_dir = summary_path.parent
        summary = read_json(summary_path)
        method, seed = summary["method"], summary["seed"]
        paths = [summary_path, episode_dir / "executor_trace.json", episode_dir / "episode.npz", episode_dir / "frames.npz"]
        for path in paths:
            source_hashes[str(path)] = sha256(path)
        trace = read_json(episode_dir / "executor_trace.json")
        frames = read_npz(episode_dir / "frames.npz")
        saved = read_npz(episode_dir / "episode.npz")
        states = np.array([sample["state"] for sample in trace], dtype=float)
        targets = np.array([sample["target"] for sample in trace], dtype=float)
        count = len(trace)
        check(count == summary["control_substeps_logged"] == len(saved["actions"]), f"{episode_dir.name}:子步数不一致")
        check(len(saved["states"]) == count + 1, f"{episode_dir.name}:env状态日志长度错误")
        check(np.isfinite(states).all() and np.isfinite(targets).all(), f"{episode_dir.name}:非有限状态/目标")
        if summary["pushes"]:
            initial = np.array(summary["pushes"][0]["prepare"]["initial_state"])
        elif summary["first_hit"]:
            initial = np.array(summary["first_hit"]["state"])
        else:
            violations.append(f"{episode_dir.name}:无精确初态来源")
            continue
        if count:
            before = np.vstack((initial, states[:-1]))
            expected_velocity = before[:, 9:11] + (50 * (targets - before[:, 6:8]) - 14 * before[:, 9:11]) * .01
            maximum("tool_pd_velocity_error_px_s", states[:, 9:11] - expected_velocity)
            maximum("tool_position_integration_error_px", states[:, 6:8] - before[:, 6:8] - states[:, 9:11] * .01)
            maximum("time_grid_error_s", np.array([s["simulation_time"] for s in trace]) - np.arange(1, count + 1) * .01)
            check(all(sample["substep"] == index + 1 for index, sample in enumerate(trace)), f"{episode_dir.name}:非连续子步")
        terminal = int(summary["terminal_substep"])
        terminal_frame = int(summary["terminal_frame"])
        check(0 <= terminal <= count, f"{episode_dir.name}:非法terminal_substep")
        check(0 <= terminal_frame < len(frames["states"]), f"{episode_dir.name}:非法terminal_frame")
        maximum("terminal_frame_time_error_s", frames["time"][terminal_frame] - summary["terminal_time"])
        terminal_state = initial if terminal == 0 else states[terminal - 1]
        if original_fixed_run is not None and method in ("lookup", "rhp-contact"):
            original_path = original_fixed_run.resolve() / "episodes" / episode_dir.name / "executor_trace.json"
            if original_path.exists():
                source_hashes[str(original_path)] = sha256(original_path)
                original_trace = read_json(original_path)
                check(len(original_trace) >= terminal,
                      f"{episode_dir.name}:原20px轨迹短于新任务前缀")
                prefix_count = min(terminal, len(original_trace))
                old_states = np.array([sample["state"] for sample in original_trace[:prefix_count]])
                old_targets = np.array([sample["target"] for sample in original_trace[:prefix_count]])
                state_difference = float(np.max(np.abs(old_states - states[:prefix_count]))) if prefix_count else 0.
                target_difference = float(np.max(np.abs(old_targets - targets[:prefix_count]))) if prefix_count else 0.
                fixed_prefix_checks.append(dict(episode=episode_dir.name, compared_substeps=prefix_count,
                                                state_max_difference=state_difference,
                                                target_max_difference_px=target_difference,
                                                task_probe_excluded=True))
                check(state_difference <= 1e-12 and target_difference <= 1e-12,
                      f"{episode_dir.name}:仅增加在线终止却改变命中前20px物理前缀")
        maximum("terminal_pose_error_px_rad", terminal_state[:3] - summary["terminal_pose"])
        # summary pose可能来自旧float32 observation；terminal_frame保存真实body值。
        maximum("terminal_frame_pose_error_px_rad", frames["states"][terminal_frame, :3] - terminal_state[:3])
        check(np.all(np.diff(frames["time"]) >= -1e-9), f"{episode_dir.name}:帧时间逆行")
        check(np.all(frames["time"][:terminal_frame + 1] <= summary["terminal_time"] + 1e-9), f"{episode_dir.name}:任务帧混入probe")
        check(np.all(frames["time"][terminal_frame + 1:] >= summary["terminal_time"] - 1e-9), f"{episode_dir.name}:probe帧时间混入任务前")
        goal = Polygon(points(outline, np.array(summary["goal_pose"])))

        def coverage(state):
            return float(Polygon(points(outline, state[:3])).intersection(goal).area / goal.area)

        maximum("terminal_coverage_reconstruction", coverage(terminal_state) - summary["terminal_coverage"])
        # 所有任务物理子步每3步检查；probe禁用任务监控，另记coverage。
        first_checked_hit = None
        for index, sample in enumerate(trace):
            step, phase = index + 1, sample["phase"]
            phase_contacts[phase] += sample["contact_count"]
            is_task = step <= terminal
            if is_task and step % 3 == 0:
                check(sample.get("success_checked") is True, f"{episode_dir.name}/{step}:漏掉3子步检查")
            if sample.get("success_checked"):
                check(is_task and step % 3 == 0, f"{episode_dir.name}/{step}:成功检查不在任务3步时钟")
                checked_counts[phase] += 1
                value = coverage(states[index])
                maximum("checked_coverage_reconstruction", value - sample["coverage"])
                if first_checked_hit is None and value > summary["success_threshold"]:
                    first_checked_hit = step
            if not is_task:
                check(not sample.get("success_checked"), f"{episode_dir.name}/{step}:probe继续任务成功监控")
        first_hit = summary["first_hit"]
        if summary["first_hit_success"]:
            check(first_hit is not None, f"{episode_dir.name}:标记成功但无first_hit")
            hitstep = int(first_hit["substep"])
            check(hitstep == terminal, f"{episode_dir.name}:命中后任务仍继续积分")
            hitstate = initial if hitstep == 0 else states[hitstep - 1]
            maximum("first_hit_state_error", hitstate - first_hit["state"])
            maximum("first_hit_coverage_reconstruction", coverage(hitstate) - first_hit["coverage"])
            check(first_hit["coverage"] > summary["success_threshold"], f"{episode_dir.name}:first_hit未超阈值")
            if first_hit["phase"] not in ("PREPARE", "OBSERVE"):
                check(hitstep % 3 == 0, f"{episode_dir.name}:物理阶段命中不在3步时钟")
                check(hitstep == first_checked_hit, f"{episode_dir.name}:非首次在线命中")
        else:
            check(first_hit is None and first_checked_hit is None, f"{episode_dir.name}:漏报在线命中")
        completed, started, holds, complete_errors, truncations = 0, 0, 0, [], 0
        for row in summary["pushes"]:
            execution, diagnostics = row["executor"], row["diagnostics"]
            started += int(execution["n_push"] > 0)
            completed += int(execution["primitive_completed"])
            holds += int(execution["stopped"])
            compare = bool(execution["response_bank_comparable"])
            check(compare == bool(execution["primitive_completed"]), f"{episode_dir.name}:库可比标志与完整原语不一致")
            result = dict(episode=episode_dir.name, method=method, seed=seed, replan=row["replan"],
                          command_distance_px=row["command_distance_px"], n_approach=execution["n_approach"],
                          n_push=execution["n_push"], response_bank_comparable=compare,
                          interrupted_by_task_success=bool(execution.get("interrupted_by_task_success")),
                          truncated=bool(execution.get("interrupted_by_task_success") and execution["n_push"] < 90),
                          stopped=bool(execution["stopped"]),
                          actual_vs_library_rms_px=None)
            observation, target = np.array(row["observation_pose"]), np.array(row["short_target"])
            query = (points(material, target) - points(material, observation)) @ rotation(observation[2])
            if method == "lookup-multiscale":
                delta = multi["flow_exec"] - query[None, None]
                # 与冻结评分定义同一求和次序，避免精确对称tie被浮点重排改写。
                errors = np.sum((delta * delta).reshape(64, 4, -1), axis=-1) / (len(material) * length**2)
                errors = np.where(multi["valid_mask"], errors, np.inf)
                flat = int(np.argmin(errors.T))
                scale, contact = np.unravel_index(flat, (4, 64))
                best = float(errors[contact, scale])
                hold_error = float(np.mean(np.sum((multi["flow_hold"] - query) ** 2, axis=-1)) / length**2)
                rms = float(np.sqrt(np.mean(np.sum(query * query, axis=-1))))
                choose_hold = bool(rms <= .5 or hold_error <= best)
                check(choose_hold == diagnostics["hold_selected"], f"{episode_dir.name}:hold选择不自洽")
                if choose_hold:
                    check(row["command_distance_px"] == 0 and execution["n_push"] == 0,
                          f"{episode_dir.name}:hold仍执行推动")
                    check(not execution.get("interrupted_by_task_success"), f"{episode_dir.name}:把hold误判成成功")
                else:
                    check(contact == diagnostics["candidate_index"] and scale == diagnostics["distance_index"],
                          f"{episode_dir.name}:256动作联合检索非最小误差")
                    check(row["command_distance_px"] == multi["distances_px"][scale], f"{episode_dir.name}:选距与执行命令不一致")
                maximum("multiscale_selection_error_difference", diagnostics["normalized_error"] - (hold_error if choose_hold else best))
            if execution.get("primitive_initial_state") is not None:
                begin = np.array(execution["primitive_initial_state"])
                maximum("primitive_object_speed_px_s", np.linalg.norm(begin[3:5]))
                maximum("primitive_object_omega_rad_s", begin[5])
                maximum("precontact_position_px", execution["precontact_position_error_px"])
                maximum("precontact_tool_speed_px_s", execution["precontact_tool_speed_px_s"])
            if compare:
                check(execution["n_push"] == 90 and execution["n_approach"] == 43,
                      f"{episode_dir.name}:完整原语不为43+90步")
                check(not result["truncated"], f"{episode_dir.name}:截断动作冒称完整响应")
                candidate = int(diagnostics["candidate_index"])
                distance = row["command_distance_px"]
                if method == "lookup-multiscale":
                    scale = int(np.flatnonzero(multi["distances_px"] == distance)[0])
                    reference = multi["flow_exec"][candidate, scale]
                else:
                    check(distance == 20, f"{episode_dir.name}:固定原语推距不是20")
                    reference = base_bank["flow_exec"][candidate]
                begin, end = np.array(execution["primitive_initial_state"]), np.array(execution["end_state"])
                actual = (points(material, end[:3]) - points(material, begin[:3])) @ rotation(begin[2])
                difference = float(np.sqrt(np.mean(np.sum((actual - reference) ** 2, axis=1))))
                result["actual_vs_library_rms_px"] = difference
                complete_errors.append(difference)
                complete_rmses.append(difference)
                maximum("complete_primitive_library_rms_px", difference)
                start_index = int(execution["primitive_start_substep"])
                tc = int(execution["first_contact_substep"])
                end_index = int(execution["end_substep"])
                check(tc - start_index == 43 and end_index - tc == 90, f"{episode_dir.name}:完整原语时间索引错误")
                normal = rotation(begin[2]) @ np.array(execution["normal_local"])
                pre = np.array(execution["precontact_target"])
                expected_approach = np.array([pre - normal * .3 * (i // 3 + 1) for i in range(43)])
                first = np.array(execution["first_contact_state"])
                expected_push = np.array([first[6:8] - normal * distance / 30 * (i // 3 + 1) for i in range(90)])
                maximum("complete_primitive_target_sequence_px", targets[start_index:tc] - expected_approach)
                maximum("complete_primitive_target_sequence_px", targets[tc:end_index] - expected_push)
            elif result["truncated"]:
                excluded_truncated += 1
                truncations += 1
                check(execution["first_hit_success"], f"{episode_dir.name}:截断但未命中")
            rows.append(result)
        check(started == summary["started_pushes"] and completed == summary["completed_pushes"], f"{episode_dir.name}:推动预算计数错误")
        check(started <= summary["budget"], f"{episode_dir.name}:超推动预算")
        check(holds == summary["hold_count"], f"{episode_dir.name}:hold计数错误")
        probe = summary["stability_probe"]
        stable_recomputed = False
        if probe is not None:
            check(summary["first_hit_success"], f"{episode_dir.name}:未首次命中却运行probe")
            check(probe["start_substep"] == terminal and probe["end_substep"] == count,
                  f"{episode_dir.name}:probe与任务边界混淆")
            check(probe["response_bank_comparable"] is False, f"{episode_dir.name}:probe误与bank比较")
            samples = trace[terminal:]
            phase_count = Counter(sample["phase"] for sample in samples)
            check(phase_count["BRAKE"] == 30, f"{episode_dir.name}:真实制动未执行30子步")
            check(probe["stable_window_substeps"] == 30, f"{episode_dir.name}:持续窗口未固定30子步")
            stable_run = 0
            for index, sample in enumerate(samples):
                state = np.array(sample["state"])
                value = coverage(state)
                maximum("probe_coverage_reconstruction", value - sample["coverage"])
                if sample["phase"] == "VERIFY":
                    steady = (value > summary["success_threshold"] and np.linalg.norm(state[3:5]) <= 1e-7
                              and abs(state[5]) <= 1e-8 and np.linalg.norm(state[9:11]) <= 1e-4)
                    stable_run = stable_run + 1 if steady else 0
            stable_recomputed = stable_run >= 30 and summary["first_hit_success"]
            check(stable_run == probe["stable_tail_substeps"], f"{episode_dir.name}:持续稳定计数不自洽")
            check(stable_recomputed == summary["stable_success"] == probe["stable_success"],
                  f"{episode_dir.name}:稳定成功标记不自洽")
            check(phase_count["VERIFY"] <= 180, f"{episode_dir.name}:超稳定验证预算")
        else:
            check(count == terminal, f"{episode_dir.name}:无probe但有任务后物理步")
            check(not summary["stable_success"], f"{episode_dir.name}:未验证宣告稳定成功")
        episodes.append(dict(episode=episode_dir.name, method=method, seed=seed, reason=summary["reason"],
                             first_hit_success=summary["first_hit_success"], stable_success=summary["stable_success"],
                             started_pushes=started, completed_pushes=completed, holds=holds,
                             complete_library_comparisons=len(complete_errors), truncated_excluded=truncations,
                             bank_rmse_max_px=max(complete_errors) if complete_errors else None,
                             total_substeps=count, terminal_substep=terminal,
                             stability_probe_substeps=count - terminal))
    comparison_path = directory / "comparison.json"
    if comparison_path.exists():
        comparison = read_json(comparison_path)
        source_hashes[str(comparison_path)] = sha256(comparison_path)
        for name, expected in comparison.get("source_sha256", {}).items():
            snapshot = directory / "source" / name
            check(snapshot.is_file(), f"缺少执行源码快照:{name}")
            if snapshot.is_file():
                source_hashes[str(snapshot)] = sha256(snapshot)
                check(source_hashes[str(snapshot)] == expected, f"执行源码快照哈希不一致:{name}")
        for method in comparison["methods"]:
            group = [episode for episode in episodes if episode["method"] == method]
            check(len(group) == len(comparison["seeds"]), f"{method}:缺少预期seed")
            check(sum(e["first_hit_success"] for e in group) == comparison["aggregate"][method]["first_hit_success_count"],
                  f"{method}:汇总首次成功不一致")
            check(sum(e["stable_success"] for e in group) == comparison["aggregate"][method]["stable_success_count"],
                  f"{method}:汇总稳定成功不一致")
    tolerances = dict(tool_pd_velocity_error_px_s=1e-10, tool_position_integration_error_px=1e-10,
                      time_grid_error_s=1e-7, terminal_frame_time_error_s=1e-8,
                      terminal_pose_error_px_rad=5e-5, terminal_frame_pose_error_px_rad=1e-12,
                      terminal_coverage_reconstruction=1e-10, checked_coverage_reconstruction=1e-10,
                      first_hit_state_error=1e-12, first_hit_coverage_reconstruction=1e-10,
                      multiscale_selection_error_difference=1e-10, primitive_object_speed_px_s=1e-7,
                      primitive_object_omega_rad_s=1e-8, precontact_position_px=1.01e-5,
                      precontact_tool_speed_px_s=1e-4, complete_primitive_library_rms_px=1e-3,
                      complete_primitive_target_sequence_px=1e-10, probe_coverage_reconstruction=1e-10)
    for name, limit in tolerances.items():
        check(maxima[name] <= limit, f"{name}:{maxima[name]}超过{limit}")
    check(phase_contacts["TRANSIT"] == 0 and phase_contacts["SETTLE"] == 0, "空移/等待阶段有意外接触")
    check(all(sha256(Path(path)) == expected for path, expected in source_hashes.items()), "审计期间源数据改变")
    methods = {}
    for method in sorted(set(episode["method"] for episode in episodes)):
        group = [episode for episode in episodes if episode["method"] == method]
        comparable = [row["actual_vs_library_rms_px"] for row in rows
                      if row["method"] == method and row["actual_vs_library_rms_px"] is not None]
        methods[method] = dict(
            episodes=len(group), first_hit_successes=sum(episode["first_hit_success"] for episode in group),
            stable_successes=sum(episode["stable_success"] for episode in group),
            started_pushes=sum(episode["started_pushes"] for episode in group),
            completed_pushes=sum(episode["completed_pushes"] for episode in group),
            holds=sum(episode["holds"] for episode in group), complete_library_comparisons=len(comparable),
            complete_library_rms_mean_px=float(np.mean(comparable)) if comparable else None,
            complete_library_rms_max_px=max(comparable) if comparable else None,
        )
    return dict(
        passed=not violations, audit_version="multiscale_first_hit_and_physical_stop_v1",
        created_at_utc=datetime.now(timezone.utc).isoformat(), mode="只读已有轨迹，不推进仿真或修改原记录",
        violations=violations, episodes_checked=len(episodes), decisions_checked=len(rows),
        methods=methods,
        physical_substeps_checked=sum(e["total_substeps"] for e in episodes),
        complete_endpoint_comparisons=len(complete_rmses), early_truncated_endpoint_comparisons_excluded=excluded_truncated,
        complete_library_rms_mean_px=float(np.mean(complete_rmses)) if complete_rmses else None,
        complete_library_rms_max_px=max(complete_rmses) if complete_rmses else None,
        maxima=dict(maxima), acceptance_tolerances=tolerances, phase_contact_counts=dict(phase_contacts),
        bank_integrity=bank_integrity, twenty_px_reuse_validation=reuse_validation,
        success_checked_by_phase=dict(checked_counts),
        protocols=dict(
            first_hit="任务阶段每全局3子步检查coverage>0.95；另在PREPARE/OBSERVE入口检查；命中即停止原任务积分",
            bank_comparison="仅primitive_completed且response_bank_comparable的完整43+90步响应与对应实测推距比较；中途截断排除完整endpoint比较",
            stop_probe="首次命中后单独真实制动30步、退离，再VERIFY最多180步，要求连续30步coverage>0.95且物体v/ω和工具v达阈值；不恢复规划",
            hold="以可见目标在256实测推距动作和真实hold间打分；hold不是任务成功",
            motion="每子步核对工具PD更新与真实速度位置积分；不使用保存图片是否相似来推断物理运动",
        ),
        source_input_sha256=source_hashes, source_inputs_verified_unchanged=True,
        original_fixed20_task_prefix_checks=fixed_prefix_checks,
        script_sha256=sha256(Path(__file__).resolve()), episodes=episodes, decisions=rows,
    )


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, default=root / "data/flow_contact/pilot_t_v1")
    parser.add_argument("--multiscale-bank", type=Path, default=root / "data/flow_contact/pilot_t_multiscale_v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--original-fixed-run", type=Path,
                        default=root / "runs/pusht-lookup-closed-loop-v1")
    args = parser.parse_args()
    result = audit(args.run_dir, args.bank_dir, args.multiscale_bank, args.original_fixed_run)
    output = args.output or args.run_dir / "physics_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "episodes_checked", "decisions_checked", "complete_endpoint_comparisons", "early_truncated_endpoint_comparisons_excluded", "complete_library_rms_max_px", "violations")}, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit("多尺度闭环物理审计未通过")


if __name__ == "__main__":
    main()
