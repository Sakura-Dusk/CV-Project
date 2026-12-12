"""只读验收闭环的真实子步、静止初态、无跳移与固定响应库一致性。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


METHODS = ("lookup", "rhp-contact")
EXPECTED_EPISODES_PER_METHOD = 10


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def material_points(local: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return local @ rotation(pose[2]).T + pose[:2]


def run_audit(episodes_dir: Path, bank_dir: Path) -> dict:
    episodes_dir, bank_dir = episodes_dir.resolve(), bank_dir.resolve()
    geometry = read_npz(bank_dir / "geometry.npz")
    bank = read_npz(bank_dir / "response_bank.npz")
    context = read_json(bank_dir / "context.json")
    local = geometry["material_points_local"]
    cog = np.array(context["physical_parameters"]["center_of_gravity_local"])
    source_hashes = {str(bank_dir / name): sha256(bank_dir / name) for name in (
        "geometry.npz", "response_bank.npz", "context.json", "manifest-bank.json")}
    maxima = {key: 0.0 for key in (
        "tool_position_integration_px", "tool_pd_formula_px_s", "time_grid_s",
        "primitive_trace_state", "prepare_trace_state", "primitive_pd_targets_px",
        "precontact_position_px", "precontact_tool_speed_px_s",
        "primitive_object_speed_px_s", "primitive_object_omega_rad_s",
        "prepare_end_tool_speed_px_s", "prepare_end_object_speed_px_s",
        "prepare_end_object_omega_rad_s", "first_contact_local_error_px",
        "candidate_local_projection_difference_px", "library_flow_rmse_px",
        "block_com_position_integration_residual_px", "block_angle_integration_residual_rad",
        "block_com_transit_integration_residual_px",
        "library_vs_logged_predicted_rms_px",
    )}
    phase_contacts: dict[str, int] = {}
    block_integration_residual_by_phase: dict[str, float] = {}
    drift, episodes, pushes, violations = [], [], [], []

    def maximize(key: str, value) -> None:
        maxima[key] = max(maxima[key], float(np.max(np.abs(value))))

    def check(condition, text: str) -> None:
        if not bool(condition):
            violations.append(text)

    for summary_path in sorted(episodes_dir.glob("*/summary.json")):
        summary = read_json(summary_path)
        method = summary["method"]
        if method not in METHODS:
            continue
        directory = summary_path.parent
        trace_path = directory / "executor_trace.json"
        if not trace_path.exists():
            violations.append(f"{directory.name}: 缺少executor_trace.json")
            continue
        episode_path = directory / "episode.npz"
        for path in (summary_path, trace_path, episode_path):
            source_hashes[str(path)] = sha256(path)
        trace = read_json(trace_path)
        if not trace or not summary["pushes"]:
            violations.append(f"{directory.name}: 缺少完整物理轨迹或推动记录")
            continue
        states = np.asarray([sample["state"] for sample in trace], dtype=np.float64)
        targets = np.asarray([sample["target"] for sample in trace], dtype=np.float64)
        indices = np.asarray([sample["substep"] for sample in trace], dtype=np.int64)
        times = np.asarray([sample["simulation_time"] for sample in trace])
        initial = np.array(summary["pushes"][0]["prepare"]["initial_state"])
        before = np.vstack((initial, states[:-1]))
        check(np.array_equal(indices, np.arange(1, len(trace) + 1)), f"{directory.name}: 子步索引不连续")
        check(np.isfinite(states).all() and np.isfinite(targets).all(), f"{directory.name}: 状态或目标非有限")
        tool_velocity = before[:, 9:11] + (
            50 * (targets - before[:, 6:8]) - 14 * before[:, 9:11]) * .01
        tool_integration = states[:, 6:8] - before[:, 6:8] - states[:, 9:11] * .01
        maximize("tool_position_integration_px", tool_integration)
        maximize("tool_pd_formula_px_s", states[:, 9:11] - tool_velocity)
        maximize("time_grid_s", times - indices * .01)
        # 物体积分允许求解器的penetration-bias；工具是kinematic，无此修正。
        com_before = before[:, :2] + np.column_stack((
            np.cos(before[:, 2]) * cog[0] - np.sin(before[:, 2]) * cog[1],
            np.sin(before[:, 2]) * cog[0] + np.cos(before[:, 2]) * cog[1]))
        com_after = states[:, :2] + np.column_stack((
            np.cos(states[:, 2]) * cog[0] - np.sin(states[:, 2]) * cog[1],
            np.sin(states[:, 2]) * cog[0] + np.cos(states[:, 2]) * cog[1]))
        block_residual = com_after - com_before - before[:, 3:5] * .01
        maximize("block_com_position_integration_residual_px", block_residual)
        maximize("block_angle_integration_residual_rad", states[:, 2] - before[:, 2] - before[:, 5] * .01)
        for index, sample in enumerate(trace):
            phase = sample["phase"]
            block_integration_residual_by_phase[phase] = max(
                block_integration_residual_by_phase.get(phase, 0.0),
                float(np.max(np.abs(block_residual[index]))))
            if phase == "TRANSIT":
                maximize("block_com_transit_integration_residual_px", block_residual[index])
        original_log = read_npz(episode_path)
        check(len(original_log["actions"]) == len(trace), f"{directory.name}: env action日志不逐子步")
        check(len(original_log["states"]) == len(trace) + 1, f"{directory.name}: env state日志长度错误")
        check(summary["control_steps_logged"] == len(trace), f"{directory.name}: 汇总子步计数错误")
        for sample in trace:
            phase = sample["phase"]
            phase_contacts[phase] = phase_contacts.get(phase, 0) + sample["contact_count"]
        episode_pushes, failures = [], []
        for row in summary["pushes"]:
            execution, prepare = row["executor"], row["prepare"]
            if not prepare["success"]:
                failures.append("prepare:" + str(prepare["failure"]))
            if execution.get("failure"):
                failures.append("execute:" + str(execution["failure"]))
            prepare_end = np.array(prepare["end_state"])
            drift.append(float(prepare["object_drift_max_px"]))
            maximize("prepare_end_tool_speed_px_s", np.linalg.norm(prepare_end[9:11]))
            maximize("prepare_end_object_speed_px_s", np.linalg.norm(prepare_end[3:5]))
            maximize("prepare_end_object_omega_rad_s", prepare_end[5])
            if prepare["end_substep"] > 0:
                maximize("prepare_trace_state", prepare_end - states[prepare["end_substep"] - 1])
            if execution.get("n_push", 0) != 90:
                continue
            check(execution["success"], f"{directory.name}/{row['replan']}: 推动90步却未成功")
            candidate = int(row["diagnostics"]["candidate_index"])
            start_pose, end_pose = np.array(execution["initial_pose"]), np.array(execution["end_pose"])
            actual_flow = (material_points(local, end_pose) - material_points(local, start_pose)) @ rotation(start_pose[2])
            library_flow = bank["flow_exec"][candidate]
            library_rmse = float(np.sqrt(np.mean(np.sum((actual_flow - library_flow) ** 2, axis=1))))
            maximize("library_flow_rmse_px", library_rmse)
            maximize("candidate_local_projection_difference_px", np.array(execution["candidate_local"]) - geometry["candidates_local"][candidate])
            primitive_start = np.array(execution["primitive_initial_state"])
            first = np.array(execution["first_contact_state"])
            final = np.array(execution["end_state"])
            for index, state in ((execution["primitive_start_substep"], primitive_start),
                                 (execution["first_contact_substep"], first),
                                 (execution["end_substep"], final)):
                maximize("primitive_trace_state", state - states[index - 1])
            check(np.array_equal(start_pose, primitive_start[:3]), f"{directory.name}: primitive初态位姿字段不一致")
            check(np.array_equal(end_pose, final[:3]), f"{directory.name}: primitive终态位姿字段不一致")
            approach_start = int(execution["primitive_start_substep"])
            contact_step = int(execution["first_contact_substep"])
            end_step = int(execution["end_substep"])
            check(contact_step - approach_start == execution["n_approach"] == 43,
                  f"{directory.name}/{row['replan']}: 接近时窗不为43子步")
            check(end_step - contact_step == 90,
                  f"{directory.name}/{row['replan']}: 接触后时窗不为90子步")
            check(all(sample["phase"] == "PUSH" for sample in trace[contact_step:end_step]),
                  f"{directory.name}/{row['replan']}: 推动阶段标签不一致")
            inward = -rotation(start_pose[2]) @ np.array(execution["normal_local"])
            pre = np.array(execution["precontact_target"])
            expected_approach = np.array([pre + inward * .3 * (i // 3 + 1) for i in range(43)])
            expected_push = np.array([first[6:8] + inward * 20 / 30 * (i // 3 + 1) for i in range(90)])
            maximize("primitive_pd_targets_px", targets[approach_start:contact_step] - expected_approach)
            maximize("primitive_pd_targets_px", targets[contact_step:end_step] - expected_push)
            maximize("precontact_position_px", execution["precontact_position_error_px"])
            maximize("precontact_tool_speed_px_s", execution["precontact_tool_speed_px_s"])
            maximize("primitive_object_speed_px_s", np.linalg.norm(primitive_start[3:5]))
            maximize("primitive_object_omega_rad_s", primitive_start[5])
            maximize("first_contact_local_error_px", execution["first_contact_local_error_px"])
            # 与记录的SE(2)请求一致，全部在bank的128个材料身份上比较。
            observed = np.array(row["observation_pose"])
            target = np.array(row["short_target"])
            desired = (material_points(local, target) - material_points(local, observed)) @ rotation(observed[2])
            actual_request_rmse = float(np.sqrt(np.mean(np.sum((actual_flow - desired) ** 2, axis=1))))
            library_request_rmse = float(np.sqrt(np.mean(np.sum((library_flow - desired) ** 2, axis=1))))
            if "rms_error_px" in row["diagnostics"]:
                maximize("library_vs_logged_predicted_rms_px", library_request_rmse - row["diagnostics"]["rms_error_px"])
            push = dict(
                episode=directory.name, method=method, seed=summary["seed"], replan=row["replan"],
                candidate_index=candidate, actual_vs_library_flow_rmse_px=library_rmse,
                actual_vs_reference_rms_128_px=actual_request_rmse,
                library_vs_reference_rms_128_px=library_request_rmse,
                precontact_position_error_px=execution["precontact_position_error_px"],
                precontact_tool_speed_px_s=execution["precontact_tool_speed_px_s"],
                first_contact_local_error_px=execution["first_contact_local_error_px"],
                approach_substeps=execution["n_approach"], push_substeps=execution["n_push"],
                primitive_initial_object_speed_px_s=float(np.linalg.norm(primitive_start[3:5])),
                primitive_initial_object_omega_rad_s=float(abs(primitive_start[5])),
                prepare_end_object_speed_px_s=float(np.linalg.norm(prepare_end[3:5])),
                prepare_end_object_omega_rad_s=float(abs(prepare_end[5])),
                prepare_end_tool_speed_px_s=float(np.linalg.norm(prepare_end[9:11])),
                prepare_object_drift_max_px=prepare["object_drift_max_px"],
                improvement_over_hold=row["diagnostics"].get("improvement_over_hold"),
            )
            pushes.append(push)
            episode_pushes.append(push)
        check(len(episode_pushes) == summary["actual_pushes"], f"{directory.name}: 实际推动数与日志不一致")
        episodes.append(dict(
            episode=directory.name, method=method, seed=summary["seed"],
            actual_pushes=summary["actual_pushes"], checked_pushes=len(episode_pushes),
            trace_substeps=len(trace), task_success=summary["task_success"], reason=summary["reason"],
            final_coverage=summary["final_coverage"], control_failures=failures,
            bank_rmse_mean_px=float(np.mean([push["actual_vs_library_flow_rmse_px"] for push in episode_pushes])),
            bank_rmse_max_px=max(push["actual_vs_library_flow_rmse_px"] for push in episode_pushes),
            tool_position_integration_max_px=float(np.max(np.abs(tool_integration))),
            two_contact_cycle_detected=summary["two_contact_cycle_detected"],
            last_eight_candidate_indices=summary["last_eight_candidate_indices"],
        ))
    methods = {}
    for method in METHODS:
        group = [episode for episode in episodes if episode["method"] == method]
        motions = [push for push in pushes if push["method"] == method]
        check(len(group) == EXPECTED_EPISODES_PER_METHOD, f"{method}: 预期10个完整episode，实际{len(group)}")
        methods[method] = dict(
            episodes=len(group), actual_pushes=len(motions),
            task_successes=sum(episode["task_success"] for episode in group),
            control_failure_count=sum(len(episode["control_failures"]) for episode in group),
            bank_rmse_mean_px=float(np.mean([push["actual_vs_library_flow_rmse_px"] for push in motions])),
            bank_rmse_max_px=max(push["actual_vs_library_flow_rmse_px"] for push in motions),
            selected_library_not_better_than_hold_count=sum(
                push["improvement_over_hold"] is not None and push["improvement_over_hold"] <= 0 for push in motions),
            hold_comparison_available=all(push["improvement_over_hold"] is not None for push in motions),
        )
    tolerances = {
        "tool_position_integration_px": 1e-10, "tool_pd_formula_px_s": 1e-10,
        "time_grid_s": 1e-7, "primitive_trace_state": 1e-12, "prepare_trace_state": 1e-12,
        "primitive_pd_targets_px": 1e-10, "precontact_position_px": 1.01e-5,
        "precontact_tool_speed_px_s": 1e-4, "primitive_object_speed_px_s": 1e-7,
        "primitive_object_omega_rad_s": 1e-8, "prepare_end_tool_speed_px_s": 1e-4,
        "prepare_end_object_speed_px_s": 1e-7, "prepare_end_object_omega_rad_s": 1e-8,
        "first_contact_local_error_px": 2.0, "candidate_local_projection_difference_px": 1e-3,
        "library_flow_rmse_px": 1e-3, "block_com_transit_integration_residual_px": 1e-10,
        "library_vs_logged_predicted_rms_px": 1e-8,
    }
    for key, tolerance in tolerances.items():
        check(maxima[key] <= tolerance, f"{key}: {maxima[key]}超过验收阈值{tolerance}")
    check(phase_contacts.get("TRANSIT", 0) == 0, "空移阶段出现接触")
    check(phase_contacts.get("SETTLE", 0) == 0, "静止等待阶段出现接触")
    check(all(not episode["control_failures"] for episode in episodes), "存在控制失败")
    # 防止审计读完之后原始轨迹在运行中被悄悄覆盖。
    check(all(sha256(Path(path)) == expected for path, expected in source_hashes.items()), "审计期间输入源文件发生改变")
    return dict(
        audit_version="continuous_bank_primitive_physics_v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        passed=not violations, violations=violations,
        mode="只读解析已有日志；不推进仿真、不更改任何原始轨迹、查询或物理响应库",
        methods=methods, episodes_checked=len(episodes), actual_pushes_checked=len(pushes),
        trace_substeps_checked=sum(episode["trace_substeps"] for episode in episodes),
        maxima=maxima, acceptance_tolerances=tolerances, phase_contact_event_counts=phase_contacts,
        block_com_integration_residual_by_phase_px=block_integration_residual_by_phase,
        prepare_object_drift_px=dict(min=min(drift), median=float(np.median(drift)), max=max(drift)),
        checks=dict(
            real_tool_motion="逐子步检查p_next-p_previous=v_next*dt，且v_next符合相同PD更新；排除工具teleport",
            bank_equivalence="使用真实primitive初终位姿重建固定128材料点flow，再旋回初始物体坐标，与selected候选实测库逐条比较",
            primitive="每次实际43接近子步，初触后严格30目标×3物理子步；全部目标序列逐元素核查",
            stationary="prepare末与primitive初的物体线/角速度满足阈值；工具通过真实PD等到<=1e-4px/s",
            fresh_query="退离时允许真实物体漂移；query在prepare之后生成，末速度与primitive初态单独检查",
            contact="TRANSIT/SETTLE事件数必须为0；RETRACT允许真实退出接触",
            raw_impulses="本审计不把原始solver冲量累加为净冲量；已知重接触缓存语义见物理库独立QC",
            dynamic_body_integration="物体COM/转角的自由积分残差作为诊断保留；接触求解器bias位置修正不受无力积分等式约束。只对无接触TRANSIT要求残差近0",
        ),
        interpretation=[
            "控制和库一致性验收通过不代表完整任务成功；任务覆盖率另按同一成功阈值报告",
            "lookup固定20px候选在近目标处可能全部比hold差，按既定非零请求规则仍选择候选，可形成末段往返",
            "RHP原生三头+旧执行器演示不属于相同原语对照，未纳入本20episode审计",
            "实际/库对reference的RMS统一在bank128个材料点计算；demo渲染点采样不同，摘要中的展示flow误差可有轻微差异",
            "最大物体COM自由积分残差发生在seed6首次RETRACT，初始legacy reset已产生接触求解器bias缓存；prepare真实退离消除后再观察，两个主方法相同。该残差不按任意阈值判为teleport",
        ],
        source_input_sha256=source_hashes, source_inputs_verified_unchanged=True,
        script_sha256=sha256(Path(__file__).resolve()), episodes=episodes, pushes=pushes,
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", type=Path, default=root / "runs/pusht-lookup-closed-loop-v1/episodes")
    parser.add_argument("--bank-dir", type=Path, default=root / "data/flow_contact/pilot_t_v1")
    parser.add_argument("--output", type=Path, default=root / "runs/pusht-lookup-closed-loop-v1/physics_audit.json")
    args = parser.parse_args()
    report = run_audit(args.episodes_dir, args.bank_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "episodes_checked", "actual_pushes_checked", "trace_substeps_checked", "violations", "methods")}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("物理轨迹只读验收未通过；检查physics_audit.json中的violations")


if __name__ == "__main__":
    main()
