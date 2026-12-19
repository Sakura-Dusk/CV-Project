"""仅根据原响应和 validation 选中点，真实补采 32 次并导出 96 候选库。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from . import flow_contact_bank as collector
from .flow_contact_queries import score_flows


ADDITIONAL_CANDIDATES = 32
SELECTION_VERSION = "adjacent_response_change_validation_top2_equal_weight_v1"


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def midpoint_legal(geometry: dict, point: np.ndarray, normal: np.ndarray) -> bool:
    """检查连续接近扫掠：圆工具扫掠是两个端圆和圆心线段的并集。"""
    from shapely.geometry import LineString

    polygon = Polygon(geometry["outline_local"])
    radius = float(geometry["pusher_radius"])
    pre = point + (radius + collector.EPS) * normal
    touch = point + radius * normal
    # line 到 polygon 的距离 >= r，等价于接近圆工具扫掠不穿入物体。
    return bool(polygon.distance(Point(pre)) >= radius - 1e-8
                and polygon.distance(Point(touch)) >= radius - 1e-8
                and polygon.distance(LineString([pre, touch])) >= radius - 1e-8)


def choose_midpoints(geometry: dict, bank: dict, intervals: list,
                     validation_flow: np.ndarray) -> tuple[list[dict], dict, np.ndarray]:
    """选择规则不依赖任何新响应，且仅对 validation 查询计算排名。"""
    valid = bank["observed_mask"] & bank["numeric_valid_mask"]
    error = score_flows(validation_flow, bank["flow_exec"], float(geometry["length_scale"]), valid)
    ranking = np.argsort(np.where(valid[None], error, np.inf), axis=1, kind="stable")
    top1, top2 = ranking[:, 0], ranking[:, 1]
    vectors = np.roll(geometry["outline_local"], -1, axis=0) - geometry["outline_local"]
    edge_lengths = np.linalg.norm(vectors, axis=1)
    cumulative = np.r_[0.0, np.cumsum(edge_lengths)]
    eligible = []
    for interval_id, interval in enumerate(intervals):
        edge = int(interval["edge_id"])
        ids = np.flatnonzero(
            (geometry["candidate_edge_id"] == edge)
            & (geometry["candidate_arclength"] >= cumulative[edge] + interval["s_edge_start"] - 1e-8)
            & (geometry["candidate_arclength"] <= cumulative[edge] + interval["s_edge_end"] + 1e-8))
        ids = ids[np.argsort(geometry["candidate_arclength"][ids], kind="stable")]
        for left, right in zip(ids[:-1], ids[1:]):
            if not valid[left] or not valid[right]:
                continue
            midpoint = (geometry["candidates_local"][left] + geometry["candidates_local"][right]) / 2
            normal = geometry["candidate_normals_local"][left]
            legal = midpoint_legal(geometry, midpoint, normal)
            if not legal:
                raise RuntimeError(f"原合法区间的中点几何复核失败：{left}, {right}")
            change = float(np.sqrt(np.mean(np.sum(
                (bank["flow_exec"][left] - bank["flow_exec"][right]) ** 2, axis=1))))
            top1_count = int(np.sum((top1 == left) | (top1 == right)))
            top2_count = int(np.sum((top2 == left) | (top2 == right)))
            pair_count = int(np.sum(((top1 == left) & (top2 == right))
                                    | ((top1 == right) & (top2 == left))))
            sensitivity = (0.5 * top1_count + 0.25 * top2_count + pair_count) / len(validation_flow)
            eligible.append(dict(
                left=int(left), right=int(right), edge_id=edge, legal_interval_id=interval_id,
                arclength=float((geometry["candidate_arclength"][left] + geometry["candidate_arclength"][right]) / 2),
                point_local=midpoint.tolist(), normal_local=normal.tolist(),
                arc_gap_px=float(geometry["candidate_arclength"][right] - geometry["candidate_arclength"][left]),
                geometry_valid=legal, response_difference_rms_px=change,
                validation_top1_endpoint_count=top1_count,
                validation_top2_endpoint_count=top2_count,
                validation_top1_top2_pair_count=pair_count,
                validation_sensitivity=sensitivity,
            ))
    if len(eligible) < ADDITIONAL_CANDIDATES:
        raise RuntimeError("合法相邻中点不足32个，不允许跨角点或插值响应凑数")
    max_change = max(item["response_difference_rms_px"] for item in eligible)
    max_sensitivity = max(item["validation_sensitivity"] for item in eligible)
    for item in eligible:
        response_component = item["response_difference_rms_px"] / max(max_change, 1e-12)
        sensitivity_component = item["validation_sensitivity"] / max(max_sensitivity, 1e-12)
        item["response_component"] = response_component
        item["sensitivity_component"] = sensitivity_component
        item["selection_score"] = 0.5 * response_component + 0.5 * sensitivity_component
    eligible.sort(key=lambda item: (-item["selection_score"], item["edge_id"], item["arclength"]))
    for rank, item in enumerate(eligible):
        item["rank"] = rank
        item["selected"] = rank < ADDITIONAL_CANDIDATES
    policy = dict(
        version=SELECTION_VERSION, additional_candidates=ADDITIONAL_CANDIDATES,
        validation_query_count=len(validation_flow), eligible_midpoint_count=len(eligible),
        allowed_inputs=["原64候选的实测响应", "原合法区间与候选几何", "200条validation flow及其原64候选排名"],
        forbidden_inputs=["test查询、标签与指标", "32新候选的执行结果（选择时尚未采集）"],
        response_component="相邻原候选flow差的材料点RMS / 全部合法邻接对的最大差",
        validation_sensitivity="(0.5*top1端点出现次数+0.25*top2端点出现次数+top1/top2恰为本对次数)/validation查询数",
        sensitivity_component="validation_sensitivity / 全部合法邻接对的最大sensitivity",
        final_score="0.5*response_component+0.5*sensitivity_component",
        tie_break="edge_id升序，再原轮廓arclength升序",
        selection_frozen_before_execution=True, adapt_after_collection=False,
        all_ranked_midpoints=eligible,
    )
    return eligible[:ADDITIONAL_CANDIDATES], policy, error


def extend_geometry(original: dict, selected: list[dict]) -> dict:
    result = {key: value.copy() for key, value in original.items()}
    points = np.array([s["point_local"] for s in selected])
    normals = np.array([s["normal_local"] for s in selected])
    rot = collector.rotation(float(original["initial_pose"][2]))
    new_fields = dict(
        candidates_local=points, candidate_normals_local=normals,
        candidate_points=points @ rot.T + original["initial_pose"][:2],
        candidate_normals=normals @ rot.T,
        candidate_arclength=np.array([s["arclength"] for s in selected]),
        candidate_edge_id=np.array([s["edge_id"] for s in selected], dtype=original["candidate_edge_id"].dtype),
        candidate_valid_mask=np.ones(len(selected), dtype=bool),
    )
    for key, value in new_fields.items():
        result[key] = np.concatenate((original[key], value), axis=0)
    result["candidate_parent_pair"] = np.r_[
        np.full((len(original["candidates_local"]), 2), -1, dtype=np.int32),
        np.array([[s["left"], s["right"]] for s in selected], dtype=np.int32)]
    result["candidate_source"] = np.array(
        ["original_measured"] * len(original["candidates_local"]) + ["new_measured_midpoint"] * len(selected))
    return result


def extend_bank(original: dict, results: list[dict], names: list[str]) -> dict:
    result = {key: value.copy() for key, value in original.items()}
    n_total = np.array([r["n_total"] for r in results], dtype=original["n_total"].dtype)
    # 原hold覆盖最长150子步；这里仍沿用真实同窗数据，绝不写死0。
    if n_total.max() >= len(original["hold_flow_trajectory"]):
        raise RuntimeError("原hold不足以覆盖新候选结束时刻")
    new = dict(
        flow_exec=np.stack([r["flow_exec"] for r in results]),
        end_poses=np.array([r["end_pose"] for r in results]),
        observed_mask=np.ones(len(results), dtype=bool),
        numeric_valid_mask=np.array([r["numeric_valid"] for r in results]),
        contact_success=np.array([r["contact_success"] for r in results]),
        status=np.array([r["status"] for r in results]),
        n_total=n_total,
        n_approach=np.array([r["n_approach"] for r in results]),
        n_push=np.array([r["n_push"] for r in results]),
        first_contact_error=np.array([r["first_contact_local_error_px"] if r["first_contact_local_error_px"] is not None else np.nan for r in results]),
        flow_approach=np.stack([r["flow_approach"] if r["flow_approach"] is not None else np.full_like(r["flow_exec"], np.nan) for r in results]),
        flow_post=np.stack([r["flow_post"] if r["flow_post"] is not None else np.full_like(r["flow_exec"], np.nan) for r in results]),
        flow_hold=original["hold_flow_trajectory"][n_total],
        rollout_id=np.array(names, dtype=original["rollout_id"].dtype),
    )
    for key, value in new.items():
        result[key] = np.concatenate((original[key], value), axis=0)
    return result


def check_prefix(original: dict, expanded: dict, candidate_fields: set[str], count: int) -> None:
    for key, value in original.items():
        expected = expanded[key][:count] if key in candidate_fields else expanded[key]
        if not np.array_equal(value, expected, equal_nan=value.dtype.kind == "f"):
            raise RuntimeError(f"扩充库改变了原字段：{key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--query-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bank_dir, query_dir, output = args.bank_dir.resolve(), args.query_dir.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖或重复采集：{output}")
    bank = load_npz(bank_dir / "response_bank.npz")
    geometry = load_npz(bank_dir / "geometry.npz")
    if len(bank["flow_exec"]) != 64:
        raise ValueError("此固定预算入口只接受原64候选库")
    with np.load(query_dir / "references_clean.npz", allow_pickle=False) as queries:
        validation_mask = queries["split"] == "validation"
        # 仅选取validation；test不评分，不作选点/阈值依据。
        validation_flow = queries["flow_target"][validation_mask].copy()
        validation_ids = queries["query_id"][validation_mask].copy()
        if queries["supervision_semantics"].item() != "clean_request":
            raise ValueError("本实验只接收冻结clean请求")
    if len(validation_flow) != 200:
        raise ValueError("预期200条冻结validation请求")
    source_paths = [bank_dir / name for name in ("geometry.npz", "response_bank.npz", "context.json", "manifest-bank.json")]
    source_paths += [query_dir / name for name in ("references_clean.npz", "labels_clean.npz", "clean_query_report.json")]
    source_hashes = {str(path): collector.sha256(path) for path in source_paths}
    intervals = json.loads((bank_dir / "qc" / "legal-intervals.json").read_text())["intervals"]
    selected, policy, original_errors = choose_midpoints(geometry, bank, intervals, validation_flow)
    policy["source_hashes"] = source_hashes
    policy["source_hashes"][str(bank_dir / "qc" / "legal-intervals.json")] = collector.sha256(bank_dir / "qc" / "legal-intervals.json")
    policy["validation_query_ids"] = validation_ids.tolist()
    policy["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "rollouts").mkdir(parents=True)
    collector.json_write(output / "selection_policy.json", policy)
    frozen_selection_hash = collector.sha256(output / "selection_policy.json")
    expanded_geometry = extend_geometry(geometry, selected)
    np.savez_compressed(output / "geometry.npz", **expanded_geometry)
    results, names = [], []
    journal_path = output / "execution-journal.jsonl"
    for ordinal, midpoint in enumerate(selected):
        candidate_id = 64 + ordinal
        name = f"dense-{candidate_id:02d}"
        started = dict(id=name, candidate_id=candidate_id, parent_pair=[midpoint["left"], midpoint["right"]], status="started")
        with journal_path.open("a") as handle:
            handle.write(json.dumps(started) + "\n")
        recorder, result = collector.run_push(expanded_geometry, candidate_id, bank["initial_pose"])
        collector.save_push(recorder, result, output / "rollouts" / f"{name}.npz", dict(
            execution_id=name, role="dense_midpoint", parent_pair=[midpoint["left"], midpoint["right"]],
            selection_policy_sha256=frozen_selection_hash,
        ))
        if result["contact_success"] and result["n_push"] != 90:
            raise RuntimeError("统一原语接触后子步数错误")
        with journal_path.open("a") as handle:
            handle.write(json.dumps(dict(id=name, status="finished", outcome=result["status"], n_total=result["n_total"])) + "\n")
        results.append(result)
        names.append(name)
        print(json.dumps(dict(candidate=candidate_id, parent_pair=[midpoint["left"], midpoint["right"]],
                              status=result["status"], numeric_valid=result["numeric_valid"],
                              n_total=result["n_total"])), flush=True)
    expanded_bank = extend_bank(bank, results, names)
    geometry_candidate_fields = {key for key in geometry if key.startswith("candidate")}
    bank_candidate_fields = set(bank) - {"initial_pose", "hold_flow_trajectory"}
    check_prefix(geometry, expanded_geometry, geometry_candidate_fields, 64)
    check_prefix(bank, expanded_bank, bank_candidate_fields, 64)
    np.savez_compressed(output / "response_bank.npz", **expanded_bank)

    # 完整检查新日志的真实起终位姿、时间、PD目标；不再推进任何物理。
    trajectory_errors = []
    for index, (result, name) in enumerate(zip(results, names)):
        raw = load_npz(output / "rollouts" / f"{name}.npz")
        states = raw["states"]
        points = expanded_geometry["material_points_local"]
        pose = states[-1, :3]
        rebuilt = points @ collector.rotation(float(pose[2])).T + pose[:2] - geometry["initial_points"]
        trajectory_errors.append(float(np.max(np.abs(rebuilt - expanded_bank["flow_exec"][64 + index]))))
        if len(states) != result["n_total"] + 1 or len(raw["pd_targets"]) != result["n_total"]:
            raise RuntimeError("轨迹日志长度与时间窗不一致")
        if not np.allclose(raw["time"], np.arange(len(states)) * collector.DT, rtol=0, atol=0):
            raise RuntimeError("轨迹时间网格错误")
        if np.any(states[0, [3, 4, 5, 9, 10, 11]]):
            raise RuntimeError("新候选初始速度非零")
        if result["contact_success"]:
            tc = result["first_contact_substep"]
            if result["n_total"] != tc + 90 or (raw["phase"] == 1).sum() != 90:
                raise RuntimeError("新候选没有完整执行接触后90子步")
    valid = expanded_bank["observed_mask"] & expanded_bank["numeric_valid_mask"]
    expanded_errors = score_flows(validation_flow, expanded_bank["flow_exec"], float(geometry["length_scale"]), valid)
    old_min, new_min = np.nanmin(original_errors, axis=1), np.nanmin(expanded_errors, axis=1)
    if np.any(new_min > old_min + 1e-14):
        raise RuntimeError("保留原候选的扩充库最小误差反而变大")
    length = float(geometry["length_scale"])
    old_rms, new_rms = np.sqrt(old_min) * length, np.sqrt(new_min) * length
    new_winner = np.nanargmin(expanded_errors, axis=1) >= 64
    np.savez_compressed(output / "validation_comparison.npz", query_id=validation_ids,
                        errors_64=original_errors, errors_96=expanded_errors,
                        minimum_error_64=old_min, minimum_error_96=new_min,
                        minimum_rms_px_64=old_rms, minimum_rms_px_96=new_rms,
                        winner_96=np.nanargmin(expanded_errors, axis=1))
    for path_text, expected_hash in source_hashes.items():
        if collector.sha256(Path(path_text)) != expected_hash:
            raise RuntimeError(f"只读源数据在运行期间改变：{path_text}")
    if collector.sha256(output / "selection_policy.json") != frozen_selection_hash:
        raise RuntimeError("采集后修改了选点策略")
    context = json.loads((bank_dir / "context.json").read_text())
    context["geometry"]["candidate_count"] = 96
    context["original_bank_directory"] = str(bank_dir)
    context["original_candidate_count"] = 64
    context["additional_real_executions"] = 32
    context["selection_version"] = SELECTION_VERSION
    context["rollout_resolution"] = "前64项rollout_id在original_bank_directory/rollouts解析；新增32项在本目录rollouts解析"
    collector.json_write(output / "context.json", context)
    initial_error = max(float(np.max(np.abs(r["initial_points"] - geometry["initial_points"]))) for r in results)
    status = np.array([r["status"] for r in results])
    passed = bool(all(r["numeric_valid"] for r in results)
                  and initial_error <= 1e-5 * length
                  and max(trajectory_errors) <= 1e-5 * length)
    report = dict(
        passed=passed, original_bank_candidates=64, expanded_bank_candidates=96,
        additional_real_executions=32, original_candidates_recollected=0,
        debug_pushes=0, additional_hold_executions=0, hold="原hold_flow_trajectory按每条n_total取实测同窗",
        source_hashes=source_hashes, selection_policy_sha256=frozen_selection_hash,
        selection_version=SELECTION_VERSION, selection_used_split="validation_only",
        test_queries_used_for_selection_or_dense_report=False,
        selected_parent_pairs=[[s["left"], s["right"]] for s in selected],
        selected_edge_counts={str(edge): int(np.sum(expanded_geometry["candidate_edge_id"][64:] == edge))
                              for edge in range(8)},
        status_counts={str(s): int(np.sum(status == s)) for s in np.unique(status)},
        numeric_valid_count=int(sum(r["numeric_valid"] for r in results)),
        contact_success_count=int(sum(r["contact_success"] for r in results)),
        max_initial_material_abs_error_px=initial_error,
        max_saved_trajectory_flow_abs_error_px=max(trajectory_errors),
        all_original_fields_exactly_preserved=True,
        first_contact_substeps=sorted(set(r["first_contact_substep"] for r in results if r["first_contact_substep"] is not None)),
        total_substeps=sorted(set(r["n_total"] for r in results)),
        validation=dict(
            count=len(validation_flow), mean_minimum_error_64=float(old_min.mean()),
            mean_minimum_error_96=float(new_min.mean()),
            mean_minimum_error_drop=float((old_min - new_min).mean()),
            relative_mean_error_drop=float((old_min.mean() - new_min.mean()) / old_min.mean()),
            mean_rms_px_64=float(old_rms.mean()), mean_rms_px_96=float(new_rms.mean()),
            median_rms_px_64=float(np.median(old_rms)), median_rms_px_96=float(np.median(new_rms)),
            improved_fraction=float(np.mean(old_min - new_min > 1e-12)),
            new_midpoint_winner_count=int(new_winner.sum()),
            reachable_1px_fraction_64=float(np.mean(old_rms <= 1)),
            reachable_1px_fraction_96=float(np.mean(new_rms <= 1)),
        ),
        limitations=["只补32个已选区间的中点，不能宣称连续接触最优或全网格收敛",
                     "validation参与选点，validation改善属于自适应诊断；冻结后的test由统一评测入口独立报告",
                     "未用响应插值冒充新物理测量；原64项不重采，新增32项均真实执行",
                     "接触冲量为原始solver诊断量；不将其直接累加作真实净冲量"],
    )
    collector.json_write(output / "dense_report.json", report)
    v = report["validation"]
    lines = ["# 响应库按需中点加密：实际执行与validation诊断", "",
             "仅使用原64个响应和200条validation排名，冻结32个同合法区间的相邻候选中点后真实执行。test未参与选点或本报告。", "",
             f"新增32次物理执行，原64项逐元素保留；新增数值有效 {report['numeric_valid_count']}/32，初触成功 {report['contact_success_count']}/32。",
             f"初触子步 {report['first_contact_substeps']}，总子步 {report['total_substeps']}；初态最大误差 {initial_error:.6g}px，轨迹重建flow误差 {max(trajectory_errors):.6g}px。", "",
             "| validation指标 | 原64 | 扩充96 |", "|---|---:|---:|",
             f"| 平均最小归一化MSE | {v['mean_minimum_error_64']:.9g} | {v['mean_minimum_error_96']:.9g} |",
             f"| 平均最小flow RMS (px) | {v['mean_rms_px_64']:.6f} | {v['mean_rms_px_96']:.6f} |",
             f"| 1px内比例 | {v['reachable_1px_fraction_64']:.1%} | {v['reachable_1px_fraction_96']:.1%} |", "",
             f"平均最小MSE下降 {v['relative_mean_error_drop']:.2%}；{v['improved_fraction']:.1%} validation请求得到严格改善，{v['new_midpoint_winner_count']}条最优选中新增中点。", "",
             "选点分数为响应变化与validation排名敏感度各占0.5，完整公式、56对排序与选点前冻结哈希见selection_policy.json。",
             "validation参与选点，其改善作为加密诊断；冻结后的test结果由统一评测入口另报。该库不代表连续物理最优。", "",
             "前64条日志仍引用原库，新增日志在本目录rollouts；原hold按同窗复用，没有新增hold或隐藏复测。", ""]
    (output / "dense_report.md").write_text("\n".join(lines))
    snapshot = output / "flow_contact_dense_at_collection.py"
    snapshot.write_bytes(Path(__file__).read_bytes())
    manifest = dict(
        dataset_id="pilot_t_validation_midpoints_96_v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        passed=passed, original_bank_dir=str(bank_dir), original_hashes=source_hashes,
        physical_executions_new=32, candidate_count=96,
        reused_collector_sha256=collector.sha256(Path(collector.__file__)),
        dense_source_sha256=collector.sha256(Path(__file__)),
        selection_frozen_sha256=frozen_selection_hash,
        files={str(path.relative_to(output)): collector.sha256(path) for path in sorted(output.rglob("*")) if path.is_file()},
    )
    collector.json_write(output / "manifest-dense.json", manifest)
    print(json.dumps(dict(output=str(output), passed=passed, additional_real_executions=32,
                          validation=report["validation"]), ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("加密数据已保存但数值验收失败，不能用于正式教师评测")


if __name__ == "__main__":
    main()
