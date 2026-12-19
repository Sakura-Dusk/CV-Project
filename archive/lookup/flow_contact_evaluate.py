"""在冻结 clean 测试集上比较随机、几何、响应库检索，并抽样重放。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .flow_contact_baselines import (
    apply_stop, candidate_reference_flow, geometry_contacts, lookup_contacts,
    random_contacts, shared_stop_mask,
)
from .flow_contact_queries import score_flows


METHODS = ("random", "geometry", "lookup")
METHOD_NAMES = {"random": "随机合法接触", "geometry": "几何启发式", "lookup": "响应库检索"}
EVALUATION_VERSION = "clean_baselines_v1"


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_bank(directory):
    directory = Path(directory)
    geometry = load_npz(directory / "geometry.npz")
    bank = load_npz(directory / "response_bank.npz")
    count = len(bank["flow_exec"])
    legal = np.asarray(geometry.get("candidate_valid_mask", np.ones(count)), dtype=bool)
    valid = legal & bank["observed_mask"].astype(bool) & bank["numeric_valid_mask"].astype(bool)
    if not valid.any() or legal.shape != (count,):
        raise ValueError("候选合法性／观测状态错误")
    if bank["flow_exec"].shape[1:] != geometry["initial_points"].shape:
        raise ValueError("响应与材料点形状不一致")
    hold = np.asarray(bank["flow_hold"])
    if hold.shape == geometry["initial_points"].shape:
        hold = np.broadcast_to(hold, bank["flow_exec"].shape)
    if hold.shape != bank["flow_exec"].shape or not np.isfinite(hold[valid]).all():
        raise ValueError("hold 形状或数值无效")
    # 本轮是静止上下文。若引入动态时窗，必须另行定义不同方法的 hold 评价。
    if np.max(np.linalg.norm(hold[valid], axis=-1)) > 1e-8:
        raise ValueError("本评测只支持已验收静止 hold；动态上下文需单独时窗定义")
    return {"directory": directory, "geometry": geometry, "bank": bank, "valid": valid, "hold": hold}


def evaluate_bank(dataset, queries, random_seed_count=30):
    """方法只读输入；评价重算 target 效果，near-zero 共用停止规则。"""
    geometry, bank, valid = dataset["geometry"], dataset["bank"], dataset["valid"]
    inputs, targets = queries["flow_input"], queries["flow_target"]
    length = float(geometry["length_scale"])
    error_matrix = score_flows(targets, bank["flow_exec"], length, valid)
    hold_errors = score_flows(targets, dataset["hold"][:1], length)[:, 0]
    stop = shared_stop_mask(inputs)
    candidate_flow = candidate_reference_flow(
        geometry["initial_points"], geometry["candidate_points"],
        queries["translation"], queries["rotation"])
    geometry_indices = apply_stop(geometry_contacts(candidate_flow, geometry["candidate_normals"], valid), stop)
    lookup_indices = apply_stop(lookup_contacts(inputs, bank["flow_exec"], length, valid), stop)
    random_indices = np.stack([apply_stop(random_contacts(valid, len(inputs), seed), stop)
                               for seed in range(random_seed_count)])
    selections = {"random": random_indices, "geometry": geometry_indices[None], "lookup": lookup_indices[None]}
    minimum = np.nanmin(error_matrix, axis=1)
    minimum[stop] = hold_errors[stop]
    metrics, selected_errors = {}, {}
    for method, indices in selections.items():
        errors = error_matrix[np.arange(len(inputs))[None, :], np.maximum(indices, 0)]
        errors = np.where(indices < 0, hold_errors[None, :], errors)
        regret = errors - minimum[None, :]
        if np.min(regret) < -1e-12:
            raise ValueError("选择误差小于共同停止规则下的库内最优，可能评分不一致")
        regret = np.maximum(regret, 0.0)
        selected_errors[method] = errors
        rms = np.sqrt(errors) * length
        metrics[method] = {
            "mean_rms_px": rms,
            "mean_normalized_mse": errors,
            "mean_rms_regret_px": rms - np.sqrt(minimum)[None, :] * length,
            "mean_normalized_regret": regret,
            "improvement_rate": (errors < hold_errors[None, :] - 1e-12).astype(float),
            "no_worse_than_hold_rate": (errors <= hold_errors[None, :] + 1e-12).astype(float),
            "within_1px_rate": (rms <= 1.0).astype(float),
            "optimal_selection_rate": (regret <= 1e-12).astype(float),
        }
    if not np.allclose(selected_errors["lookup"][0], minimum, atol=1e-12, rtol=0):
        raise ValueError("clean lookup 未达到有限库最优")
    # 精确的均匀随机期望仅用于核查 Monte Carlo，决策仍是每次只选一个接触。
    exact_random = {}
    for name, values in {
        "mean_rms_px": np.sqrt(error_matrix[:, valid]) * length,
        "mean_normalized_mse": error_matrix[:, valid],
        "improvement_rate": (error_matrix[:, valid] < hold_errors[:, None] - 1e-12).astype(float),
    }.items():
        expected = values.mean(axis=1)
        expected[stop] = (np.sqrt(hold_errors[stop]) * length if name == "mean_rms_px"
                          else hold_errors[stop] if name == "mean_normalized_mse" else 0.0)
        exact_random[name] = expected
    return {"dataset": dataset, "selections": selections, "selected_errors": selected_errors,
            "metrics": metrics, "stop": stop, "oracle_errors": minimum,
            "hold_errors": hold_errors, "error_matrix": error_matrix,
            "exact_random": exact_random}


def grouped_mean_ci(values, group_ids, resamples=2000, seed=20261203):
    """按 clean 请求组重采样，保留一组内全部请求；随机种子维已先取期望。"""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    groups, inverse = np.unique(group_ids, return_inverse=True)
    if not len(groups) or len(values) != len(inverse):
        raise ValueError("bootstrap 输入为空或长度不一致")
    counts = np.bincount(inverse)
    sums = np.zeros((len(groups), values.shape[1]))
    np.add.at(sums, inverse, values)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=resamples)
    estimates = weights @ sums / (weights @ counts)[:, None]
    return values.mean(axis=0), np.percentile(estimates, [2.5, 97.5], axis=0)


def summarize(result, queries, mask, bootstrap_samples=2000):
    groups = queries["group_id"][mask]
    names = list(result["metrics"]["geometry"])
    summary = {"query_count": int(mask.sum()), "clean_group_count": len(np.unique(groups)),
               "stop_count": int(result["stop"][mask].sum()), "methods": {}}
    active = ~result["stop"][mask]
    for method in METHODS:
        metrics = result["metrics"][method]
        per_query = np.column_stack([metrics[name][:, mask].mean(axis=0) for name in names])
        means, intervals = grouped_mean_ci(per_query, groups, bootstrap_samples)
        item = {}
        for index, name in enumerate(names):
            seed_means = metrics[name][:, mask].mean(axis=1)
            item[name] = {"mean": float(means[index]), "ci95": intervals[:, index].tolist(),
                          "seed_mean_std": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0}
        active_indices = result["selections"][method][:, mask][:, active]
        success = result["dataset"]["bank"]["contact_success"]
        item["pushed_contact_success_rate"] = float(success[active_indices].mean()) if active.any() else None
        item["active_improvement_rate"] = float(metrics["improvement_rate"][:, mask][:, active].mean()) if active.any() else None
        item["pooled_rms_px"] = float(np.sqrt(item["mean_normalized_mse"]["mean"])
                                     * float(result["dataset"]["geometry"]["length_scale"]))
        summary["methods"][method] = item
    paired = {}
    for left, right in (("random", "geometry"), ("geometry", "lookup"), ("random", "lookup")):
        difference = (result["metrics"][left]["mean_rms_px"][:, mask].mean(axis=0)
                      - result["metrics"][right]["mean_rms_px"][:, mask].mean(axis=0))
        mean, interval = grouped_mean_ci(difference, groups, bootstrap_samples)
        paired[f"{left}_minus_{right}"] = {"mean_rms_reduction_px": float(mean[0]), "ci95": interval[:, 0].tolist()}
    summary["paired_comparisons"] = paired
    summary["exact_uniform_random_expectation"] = {
        name: float(values[mask].mean()) for name, values in result["exact_random"].items()}
    summary["no_candidate_improves_active_count"] = int(np.sum(
        np.all(np.nan_to_num(result["error_matrix"][mask], nan=np.inf)
               >= result["hold_errors"][mask, None] - 1e-12, axis=1) & active))
    summary["candidate_minimum_rms_px_mean_active"] = float(np.mean(
        np.sqrt(result["oracle_errors"][mask][active])
        * float(result["dataset"]["geometry"]["length_scale"]))) if active.any() else None
    return summary


def _regime_summary(result, queries, bootstrap_samples):
    masks = {"all_test": np.ones(len(queries["split"]), dtype=bool),
             "ordinary_requests": np.isin(queries["source"], ["response_neighborhood", "random_se2"]),
             "active_requests": ~result["stop"]}
    masks.update({str(source): queries["source"] == source for source in np.unique(queries["source"])})
    return {name: summarize(result, queries, mask, bootstrap_samples) for name, mask in masks.items() if mask.any()}


def _save_predictions(directory, result, queries):
    values = {"query_id": queries["query_id"], "source": queries["source"],
              "group_id": queries["group_id"], "stop_mask": result["stop"],
              "oracle_errors": result["oracle_errors"], "hold_errors": result["hold_errors"]}
    for method in METHODS:
        values[method + "_indices"] = result["selections"][method]
        values[method + "_errors"] = result["selected_errors"][method]
    np.savez_compressed(directory / "predictions.npz", **values)


def replay_selected_contacts(results, queries, output, count=8):
    """从实际方法选中的接触去重抽样；不按每个请求/seed 重复执行。"""
    if count == 0:
        return {"execution_count": 0, "status": "disabled"}
    from .flow_contact_bank import run_push, save_push
    output.mkdir(parents=True, exist_ok=False)
    pool = {}
    # 先覆盖加密新点，再覆盖原64点；每个范围尽量跨边段。
    for regime in reversed(list(results)):
        result = results[regime]
        for method in ("lookup", "geometry", "random"):
            for query_index, contact in enumerate(result["selections"][method][0]):
                contact = int(contact)
                if contact < 0:
                    continue
                key = ("added" if contact >= 64 else "original", contact)
                pool.setdefault(key, (regime, method, query_index))
    chosen = []
    capacities = {"added": count // 2, "original": count - count // 2} if "dense96" in results else {"original": count}
    for kind, needed in capacities.items():
        available = [key for key in pool if key[0] == kind]
        selected_edges = Counter()
        for _ in range(min(needed, len(available))):
            def rank(key):
                regime, _, _ = pool[key]
                edge = int(results[regime]["dataset"]["geometry"]["candidate_edge_id"][key[1]])
                return selected_edges[edge], key[1]
            key = min(available, key=rank)
            regime = pool[key][0]
            edge = int(results[regime]["dataset"]["geometry"]["candidate_edge_id"][key[1]])
            selected_edges[edge] += 1
            available.remove(key)
            chosen.append(key)
    records = []
    for number, key in enumerate(chosen, 1):
        regime, method, query_index = pool[key]
        result = results[regime]
        geometry = result["dataset"]["geometry"]
        candidate = key[1]
        recorder, rollout = run_push(geometry, candidate, geometry["initial_pose"])
        flow = rollout["flow_exec"]
        reference = queries["flow_target"][query_index]
        length = float(geometry["length_scale"])
        measured_error = float(np.mean(np.sum((flow - reference)**2, axis=1)) / length**2)
        stored_error = float(result["error_matrix"][query_index, candidate])
        difference = float(np.sqrt(np.mean(np.sum((flow - result["dataset"]["bank"]["flow_exec"][candidate])**2, axis=1))))
        expected_status = str(result["dataset"]["bank"]["status"][candidate])
        passed = bool(difference <= 1e-4 * length and abs(measured_error - stored_error) <= 1e-10
                      and rollout["numeric_valid"] and rollout["status"] == expected_status
                      and rollout["contact_success"] == bool(result["dataset"]["bank"]["contact_success"][candidate]))
        record = {"execution": number, "regime": regime, "method": method,
                  "query_id": str(queries["query_id"][query_index]), "candidate": candidate,
                  "status": rollout["status"], "expected_status": expected_status, "flow_difference_rms_px": difference,
                  "offline_error": stored_error, "replayed_error": measured_error,
                  "absolute_score_difference": abs(measured_error - stored_error), "passed": passed}
        save_push(recorder, rollout, output / f"{number:02d}-candidate-{candidate:02d}.npz",
                  {"role": "baseline_selected_contact_replay", **record})
        records.append(record)
    report = {"execution_count": len(records), "requested_count": count,
              "passed": all(record["passed"] for record in records), "records": records}
    write_json(output / "replay_report.json", report)
    if not report["passed"]:
        raise RuntimeError("实际重放与离线预测不一致，结果不可发布")
    return report


def _metric_cell(item, percentage=False):
    mean, interval = item["mean"], item["ci95"]
    scale, suffix, digits = (100, "%", 1) if percentage else (1, "", 3)
    return f"{mean*scale:.{digits}f}{suffix} [{interval[0]*scale:.{digits}f}, {interval[1]*scale:.{digits}f}]"


def write_report(output, report):
    seed_count = len(report["random_seeds"])
    stop_count = report["regimes"]["base64"]["all_test"]["stop_count"]
    lines = ["# 第一／第二组基线：clean 单步评测", "", "性质：项目实际测试结果。", "",
             "测试固定 T／固定物理、共同法向短推原语；使用已冻结的 400 个 clean 测试请求。",
             f"随机方法使用 {seed_count} 个固定 seed，每个请求每个 seed 只选一个接触；几何与检索不训练。",
             f"所有方法对输入 flow RMS≤0.5 px 的 {stop_count} 个请求共用停止规则，其余请求必须选点推动。", "",
             "表中误差是每请求材料点 RMS 误差（px）的平均；括号为按 clean 请求组 bootstrap 的 95% 区间。",
             "随机 seed 的均值波动另存 JSON；区间只表达请求组抽样不确定性，不能解释为跨物理泛化。", ""]
    for regime, subsets in report["regimes"].items():
        count = report["candidate_counts"][regime]
        lines += [f"## {count} 个共同候选", ""]
        for subset in ("all_test", "ordinary_requests"):
            summary = subsets[subset]
            label = "全部测试请求" if subset == "all_test" else "普通请求（响应邻域＋随机 SE(2)，不含诊断组）"
            lines += [f"{label}：{summary['query_count']} 条。", "",
                      "| 方法 | 平均 RMS 误差 px [95% CI] | 相对 hold 改善率 | 距库内最优的额外 RMS 误差 px |",
                      "|---|---:|---:|---:|"]
            for method in METHODS:
                item = summary["methods"][method]
                lines.append(f"| {METHOD_NAMES[method]} | {_metric_cell(item['mean_rms_px'])} | "
                             f"{_metric_cell(item['improvement_rate'], True)} | {item['mean_rms_regret_px']['mean']:.3f} |")
            lines += ["", f"非停止请求中没有任何候选改善的数量：{summary['no_candidate_improves_active_count']}。", ""]
            if subset == "all_test":
                rates = [summary["methods"][method]["pushed_contact_success_rate"] for method in METHODS]
                lines += ["首次接触成功率（仅统计实际选点推动，不含停止）："
                          + "、".join(f"{METHOD_NAMES[method]} {rate:.1%}" if rate is not None else f"{METHOD_NAMES[method]} 无推动"
                                      for method, rate in zip(METHODS, rates)) + "。", ""]
        lines += ["按请求来源分组：", "",
                  "| 来源 | 数量 | 随机 RMS px | 几何 RMS px | 检索 RMS px | 几何改善率 | 检索改善率 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for source in ("response_neighborhood", "random_se2", "near_zero", "out_of_range"):
            summary = subsets[source]
            items = summary["methods"]
            lines.append(f"| {source} | {summary['query_count']} | "
                         + " | ".join(f"{items[m]['mean_rms_px']['mean']:.3f}" for m in METHODS)
                         + f" | {items['geometry']['improvement_rate']['mean']:.1%} | "
                         + f"{items['lookup']['improvement_rate']['mean']:.1%} |")
        lines += ["", "近零请求共用停止，因此相对 hold 的严格改善率为 0，误差仍低于 0.5 px。", ""]
    if report["dense_comparison"]:
        comparison = report["dense_comparison"]
        lines += ["## 加密带来的变化", "",
                  "32 个新中点只按原响应变化及验证集排名敏感度选择；先冻结位置，再进行真实短推。",
                  f"全部测试请求的 lookup 平均 RMS 误差：{comparison['lookup_mean_rms_64_px']:.6f} → "
                  f"{comparison['lookup_mean_rms_96_px']:.6f} px；"
                  f"下降 {comparison['lookup_mean_rms_reduction_px']:.6f} px。",
                  f"非停止测试请求中，{comparison['strictly_better_query_count']} 条的最小误差有所降低；"
                  f"最小误差变差 {comparison['worse_query_count']} 条。", ""]
    replay = report["replays"]
    lines += ["## 实际重放与解释", "",
              f"新增 {replay['execution_count']} 次去重接触重放；"
              f"重放验收：{replay.get('passed', '未执行')}。",
              "检索在 clean／同候选／同评分下按定义达到有限库最优；它的零 regret 是实现检查，不能解释为连续物理最优。",
              "几何只最大化候选处期望位移沿内法向的分量，未建模全物体响应，也不调整固定推距；其误差可明显高于检索。",
              "推距固定导致许多目标本身不能精确匹配；即使库内最优也可能比 hold 差。", "",
              "本结果是局部固定初态的一步评测，不包含真实工具空移／换边、多步闭环、噪声、未见形状或物理。", "",
              "产物：", "", "- `evaluation.json`：完整指标、配对区间、seed 波动、输入哈希与限制。",
              "- `base64/predictions.npz` 和可选 `dense96/predictions.npz`：逐请求选择与误差。",
              "- [执行示例](baseline_examples.html)：灰色初态、橙色目标、绿色实际结果、红色接触点。",
              "- `replays/replay_report.json`：离线评分与真实执行核对。", ""]
    (output / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def write_examples(output, result, queries):
    geometry = result["dataset"]["geometry"]
    points = geometry["initial_points"]
    origin = points.mean(axis=0)
    gap = result["metrics"]["geometry"]["mean_rms_regret_px"][0]
    chosen = []
    for source in ("response_neighborhood", "random_se2", "out_of_range", "near_zero"):
        indices = np.flatnonzero(queries["source"] == source)
        ordering = indices[np.argsort(gap[indices])]
        chosen.extend([int(ordering[len(ordering)//2]), int(ordering[-1])])
    sections = []
    for index in chosen:
        cards = []
        for method in METHODS:
            candidate = int(result["selections"][method][0, index])
            executed = np.zeros_like(points) if candidate < 0 else result["dataset"]["bank"]["flow_exec"][candidate]
            current, target, actual = points-origin, points+queries["flow_target"][index]-origin, points+executed-origin
            joint = np.vstack([current, target, actual])
            lo, hi = joint.min(axis=0)-10, joint.max(axis=0)+10
            shapes = []
            for shape, fill, stroke in ((current, "#eceff1", "#85939e"), (target, "none", "#e47c25"),
                                        (actual, "none", "#17834b")):
                vertices = " ".join(f"{p[0]:.3f},{p[1]:.3f}" for p in shape)
                shapes.append(f'<polygon points="{vertices}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
            contact = '<p>停止</p>'
            if candidate >= 0:
                point = geometry["candidate_points"][candidate]-origin
                shapes.append(f'<circle cx="{point[0]}" cy="{point[1]}" r="2.5" fill="#c63737"/>')
                contact = f'<p>候选 {candidate}</p>'
            error = result["metrics"][method]["mean_rms_px"][0,index]
            cards.append(f'<article><b>{METHOD_NAMES[method]}</b><svg viewBox="{lo[0]} {lo[1]} {hi[0]-lo[0]} {hi[1]-lo[1]}">'
                         + "".join(shapes) + f'</svg>{contact}<p>RMS 误差 {error:.3f} px</p></article>')
        sections.append(f'<h2>{queries["query_id"][index]} · {queries["source"][index]}</h2><div class="row">'
                        + "".join(cards) + '</div>')
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>接触选择效果</title>'
            '<style>body{font:15px system-ui;color:#26384a;background:#f8fafc;margin:24px}'
            '.row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}article{background:white;'
            'border:1px solid #dae2eb;border-radius:9px;padding:14px}svg{width:100%;height:250px}'
            'h2{font-size:17px;margin-top:32px}p{line-height:1.6}</style><h1>64 候选：接触选择实际效果</h1>'
            '<p>每类取几何 regret 中位及最大的请求。灰色为初态、橙色为目标、绿色为真实响应、红点为接触。'
            '随机示例使用 seed=0；各面板独立适配视野。这些示例按预定诊断规则选取，完整表现见统计表。</p>'
            + "".join(sections) + '</html>')
    (output / "baseline_examples.html").write_text(html, encoding="utf-8")


def run_evaluation(bank_dir, query_dir, output, dense_bank=None, random_seed_count=30,
                   bootstrap_samples=2000, replay_count=8):
    bank_dir, query_dir, output = Path(bank_dir), Path(query_dir), Path(output)
    if random_seed_count < 2 or bootstrap_samples < 100 or replay_count < 0:
        raise ValueError("至少2个随机seed、100次bootstrap；replay_count应非负")
    if (output / "evaluation.json").exists():
        raise FileExistsError("评测输出已存在，请换新目录")
    all_queries = load_npz(query_dir / "references_clean.npz")
    indices = np.flatnonzero(all_queries["split"] == "test")
    if len(indices) != 400:
        raise ValueError("首版 clean 测试集应有400条，拒绝静默改变评测范围")
    queries = {name: value[indices] for name, value in all_queries.items()
               if np.ndim(value) >= 1 and len(value) == len(all_queries["split"])}
    if not np.array_equal(queries["flow_input"], queries["flow_target"]):
        raise ValueError("该入口只报告 clean 查询，输入与评分目标应一致")
    reference_manifest = json.loads((query_dir / "clean_query_report.json").read_text())
    for name, digest in reference_manifest["input_sha256"].items():
        if sha256(bank_dir / name) != digest:
            raise ValueError("响应库与冻结查询的来源哈希不一致")
    if sha256(query_dir / "references_clean.npz") != reference_manifest["query_sha256"]:
        raise ValueError("冻结查询哈希不一致")
    datasets = {"base64": load_bank(bank_dir)}
    if len(datasets["base64"]["valid"]) != 64:
        raise ValueError("首版共同候选应有64个")
    if dense_bank is not None:
        datasets["dense96"] = load_bank(dense_bank)
        if len(datasets["dense96"]["valid"]) != 96:
            raise ValueError("加密检查应是原64加32个新点")
        for field in ("candidate_points", "candidate_normals", "candidates_local", "candidate_edge_id"):
            np.testing.assert_array_equal(datasets["dense96"]["geometry"][field][:64], datasets["base64"]["geometry"][field])
        for field in ("flow_exec", "end_poses", "n_total", "contact_success"):
            np.testing.assert_array_equal(datasets["dense96"]["bank"][field][:64], datasets["base64"]["bank"][field])
        np.testing.assert_array_equal(datasets["dense96"]["geometry"]["initial_points"], datasets["base64"]["geometry"]["initial_points"])
    results = {name: evaluate_bank(dataset, queries, random_seed_count) for name, dataset in datasets.items()}
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, result in results.items():
        destination = output / name
        destination.mkdir(exist_ok=True)
        _save_predictions(destination, result, queries)
        summaries[name] = _regime_summary(result, queries, bootstrap_samples)
    comparison = None
    if "dense96" in results:
        base, dense = results["base64"], results["dense96"]
        old, new = base["oracle_errors"], dense["oracle_errors"]
        if np.any(new > old + 1e-12):
            raise ValueError("包含原库的加密库最小误差变差")
        old_rms, new_rms = base["metrics"]["lookup"]["mean_rms_px"][0], dense["metrics"]["lookup"]["mean_rms_px"][0]
        mean, interval = grouped_mean_ci(old_rms-new_rms, queries["group_id"], bootstrap_samples)
        comparison = {"lookup_mean_rms_64_px": float(old_rms.mean()),
                      "lookup_mean_rms_96_px": float(new_rms.mean()),
                      "lookup_mean_rms_reduction_px": float(mean[0]), "reduction_ci95": interval[:,0].tolist(),
                      "strictly_better_query_count": int(np.sum(new < old-1e-12)),
                      "worse_query_count": int(np.sum(new > old+1e-12)),
                      "new_point_selected_count": int(np.sum(dense["selections"]["lookup"][0] >= 64))}
    replays = replay_selected_contacts(results, queries, output / "replays", replay_count)
    input_files = [query_dir/"references_clean.npz", query_dir/"clean_query_report.json"]
    for dataset in datasets.values():
        input_files += [dataset["directory"]/name for name in ("geometry.npz", "response_bank.npz")]
    report = {"version": EVALUATION_VERSION, "status": "evaluated_clean_test_set", "split": "test",
              "test_query_count": len(indices), "query_source_counts": dict(Counter(queries["source"].tolist())),
              "random_seeds": list(range(random_seed_count)), "bootstrap_samples": bootstrap_samples,
              "bootstrap_seed": 20261203,
              "ci_semantics": "按clean请求group整体重采样；随机每请求先对seed取平均；seed均值波动单列",
              "stop_threshold_input_rms_px": .5,
              "candidate_counts": {name: len(dataset["valid"]) for name,dataset in datasets.items()},
              "valid_candidate_counts": {name: int(dataset["valid"].sum()) for name,dataset in datasets.items()},
              "regimes": summaries, "dense_comparison": comparison, "replays": replays,
              "input_sha256": {str(path.resolve()): sha256(path) for path in input_files},
              "source_sha256": {name: sha256(Path(__file__).parent / name) for name in (
                  "flow_contact_baselines.py", "flow_contact_evaluate.py", "flow_contact_bank.py")},
              "limitations": ["同一个固定物理响应库下的局部一步选点；不包含多步闭环或真实工具空移",
                              "检索是有限候选库最优参照，不是连续最优或学习方法",
                              "全部请求的误差受来源比例和固定推距可实现性影响，需同时看分组结果",
                              "加密候选用validation预先选择；测试只用于冻结后的比较"]}
    write_json(output / "evaluation.json", report)
    write_report(output, report)
    write_examples(output, results["base64"], queries)
    for name in ("flow_contact_baselines.py", "flow_contact_evaluate.py"):
        (output / (Path(name).stem + "_at_evaluation.py")).write_bytes((Path(__file__).parent / name).read_bytes())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--query-dir", type=Path, required=True)
    parser.add_argument("--dense-bank", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-seeds", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--replay-count", type=int, default=8)
    args = parser.parse_args()
    report = run_evaluation(args.bank_dir, args.query_dir, args.output, args.dense_bank,
                            args.random_seeds, args.bootstrap_samples, args.replay_count)
    for regime, subsets in report["regimes"].items():
        print(regime, json.dumps({name: {"mean_rms_px": item["mean_rms_px"]["mean"],
                                         "improvement_rate": item["improvement_rate"]["mean"]}
                                 for name,item in subsets["all_test"]["methods"].items()}, ensure_ascii=False))
    print(f"结果：{args.output.resolve()}")


if __name__ == "__main__":
    main()
