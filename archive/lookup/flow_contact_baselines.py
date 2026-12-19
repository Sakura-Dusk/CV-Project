"""共同候选上的随机、几何与响应库检索选择；不读取预计算教师标签。"""

from __future__ import annotations

import numpy as np

from .flow_contact_queries import score_flows


def _boolean_mask(values, size, name="valid_mask", require_nonempty=False):
    values = np.asarray(values)
    if values.shape != (size,):
        raise ValueError(f"{name} 必须为 [{size}]")
    if (values.dtype.kind not in "biuf" or not np.isfinite(values).all()
            or not np.all((values == 0) | (values == 1))):
        raise ValueError(f"{name} 必须为 bool 或 0/1 掩码")
    mask = values.astype(bool, copy=False)
    if require_nonempty and not mask.any():
        raise ValueError("共同候选中至少需要一个有效接触")
    return mask


def _points(values, name):
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 2 or values.shape[1] != 2 or len(values) == 0
            or not np.isfinite(values).all()):
        raise ValueError(f"{name} 必须为非空、有限的二维点数组 [M,2]")
    return values


def _input_flow(values):
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 3 or values.shape[-1] != 2 or values.shape[1] == 0
            or not np.isfinite(values).all()):
        raise ValueError("flow_input 必须为有限的 [Q,N,2]，且 N>0")
    return values


def random_contacts(valid_mask, query_count: int, seed: int):
    """每个查询从有效候选均匀抽一次；不执行试推或 best-of 筛选。"""
    mask_values = np.asarray(valid_mask)
    if mask_values.ndim != 1:
        raise ValueError("valid_mask 必须为 [K]")
    valid = _boolean_mask(mask_values, len(mask_values), require_nonempty=True)
    if (isinstance(query_count, (bool, np.bool_))
            or not isinstance(query_count, (int, np.integer)) or query_count < 0):
        raise ValueError("query_count 必须为非负整数")
    rng = np.random.default_rng(seed)
    return rng.choice(np.flatnonzero(valid), size=int(query_count), replace=True)


def candidate_reference_flow(initial_points, candidate_points, translation, rotation):
    """在候选位置计算刚体请求，旋转中心固定为初始材料点均值。"""
    points = _points(initial_points, "initial_points")
    candidates = _points(candidate_points, "candidate_points")
    translation = np.asarray(translation, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if translation.ndim != 2 or translation.shape[1] != 2:
        raise ValueError("translation 必须为 [Q,2]")
    if (rotation.shape != (len(translation),) or not np.isfinite(translation).all()
            or not np.isfinite(rotation).all()):
        raise ValueError("rotation 必须为有限的 [Q]，translation 必须有限")
    centered = candidates - points.mean(axis=0)
    cosine, sine = np.cos(rotation)[:, None], np.sin(rotation)[:, None]
    flow = np.empty((len(rotation), len(candidates), 2), dtype=np.float64)
    flow[:, :, 0] = ((cosine - 1) * centered[:, 0]
                     - sine * centered[:, 1] + translation[:, 0, None])
    flow[:, :, 1] = (sine * centered[:, 0]
                     + (cosine - 1) * centered[:, 1] + translation[:, 1, None])
    return flow


def geometry_contacts(candidate_flow, candidate_normals, valid_mask):
    """最大化 -f·n；单位外法向由调用者提供，flow 向量不归一化。"""
    flow = np.asarray(candidate_flow, dtype=np.float64)
    normals = np.asarray(candidate_normals, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError("candidate_flow 必须为 [Q,K,2]")
    candidate_count = flow.shape[1]
    valid = _boolean_mask(valid_mask, candidate_count, require_nonempty=True)
    if normals.shape != (candidate_count, 2):
        raise ValueError("candidate_normals 必须为 [K,2]")
    if (not np.isfinite(flow[:, valid]).all()
            or not np.isfinite(normals[valid]).all()
            or np.any(np.linalg.norm(normals[valid], axis=1) == 0)):
        raise ValueError("有效候选的 flow、非零外法向必须有限")
    indices = np.flatnonzero(valid)
    scores = -np.einsum("qkd,kd->qk", flow[:, valid], normals[valid])
    if not np.isfinite(scores).all():
        raise ValueError("几何分数出现非有限值")
    # flatnonzero 保持原索引升序；argmax 在打平时取最小合法索引。
    return indices[np.argmax(scores, axis=1)]


def lookup_contacts(flow_input, flow_exec, length_scale, valid_mask):
    """重新比较输入请求与物理响应，选择误差最小的合法候选。"""
    flow = _input_flow(flow_input)
    responses = np.asarray(flow_exec, dtype=np.float64)
    if responses.ndim != 3 or responses.shape[1:] != flow.shape[1:]:
        raise ValueError("flow_exec 必须为与输入材料点对应的 [K,N,2]")
    valid = _boolean_mask(valid_mask, len(responses), require_nonempty=True)
    errors = score_flows(flow, responses, length_scale, valid_mask=valid)
    indices = np.flatnonzero(valid)
    if not np.isfinite(errors[:, valid]).all():
        raise ValueError("有效候选的检索误差出现非有限值")
    return indices[np.argmin(errors[:, valid], axis=1)]


def shared_stop_mask(flow_input, threshold_px=0.5):
    """只根据可见输入的材料点 RMS 位移触发共同停止规则。"""
    flow = _input_flow(flow_input)
    threshold = np.asarray(threshold_px, dtype=np.float64)
    if threshold.ndim != 0 or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold_px 必须为有限的非负标量")
    rms = np.sqrt(np.mean(np.sum(flow**2, axis=2), axis=1))
    return rms <= float(threshold)


def apply_stop(indices, stop):
    """返回选择索引副本，统一以 -1 表示按输入规则停止。"""
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < -1):
        raise ValueError("indices 必须为一维整数索引，且不小于 -1")
    stop = _boolean_mask(stop, len(indices), name="stop")
    result = indices.astype(np.int64, copy=True)
    result[stop] = -1
    return result
