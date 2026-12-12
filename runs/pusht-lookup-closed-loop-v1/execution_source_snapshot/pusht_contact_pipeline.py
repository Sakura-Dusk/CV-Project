"""在原 PushT 演示中选择接触后端；检索与投影 RHP 共用固定原语。"""

from pathlib import Path

from pusht_rhp_adapter import (
    DryRunRHPBackend, PlanarFlowGeometryBackend, RHP2DAdapter, load_official_rhp,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_BANK = ROOT / "data/flow_contact/pilot_t_v1"
DEFAULT_RHP = ROOT / "third_party/Receding-Horizon-Pushing"
BANK_BACKENDS = ("lookup", "rhp-contact")


def make_adapter(name, point_count=64, bank_dir=DEFAULT_BANK, rhp_root=DEFAULT_RHP):
    if name == "lookup":
        from pusht_lookup_backend import LookupRHPAdapter
        return LookupRHPAdapter(bank_dir, point_count=point_count)
    if name in ("rhp", "rhp-contact"):
        import torch
        torch.set_num_threads(1)
        predictor = load_official_rhp(rhp_root)
        if name == "rhp-contact":
            from pusht_lookup_backend import RHPProjectedAdapter
            return RHPProjectedAdapter(predictor, bank_dir, point_count=point_count)
    elif name == "geometry":
        predictor = PlanarFlowGeometryBackend()
    elif name == "dry-run":
        predictor = DryRunRHPBackend()
    else:
        raise ValueError(f"未知接触后端：{name}")
    return RHP2DAdapter(predictor, point_count=point_count)


def configure_environment(env, adapter, name):
    """reset 后调用；不能仅去墙而保留不匹配的物理属性。"""
    if name in BANK_BACKENDS:
        from pusht_lookup_executor import remove_walls
        remove_walls(env)
        adapter.validate_environment(env)

