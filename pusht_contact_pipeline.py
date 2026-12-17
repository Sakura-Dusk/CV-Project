"""Select the active PushT contact backend and shared execution options."""

from pathlib import Path

from pusht_adapter import DryRunFlowBackend, PlanarFlowGeometryBackend, PushTAdapter

ROOT = Path(__file__).resolve().parent
DEFAULT_BANK = ROOT / "data/flow_contact/pilot_t_v1"
DEFAULT_MULTISCALE_BANK = ROOT / "data/flow_contact/pilot_t_multiscale_v1"
BACKENDS = ("lookup", "lookup-multiscale", "geometry", "dry-run")


def make_adapter(name, point_count=64, bank_dir=DEFAULT_BANK):
    if name == "lookup-multiscale":
        from pusht_multiscale_backend import MultiscaleLookupAdapter

        directory = (
            DEFAULT_MULTISCALE_BANK
            if Path(bank_dir).resolve() == DEFAULT_BANK.resolve()
            else bank_dir
        )
        return MultiscaleLookupAdapter(directory, point_count=point_count)
    if name == "lookup":
        from pusht_lookup_backend import LookupAdapter

        return LookupAdapter(bank_dir, point_count=point_count)
    if name == "geometry":
        return PushTAdapter(PlanarFlowGeometryBackend(), point_count=point_count)
    if name == "dry-run":
        return PushTAdapter(DryRunFlowBackend(), point_count=point_count)
    raise ValueError(f"未知接触后端：{name}")


def executor_options(name, *, stop_on_success=True):
    """Return the fixed primitive settings used by response-library backends."""
    return {
        "allowed_push_distances": (2.0, 5.0, 10.0, 20.0)
        if name == "lookup-multiscale"
        else (20.0,),
        "stop_on_success": stop_on_success,
        "success_check_substeps": 3,
    }


def configure_environment(env, adapter, name):
    """Apply the no-wall environment contract used by lookup backends."""
    if name in ("lookup", "lookup-multiscale"):
        from pusht_lookup_executor import remove_walls

        remove_walls(env)
        adapter.validate_environment(env)
