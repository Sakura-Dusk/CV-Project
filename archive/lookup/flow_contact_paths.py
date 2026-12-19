"""迁移 checkout 时解析采集 provenance；保留原始记录，仅接受相同 SHA256 的文件。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping


def resolve_base_bank_directory(recorded: str | Path, multiscale_directory: str | Path) -> Path:
    """优先当前 checkout 的原库；所有候选的内容须由调用方完整验证。"""
    directory = Path(multiscale_directory).expanduser().resolve()
    recorded_path = Path(recorded).expanduser()
    candidate = recorded_path if recorded_path.is_absolute() else directory / recorded_path
    sibling = directory.parent / recorded_path.name
    if recorded_path.is_absolute() and sibling.is_dir():
        return sibling.resolve()
    if candidate.is_dir():
        return candidate.resolve()
    if recorded_path.name not in ("", ".", "..") and sibling.is_dir():
        return sibling.resolve()
    raise FileNotFoundError(f"Cannot locate original response bank recorded as {recorded}")


def _layout_roots(bank_directory: Path) -> tuple[Path, Path]:
    """支持标准 repo/data/flow_contact/bank 布局及临时测试的同级库。"""
    for parent in bank_directory.parents:
        if parent.name == "flow_contact" and parent.parent.name == "data":
            return parent.parent.parent, parent
    return bank_directory.parent, bank_directory.parent


def _provenance_candidates(recorded: str | Path, bank_directory: Path):
    path = Path(recorded).expanduser()
    repository, data_root = _layout_roots(bank_directory)
    # 当前 checkout 的相同内容优先，避免 cold clone 仍依赖旧机器目录。
    if not path.is_absolute():
        yield bank_directory / path
        yield repository / path
    parts = path.parts
    # 数据文件的稳定后缀不依赖原 checkout 的目录名或 home。
    for index in range(len(parts) - 1):
        if parts[index:index + 2] == ("data", "flow_contact"):
            yield repository.joinpath(*parts[index:])
    # 历史环境以归档源码为准，优先于当前 checkout 中恰好相同的虚拟环境文件。
    if path.name == "pusht.py" and "gym_pusht" in parts:
        for candidate in sorted((data_root / "source").glob("gym_pusht_*.py")):
            yield candidate
    for index, part in enumerate(parts):
        if part == repository.name and index + 1 < len(parts):
            yield repository.joinpath(*parts[index + 1:])
    # 仓库根目录下的源码可保留 postprocessing 时的版本。
    yield repository / path.name
    # 旧清单中的采集脚本原位于仓库根目录，迁移后仍须匹配原始 SHA256。
    yield repository / "archive/lookup" / path.name
    yield bank_directory / "source" / path.name
    # 初次采集和后处理的源码可能不同，必须依照预期 hash 选择快照。
    snapshot = f"{path.stem}_at_collection{path.suffix}"
    yield bank_directory / "source" / snapshot
    for candidate in sorted(data_root.glob(f"*/source/{snapshot}")):
        yield candidate
    # 本地归档无法匹配时仍允许读取原采集位置，但必须满足相同 hash。
    if path.is_absolute():
        yield path


def resolve_provenance_path(recorded: str | Path, bank_directory: str | Path,
                            expected_sha256: str | None = None) -> Path:
    """定位历史来源的相同内容；传入 hash 时绝不以同名文件替代不同内容。"""
    directory = Path(bank_directory).expanduser().resolve()
    seen = set()
    for candidate in _provenance_candidates(recorded, directory):
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file() and (expected_sha256 is None or
                                   hashlib.sha256(candidate.read_bytes()).hexdigest() == expected_sha256):
            return candidate
    qualifier = " with the recorded SHA256" if expected_sha256 is not None else ""
    raise ValueError(f"Cannot resolve provenance input{qualifier}: {recorded}")


def verify_provenance_inputs(manifest: Mapping, bank_directory: str | Path) -> dict[str, Path]:
    """返回原始记录路径到已验证本地文件的映射，不改写 manifest。"""
    return {recorded: resolve_provenance_path(recorded, bank_directory, expected)
            for recorded, expected in manifest.get("source_input_sha256", {}).items()}
