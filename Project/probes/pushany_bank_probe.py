"""Step 5 验收：圆环全 256 点，C 形／星形／箭头各 16 点，均带 hold 与 QC。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from flow_contact_pushany_geometry import asset_from_vertex_json, save_shape_asset
from flow_contact_pushany_import import import_shape, save_imported_shape
from pushany_bank import collect_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pushany-bank-step5-v1")
    parser.add_argument("--shapes", nargs="+", choices=["ring", "c-shape", "star", "arrow"],
                        default=["ring", "c-shape", "star", "arrow"])
    args = parser.parse_args()
    reports = {}
    for name, extension in (("ring", "svg"), ("c-shape", "json"), ("star", "json"), ("arrow", "json")):
        if name not in args.shapes:
            continue
        source = ROOT / f"examples/pushany_inputs/{name}.{extension}"
        asset_dir = args.output / "assets" / name
        if not asset_dir.exists():
            if extension == "svg":
                save_imported_shape(import_shape(source), asset_dir)
            else:
                save_shape_asset(asset_from_vertex_json(source), asset_dir, source_file=source,
                                 source_metadata={"input_file": str(source)})
        candidates = None if name == "ring" else [*range(0, 225, 16), 255]
        reports[name] = collect_bank(asset_dir, args.output / name, candidate_ids=candidates,
                                     progress=lambda line: print(f"{name}: {line}", flush=True))
    (args.output / ("probe-report.json" if len(reports) == 4 else "probe-partial-report.json")).write_text(
        json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
