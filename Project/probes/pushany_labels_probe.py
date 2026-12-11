"""为 Step 5 的四个真实响应库生成 Step 6 查询、峰值标签和训练输入。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pushany_labels import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=Path, default=ROOT / "runs/pushany-bank-step5-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pushany-labels-step6-v1")
    parser.add_argument("--shapes", nargs="+", choices=["ring", "c-shape", "star", "arrow"],
                        default=["ring", "c-shape", "star", "arrow"])
    args = parser.parse_args()
    reports = {}
    for name in args.shapes:
        reports[name] = build_dataset(args.banks / name, args.output / name,
                                      progress=lambda value: print(f"{name}: {value}", flush=True))
    report_name = "probe-report.json" if len(reports) == 4 else "probe-" + "-".join(args.shapes) + ".json"
    (args.output / report_name).write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
