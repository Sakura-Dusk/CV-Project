"""Evaluate the example network through the same API as random/geometry policies."""
import argparse
import json
from pathlib import Path

import torch
from pushany import ContactDataset
from pushany.evaluate import evaluate
from pushany_train import ContactNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = ContactNet()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state"])
    model.eval()
    def policy(obs):
        with torch.no_grad():
            inputs = [torch.from_numpy(obs[key])[None] for key in ("points_local", "normals_local", "flow_ref")]
            return model(*inputs)[0].numpy()
    report = evaluate(ContactDataset(args.data, args.split), policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["shape_macro"], indent=2))


if __name__ == "__main__":
    main()
