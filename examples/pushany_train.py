"""Minimal supervised baseline: masked contact-score regression, no test-set tuning."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pushany import ContactDataset


class ContactNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, points, normals, flow):
        local = self.local(torch.cat([points, normals, flow], dim=-1))
        global_feature = local.max(dim=1, keepdim=True).values.expand_as(local)
        return self.head(torch.cat([local, global_feature], dim=-1)).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(2)
    train = ContactDataset(args.data, "train")
    validation = ContactDataset(args.data, "validation", verify=False)
    model = ContactNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(args.epochs):
        metrics = {}
        for name, dataset in (("train", train), ("validation", validation)):
            model.train(name == "train")
            error_sum, count = 0., 0
            for batch in DataLoader(dataset, batch_size=args.batch_size, shuffle=name == "train"):
                with torch.set_grad_enabled(name == "train"):
                    prediction = model(batch["points_local"], batch["normals_local"], batch["flow_ref"])
                    mask = batch["label_mask"]
                    errors = (prediction - batch["contact_score"]).square()[mask]
                    if not errors.numel():
                        continue
                    loss = errors.mean()
                    if name == "train":
                        optimizer.zero_grad(); loss.backward(); optimizer.step()
                error_sum += errors.sum().item(); count += errors.numel()
            metrics[name + "_masked_mse"] = error_sum / count if count else None
        history.append(dict(epoch=epoch + 1, **metrics))
        print(json.dumps(history[-1]), flush=True)
    args.output.mkdir(parents=True)
    torch.save(dict(model_state=model.state_dict(), seed=args.seed, input_features="points/normals/flow",
                    dataset_version=train.release["dataset_version"]), args.output / "model.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
