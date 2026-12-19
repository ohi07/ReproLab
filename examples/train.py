"""CPU smoke experiment with a small generated binary classification task."""

import argparse
from pathlib import Path

import torch

from reprolab import Tracker

parser = argparse.ArgumentParser()
parser.add_argument("--id", help="Run ID, either planned or previously interrupted")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pause", type=int, help="Stop after this epoch")
parser.add_argument(
    "--recover", action="store_true", help="Take over a stale running session"
)
args = parser.parse_args()
torch.set_num_threads(1)
data = Path(".reprolab/toy.csv")
data.parent.mkdir(exist_ok=True)
if not data.exists():
    g = torch.Generator().manual_seed(137)
    x = torch.randn(512, 2, generator=g)
    data.write_text(
        "".join(f"{a},{b},{int(a + b > 0)}\n" for a, b in x.tolist()), encoding="utf8"
    )
with Tracker() as lab:
    rid = args.id or lab.plan("CPU smoke test", "Linear + dropout", args.seed, 12)
    print("Run", rid, flush=True)
    resume = lab.info(rid)["status"] != "pending"
    with lab.train(
        rid,
        data,
        {"lr": 0.08, "optimizer": "Adam", "dropout": 0.1},
        resume=resume,
        recover=args.recover,
    ) as run:
        arr = torch.tensor(
            [
                list(map(float, line.split(",")))
                for line in data.read_text().splitlines()
            ]
        )
        x, y = arr[:, :2], arr[:, 2].long()
        model = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(2, 2))
        opt = torch.optim.Adam(model.parameters(), lr=0.08)
        run.restore(model, opt)
        for epoch in range(run.epoch + 1, run.epochs + 1):
            model.train()
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[:384]), y[:384])
            loss.backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                pred = model(x[384:]).argmax(1)
                truth = y[384:]
                accuracy = (pred == truth).float().mean().item()
                f1 = (
                    2 * (pred * truth).sum() / (pred.sum() + truth.sum()).clamp(min=1)
                ).item()
            run.log(epoch, loss=loss.item(), accuracy=accuracy, f1=f1)
            run.save(model, opt)
            print(f"Epoch {epoch} | accuracy {accuracy:.3f} | F1 {f1:.3f}")
            if args.pause == epoch:
                break
