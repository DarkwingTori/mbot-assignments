"""Train the perception network on simulated scans.

    python3 -m ml_navigation.perception.train

Scenes are split by seed, so no scene in the validation or test sets was seen
in training. Every training sample gets its own random noise level, so the
model sees everything from a clean Lidar to a very bad one. Writes
results/perception_model.npz and results/perception_training.json.
"""

import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import torch
from torch import nn

from ml_navigation.perception import data as D
from ml_navigation.perception.model import PerceptionNet, forward_numpy, save_numpy

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
TRAIN_SEEDS = range(20000, 23000)       # 3000 scenes
VAL_SEEDS = range(30000, 30300)
TEST_SEEDS = range(40000, 40400)
POSES = 20
TRAIN_SIGMA = (0.0, 0.08)               # Per-sample noise ranges.
TRAIN_DROPOUT = (0.0, 0.30)


def _build_chunk(args):
    seeds, poses, rng_seed, n_range = args
    return D.build(seeds, poses, rng_seed, n_range)


def build_parallel(seeds, poses=POSES, rng_seed=0, n_range=(2, 6)):
    """D.build() split over all CPU cores."""
    seeds = list(seeds)
    n = 8
    chunks = [(seeds[i::n], poses, rng_seed + i, n_range) for i in range(n)]
    with get_context("fork").Pool(n) as pool:
        parts = pool.map(_build_chunk, chunks)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def to_tensors(X, d):
    return (torch.from_numpy(X),
            {"path": torch.from_numpy(d["path_dist"] / D.RANGE_CAP),
             "nearest": torch.from_numpy(d["nearest_dist"] / D.RANGE_CAP),
             "direction": torch.from_numpy(np.stack([d["nearest_sin"],
                                                     d["nearest_cos"]], 1)),
             "has_nearest": torch.from_numpy(d["has_nearest"]),
             "gap": torch.from_numpy(d["gap"])})


def loss_fn(out, tgt):
    huber = nn.functional.smooth_l1_loss
    l_path = huber(out["path"], tgt["path"], beta=0.05)
    l_near = huber(out["nearest"], tgt["nearest"], beta=0.05)
    has = tgt["has_nearest"]
    l_dir = (((out["direction"] - tgt["direction"]) ** 2).sum(1) * has).sum() \
        / has.sum().clamp(min=1)
    l_gap = nn.functional.cross_entropy(out["gap"], tgt["gap"])
    return 4 * l_path + 2 * l_near + l_dir + 0.5 * l_gap, \
        dict(path=l_path.item(), nearest=l_near.item(), dir=l_dir.item(),
             gap=l_gap.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    print("building data ...")
    train = build_parallel(TRAIN_SEEDS, rng_seed=1)
    val = build_parallel(VAL_SEEDS, rng_seed=2)
    print(f"  {len(train['clean'])} train / {len(val['clean'])} val samples "
          f"in {time.time() - t0:.0f} s")

    def noisy(d, seed):
        r = np.random.default_rng(seed)
        n = len(d["clean"])
        return D.noisy_inputs(d, r, r.uniform(*TRAIN_SIGMA, n),
                              r.uniform(*TRAIN_DROPOUT, n))[0]

    X_val, y_val = to_tensors(noisy(val, 99), val)
    model = PerceptionNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * (len(train["clean"]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)

    history = []
    for epoch in range(args.epochs):
        # Fresh noise every epoch: the same scene is seen with a new noise draw.
        X_np = noisy(train, 1000 + epoch)
        X, y = to_tensors(X_np, train)
        perm = torch.randperm(len(X))
        model.train()
        total = 0.0
        for i in range(0, len(X) - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            loss, _ = loss_fn(model(X[idx]), {k: v[idx] for k, v in y.items()})
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val_loss, parts = loss_fn(model(X_val), y_val)
        history.append({"epoch": epoch + 1,
                        "train_loss": total / (len(X) // args.batch),
                        "val_loss": val_loss.item(), **parts})
        print(f"epoch {epoch + 1:2d}  train {history[-1]['train_loss']:.4f}  "
              f"val {val_loss.item():.4f}  "
              f"(path {parts['path']:.4f} nearest {parts['nearest']:.4f} "
              f"dir {parts['dir']:.3f} gap {parts['gap']:.3f})")

    os.makedirs(RESULTS, exist_ok=True)
    save_numpy(model, os.path.join(RESULTS, "perception_model.npz"))
    # The numpy copy must give the same answers as the PyTorch model.
    w = np.load(os.path.join(RESULTS, "perception_model.npz"))
    with torch.no_grad():
        ref = model(X_val[:64])
    got = forward_numpy(w, X_val[:64].numpy())
    max_diff = float(max(np.abs(ref["path"].numpy() - got["path"]).max(),
                         np.abs(ref["gap"].numpy() - got["gap"]).max()))
    print(f"numpy vs torch max difference: {max_diff:.2e}")
    with open(os.path.join(RESULTS, "perception_training.json"), "w") as f:
        json.dump({"history": history, "numpy_torch_max_diff": max_diff,
                   "n_train": int(len(train["clean"])),
                   "n_val": int(len(val["clean"])),
                   "n_params": sum(p.numel() for p in model.parameters())},
                  f, indent=2)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}; "
          f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
