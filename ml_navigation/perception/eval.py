"""Evaluate the learned perception against the hand-written rules.

    python3 -m ml_navigation.perception.eval

Two tests, both on scenes never used for training:
  1. Open loop: on scans at several noise levels, how close is each method to
     the answer from the CLEAN scan (the rules run on the noisy scan; the
     model sees the same noisy scan).
  2. Closed loop: drive the full bug navigation with each perception on 100
     random scenes per noise level and compare success, collisions and time.

Writes results/perception_eval.json.
"""

import json
import math
import os
from multiprocessing import get_context

import numpy as np

from ml_navigation.controllers.bug_nav import BugParams
from ml_navigation.perception import data as D
from ml_navigation.perception.learned import LearnedPerception
from ml_navigation.perception.model import forward_numpy
from ml_navigation.perception.train import TEST_SEEDS, build_parallel
from ml_navigation.sim.episodes import run_bug
from ml_navigation.sim.scenarios import bug_scenario
from ml_navigation.sim.world import wrap_to_pi

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
WEIGHTS = os.path.join(RESULTS, "perception_model.npz")
NOISE_LEVELS = [("clean", 0.0, 0.0), ("normal", 0.01, 0.03),
                ("noisy", 0.03, 0.10), ("very noisy", 0.06, 0.25)]
BLOCKED = 0.45          # The controller's BLOCKED_DIST.
CLOSED_LOOP_SEEDS = list(range(7000, 7100))


def _score(pred_path, pred_near, pred_dir, pred_gap, truth):
    """Metrics of one method against the clean-scan answers."""
    blocked_t = truth["path_dist"] < BLOCKED
    blocked_p = pred_path < BLOCKED
    tp = float(np.sum(blocked_t & blocked_p))
    fp = float(np.sum(~blocked_t & blocked_p))
    fn = float(np.sum(blocked_t & ~blocked_p))
    has = truth["has_nearest"] > 0
    ang_err = np.degrees(np.abs(wrap_to_pi(pred_dir - np.arctan2(
        truth["nearest_sin"], truth["nearest_cos"]))))
    gap_ok = np.abs(pred_gap - truth["gap"]) <= 1
    gap_ok |= (pred_gap == D.GAP_NONE) & (truth["gap"] == D.GAP_NONE)
    return {
        "path_dist_mae_m": float(np.mean(np.abs(pred_path - truth["path_dist"]))),
        "blocked_f1": 2 * tp / max(2 * tp + fp + fn, 1.0),
        "blocked_accuracy": float(np.mean(blocked_t == blocked_p)),
        "nearest_dist_mae_m": float(np.mean(np.abs(pred_near - truth["nearest_dist"]))),
        "nearest_bearing_error_deg_median": float(np.median(ang_err[has])),
        "gap_accuracy": float(np.mean(gap_ok)),
    }


def open_loop(test):
    w = dict(np.load(WEIGHTS))
    report = {}
    for name, sigma, dropout in NOISE_LEVELS:
        rng = np.random.default_rng(123)
        X, noisy = D.noisy_inputs(test, rng, sigma, dropout)
        # Hand-written rules on the noisy scan.
        rules = [D.rule_outputs(noisy[i].astype(float), test["goal_angle"][i])
                 for i in range(len(noisy))]
        r_path = np.array([o["path_dist"] for o in rules])
        r_near = np.array([o["nearest_dist"] for o in rules])
        r_dir = np.array([0.0 if o["nearest_dir"] is None else o["nearest_dir"]
                          for o in rules])
        r_gap = np.array([o["gap"] for o in rules])
        out = forward_numpy(w, X)
        m_dir = np.arctan2(out["direction"][:, 0], out["direction"][:, 1])
        report[name] = {
            "rules": _score(r_path, r_near, r_dir, r_gap, test),
            "learned": _score(np.clip(out["path"] * D.RANGE_CAP, 0, D.RANGE_CAP),
                              np.clip(out["nearest"] * D.RANGE_CAP, 0, D.RANGE_CAP),
                              m_dir, out["gap"].argmax(1), test),
            "n": int(len(test["clean"])),
        }
    return report


def _closed_job(args):
    seed, sigma, dropout, use_model = args
    world, goal = bug_scenario(seed)
    params = BugParams()
    perception = LearnedPerception(WEIGHTS) if use_model else None
    return run_bug(world, goal, params, perception, seed=seed, sigma=sigma,
                   dropout=dropout)


def closed_loop():
    report = {}
    with get_context("fork").Pool() as pool:
        for name, sigma, dropout in NOISE_LEVELS:
            report[name] = {}
            for label, use in (("rules", False), ("learned", True)):
                runs = pool.map(_closed_job, [(s, sigma, dropout, use)
                                              for s in CLOSED_LOOP_SEEDS],
                                chunksize=2)
                ok = [r for r in runs if r["success"]]
                report[name][label] = {
                    "success_rate": len(ok) / len(runs),
                    "collision_rate": float(np.mean([r["collided"] for r in runs])),
                    "mean_time_s": float(np.mean([r["time"] for r in ok])) if ok else None,
                    "mean_path_m": float(np.mean([r["path_length"] for r in ok])) if ok else None,
                    "mean_min_clearance_m": float(np.mean([r["min_clear"] for r in ok])) if ok else None,
                    "n": len(runs),
                }
    return report


def main():
    print("building test set ...")
    test = build_parallel(TEST_SEEDS, rng_seed=3)
    print(f"  {len(test['clean'])} test samples from {len(TEST_SEEDS)} unseen scenes")
    report = {"open_loop": open_loop(test)}
    for name, r in report["open_loop"].items():
        print(f"[open loop, {name}]")
        for k in r["rules"]:
            print(f"   {k:<36} rules {r['rules'][k]:.3f}   learned {r['learned'][k]:.3f}")
    print("closed loop (100 unseen scenes per noise level) ...")
    report["closed_loop"] = closed_loop()
    for name, r in report["closed_loop"].items():
        for label in ("rules", "learned"):
            x = r[label]
            t = "n/a" if x["mean_time_s"] is None else f"{x['mean_time_s']:.1f}"
            print(f"[closed loop, {name:<10}] {label:<8} success {x['success_rate']:.2f}  "
                  f"collisions {x['collision_rate']:.2f}  time {t} s")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "perception_eval.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print("wrote results/perception_eval.json")


if __name__ == "__main__":
    main()
