"""Tune the controller parameters with Bayesian optimization, then test the
defaults and the tuned values on scenarios the optimizer never saw.

    python3 -m ml_navigation.tune.run_tuning --which bug
    python3 -m ml_navigation.tune.run_tuning --which wall
    python3 -m ml_navigation.tune.run_tuning --which both

Writes results/tuning_<which>.json. Everything is simulation: the numbers say
how the parameters do in the simulator's assumed robot and noise model.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from multiprocessing import get_context

import numpy as np

from ml_navigation.controllers.bug_nav import BugParams
from ml_navigation.controllers.wall_follower import WallParams
from ml_navigation.sim.episodes import run_bug, run_wall
from ml_navigation.sim.scenarios import bug_scenario, wall_scenario
from ml_navigation.tune.bayes_opt import maximize

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")

NOISE = dict(sigma=0.01, dropout=0.03)          # Normal operating noise.
HARD_NOISE = dict(sigma=0.03, dropout=0.10)     # A worse Lidar.

TRAIN_BUG_SEEDS = list(range(1000, 1200))       # 200 scenes the tuner may use.
TEST_BUG_SEEDS = list(range(5000, 5100))        # 100 scenes it never sees.
WALL_KINDS = ("straight", "inside", "outside")
TRAIN_WALL = [(k, s, side) for k in WALL_KINDS for side in (-1, 1)
              for s in range(100, 104)]         # 24 wall scenarios.
TEST_WALL = [(k, s, side) for k in WALL_KINDS for side in (-1, 1)
             for s in range(500, 510)]          # 60 wall scenarios.

# (name, low, high) for each tuned parameter.
BUG_SPACE = [("setpoint", 0.25, 0.70), ("blocked_dist", 0.30, 0.80),
             ("clear_delta", 0.05, 0.40), ("safety_dist", 0.15, 0.30),
             ("follow_speed", 0.15, 0.45), ("k_follow", 0.5, 3.0),
             ("k_pos", 0.5, 2.0), ("max_speed", 0.2, 0.5)]
WALL_SPACE = [("kp", 0.5, 5.0), ("deadband", 0.0, 0.08),
              ("drive_speed", 0.2, 0.5), ("max_correction", 0.1, 0.4),
              ("side_margin_deg", 10.0, 40.0)]


def bug_params_from(vec):
    d = dict(zip([n for n, _, _ in BUG_SPACE], vec))
    safety = d["safety_dist"]
    return BugParams(
        setpoint=max(d["setpoint"], safety + 0.05),   # Hold farther than the push-away limit.
        blocked_dist=d["blocked_dist"],
        clear_dist=d["blocked_dist"] + d["clear_delta"],
        safety_dist=safety, follow_speed=d["follow_speed"],
        k_follow=d["k_follow"], k_pos=d["k_pos"], max_speed=d["max_speed"])


def wall_params_from(vec):
    d = dict(zip([n for n, _, _ in WALL_SPACE], vec))
    return WallParams(kp=d["kp"], deadband=d["deadband"],
                      drive_speed=d["drive_speed"],
                      max_correction=d["max_correction"],
                      side_margin=math.radians(d["side_margin_deg"]))


def bug_reward(r):
    """Success is worth 1; time and tight clearance cost a little; failing
    or touching anything costs 3."""
    if not r["success"]:
        return -3.0
    return 1.0 - 0.01 * r["time"] - 3.0 * max(0.0, 0.20 - r["min_clear"])


def wall_reward(r):
    """Mean speed along the wall minus a penalty on distance error; a
    collision costs 3."""
    if r["collided"]:
        return -3.0
    return r["mean_speed"] - 4.0 * r["rms_error"]


def _bug_job(args):
    params, seed, noise = args
    world, goal = bug_scenario(seed)
    return run_bug(world, goal, params, seed=seed, **noise)


def _wall_job(args):
    params, (kind, seed, side), noise = args
    world, start = wall_scenario(kind, seed, side)
    return run_wall(world, start, params, seed=seed, **noise)


def evaluate_bug(pool, params, seeds, noise=NOISE):
    runs = pool.map(_bug_job, [(params, s, noise) for s in seeds], chunksize=2)
    ok = [r for r in runs if r["success"]]
    return {
        "reward": float(np.mean([bug_reward(r) for r in runs])),
        "success_rate": len(ok) / len(runs),
        "collision_rate": float(np.mean([r["collided"] for r in runs])),
        "mean_time_s": float(np.mean([r["time"] for r in ok])) if ok else None,
        "mean_min_clearance_m": float(np.mean([r["min_clear"] for r in ok])) if ok else None,
        "mean_path_m": float(np.mean([r["path_length"] for r in ok])) if ok else None,
        "n": len(runs),
    }


def evaluate_wall(pool, params, scenarios, noise=NOISE):
    runs = pool.map(_wall_job, [(params, sc, noise) for sc in scenarios],
                    chunksize=2)
    return {
        "reward": float(np.mean([wall_reward(r) for r in runs])),
        "collision_rate": float(np.mean([r["collided"] for r in runs])),
        "mean_speed_mps": float(np.mean([r["mean_speed"] for r in runs])),
        "mean_rms_error_m": float(np.mean([r["rms_error"] for r in runs])),
        "n": len(runs),
    }


def tune(which, n_init, n_iter, seed):
    ctx = get_context("fork")
    with ctx.Pool() as pool:
        if which == "bug":
            space, make = BUG_SPACE, bug_params_from
            defaults = BugParams()
            objective = lambda v: evaluate_bug(pool, make(v), TRAIN_BUG_SEEDS)["reward"]
            default_vec = np.array([defaults.setpoint, defaults.blocked_dist,
                                    defaults.clear_dist - defaults.blocked_dist,
                                    defaults.safety_dist, defaults.follow_speed,
                                    defaults.k_follow, defaults.k_pos,
                                    defaults.max_speed])
        else:
            space, make = WALL_SPACE, wall_params_from
            defaults = WallParams()
            objective = lambda v: evaluate_wall(pool, make(v), TRAIN_WALL)["reward"]
            default_vec = np.array([defaults.kp, defaults.deadband,
                                    defaults.drive_speed, defaults.max_correction,
                                    math.degrees(defaults.side_margin)])

        bounds = [(lo, hi) for _, lo, hi in space]
        started = time.time()
        print(f"[{which}] Bayesian optimization: {n_init} + {n_iter} evaluations")
        res = maximize(objective, bounds, n_init=n_init, n_iter=n_iter,
                       seed=seed, verbose=True)
        tuned = make(res["best_x"])
        print(f"[{which}] search took {time.time() - started:.0f} s")

        # The defaults, as the controller sees them, for an honest comparison.
        if which == "bug":
            evaluator = lambda p, seeds, noise: evaluate_bug(pool, p, seeds, noise)
            test_set = TEST_BUG_SEEDS
        else:
            evaluator = lambda p, sc, noise: evaluate_wall(pool, p, sc, noise)
            test_set = TEST_WALL

        report = {
            "which": which,
            "search": {"n_init": n_init, "n_iter": n_iter, "seed": seed,
                       "train_best_reward": res["best_y"],
                       "train_reward_history": res["y"].tolist()},
            "default_params": asdict(defaults),
            "tuned_params": asdict(tuned),
            "heldout": {
                "normal_noise": {"default": evaluator(defaults, test_set, NOISE),
                                 "tuned": evaluator(tuned, test_set, NOISE)},
                "hard_noise": {"default": evaluator(defaults, test_set, HARD_NOISE),
                               "tuned": evaluator(tuned, test_set, HARD_NOISE)},
            },
            "train_default": evaluator(defaults, TRAIN_BUG_SEEDS if which == "bug" else TRAIN_WALL, NOISE),
        }
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"tuning_{which}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"wrote {path}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["bug", "wall", "both"], default="both")
    parser.add_argument("--n-init", type=int, default=12)
    parser.add_argument("--n-iter", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for which in (["bug", "wall"] if args.which == "both" else [args.which]):
        report = tune(which, args.n_init, args.n_iter, args.seed)
        for noise in ("normal_noise", "hard_noise"):
            h = report["heldout"][noise]
            print(f"[{which}] held-out, {noise}:")
            print("   default:", json.dumps(h["default"], default=float))
            print("   tuned:  ", json.dumps(h["tuned"], default=float))


if __name__ == "__main__":
    main()
