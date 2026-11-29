"""Data for the learned Lidar perception model.

The model looks at a scan that has been rotated so the direction of the goal
is always in the middle, and pooled into 72 bins of 5 degrees (the shortest
valid ray in each bin). From that it predicts what the hand-written code
works out from the raw rays:

    path_dist      shortest ray in the 60 degree slice toward the goal
    nearest_dist   shortest ray anywhere
    nearest_dir    where that ray is, relative to the goal direction
    gap            offset (in 5 degree steps) of the nearest direction toward
                   the goal with 0.6 m of room, or "none"

Labels come from the NOISE-FREE scan; the input is the scan with noise and
dropouts added. So the model is trained to see through noise, and is judged
against the hand-written rules run on the same noisy scan.
"""

import math

import numpy as np

from ml_navigation.controllers.lidar_ops import (find_gap_direction,
                                                  find_min_dist,
                                                  find_min_ray_in_slice,
                                                  to_lidar_frame)
from ml_navigation.sim.scenarios import bug_scenario
from ml_navigation.sim.world import (MAX_RANGE, RAY_ANGLES, ROBOT_RADIUS,
                                     wrap_to_pi)

N_BINS = 72
BIN_W = 2 * math.pi / N_BINS
RANGE_CAP = 4.0                 # Ranges are clipped to this and divided by it.

SLICE = math.radians(60)        # Same constants as bug_navigation.py.
CLEAR_DIST = 0.6
GAP_SLICE = math.radians(30)
GAP_STEP = math.radians(5)
GAP_MAX = math.radians(150)
N_GAP = int(round(GAP_MAX / GAP_STEP)) * 2 + 1      # offsets -30..+30 -> 61
GAP_NONE = N_GAP                                    # class index for "no gap"


def add_noise(ranges, rng, sigma, dropout):
    """Gaussian range noise and random dropouts (a ray reading 0)."""
    hit = ranges > 0
    out = np.where(hit, ranges + rng.normal(0.0, sigma, ranges.shape), 0.0)
    if dropout > 0:
        out = np.where(hit & (rng.random(ranges.shape) < dropout), 0.0, out)
    return np.maximum(out, 0.0)


def featurize(ranges, goal_angle):
    """Rotates a scan so the goal is in the middle and pools it into 72 bins.

    Returns:
        ndarray: shape (2, 72), float32. Channel 0 is the shortest valid
            range in each bin (clipped, scaled to 0..1; 0 if none), channel 1
            is 1 where the bin had a valid ray.
    """
    ranges = np.asarray(ranges)
    rel = wrap_to_pi(RAY_ANGLES - to_lidar_frame(goal_angle))
    bins = np.floor((rel + math.pi) / BIN_W + 0.5).astype(int) % N_BINS
    valid = ranges > 0
    pooled = np.full(N_BINS, np.inf)
    np.minimum.at(pooled, bins[valid], ranges[valid])
    mask = np.isfinite(pooled)
    x = np.zeros((2, N_BINS), dtype=np.float32)
    x[0, mask] = np.minimum(pooled[mask], RANGE_CAP) / RANGE_CAP
    x[1, mask] = 1.0
    return x


def rule_outputs(ranges, goal_angle):
    """What the hand-written code works out from raw rays.

    Returns:
        dict: path_dist and nearest_dist (m, RANGE_CAP if nothing), nearest_dir
            (angle of the nearest ray relative to the goal direction, or None),
            gap (class index 0..60 for offsets -150..150 degrees, or GAP_NONE).
    """
    thetas = RAY_ANGLES
    path, _ = find_min_ray_in_slice(ranges, thetas, to_lidar_frame(goal_angle),
                                    SLICE)
    near, near_angle = find_min_dist(ranges, thetas)
    gap_angle = find_gap_direction(ranges, thetas, goal_angle, CLEAR_DIST,
                                   GAP_SLICE, GAP_STEP, GAP_MAX)
    if gap_angle is None:
        gap = GAP_NONE
    else:
        offset = float(wrap_to_pi(gap_angle - goal_angle))
        gap = int(round(offset / GAP_STEP)) + N_GAP // 2
    return {
        "path_dist": RANGE_CAP if path is None else min(path, RANGE_CAP),
        "nearest_dist": RANGE_CAP if near is None else min(near, RANGE_CAP),
        "nearest_dir": (None if near is None else
                        float(wrap_to_pi(near_angle - to_lidar_frame(goal_angle)))),
        "gap": gap,
    }


def sample_pose(rng, world, goal):
    """A random free robot pose in the scene, biased toward the obstacles."""
    for _ in range(100):
        x = rng.uniform(-0.3, goal[0] + 0.6)
        y = rng.uniform(min(goal[1], 0.0) - 1.0, max(goal[1], 0.0) + 1.0)
        if world.clearance(x, y) >= ROBOT_RADIUS + 0.02:
            return x, y, float(rng.uniform(-math.pi, math.pi))
    return 0.0, 0.0, 0.0


def build(scene_seeds, poses_per_scene, rng_seed, n_range=(2, 6)):
    """Clean scans, goal angles and labels for many scenes and poses.

    Returns:
        dict of arrays: clean (N, 360) ranges, goal_angle (N,), and the
            label arrays path_dist, nearest_dist, nearest_sin, nearest_cos,
            has_nearest, gap.
    """
    rng = np.random.default_rng(rng_seed)
    clean, goal_angles = [], []
    labels = {k: [] for k in ("path_dist", "nearest_dist", "nearest_sin",
                              "nearest_cos", "has_nearest", "gap")}
    for seed in scene_seeds:
        world, goal = bug_scenario(seed, n_range=n_range)
        for _ in range(poses_per_scene):
            x, y, theta = sample_pose(rng, world, goal)
            ranges, _ = world.lidar(x, y, theta)
            goal_angle = float(wrap_to_pi(math.atan2(goal[1] - y, goal[0] - x)
                                          - theta))
            out = rule_outputs(ranges, goal_angle)
            clean.append(ranges.astype(np.float32))
            goal_angles.append(goal_angle)
            labels["path_dist"].append(out["path_dist"])
            labels["nearest_dist"].append(out["nearest_dist"])
            d = out["nearest_dir"]
            labels["has_nearest"].append(0.0 if d is None else 1.0)
            labels["nearest_sin"].append(0.0 if d is None else math.sin(d))
            labels["nearest_cos"].append(0.0 if d is None else math.cos(d))
            labels["gap"].append(out["gap"])
    data = {"clean": np.array(clean), "goal_angle": np.array(goal_angles)}
    for k, v in labels.items():
        data[k] = np.array(v, dtype=np.int64 if k == "gap" else np.float32)
    return data


def noisy_inputs(data, rng, sigma, dropout):
    """Featurizes the clean scans after adding noise.

    sigma and dropout may be numbers or per-sample arrays.

    Returns:
        tuple: (X of shape (N, 2, 72), the noisy ranges (N, 360)).
    """
    n = len(data["clean"])
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    dropout = np.broadcast_to(np.asarray(dropout, dtype=float), (n,))
    X = np.zeros((n, 2, N_BINS), dtype=np.float32)
    noisy = np.zeros_like(data["clean"])
    for i in range(n):
        r = add_noise(data["clean"][i].astype(float), rng, sigma[i], dropout[i])
        noisy[i] = r
        X[i] = featurize(r, data["goal_angle"][i])
    return X, noisy
