"""Tests for the simulator, the scan featurization and the optimizer.

Run from the repo root:  python3 -m pytest ml_navigation/tests
"""

import math

import numpy as np

from ml_navigation.perception import data as D
from ml_navigation.sim.world import ROBOT_RADIUS, SimRobot, World, wrap_to_pi
from ml_navigation.tune.bayes_opt import maximize


# --- simulator ---

def test_lidar_hits_a_box_face_straight_ahead():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    ranges, _ = w.lidar(0, 0, 0)
    assert abs(ranges[0] - 1.0) < 1e-6
    assert ranges[180] == 0.0           # Nothing behind: reads 0 (invalid).


def test_lidar_angles_count_counter_clockwise():
    # An obstacle on the robot's LEFT (+y) must show up at about +90 degrees.
    w = World(circles=[(0.0, 1.0, 0.2)])
    ranges, thetas = w.lidar(0, 0, 0)
    k = int(np.argmin(np.where(ranges > 0, ranges, 99)))   # Shortest valid ray.
    assert abs(math.degrees(thetas[k]) - 90) < 5


def test_lidar_rotates_with_the_robot():
    w = World(circles=[(0.0, 2.0, 0.25)])
    r, _ = w.lidar(0, 0, math.pi / 2)    # Facing +y: the circle is dead ahead.
    assert abs(r[0] - 1.75) < 1e-6


def test_noise_and_dropout_only_touch_valid_rays():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    rng = np.random.default_rng(0)
    clean, _ = w.lidar(0, 0, 0)
    noisy, _ = w.lidar(0, 0, 0, rng, sigma=0.02, dropout=0.2)
    assert np.all(noisy[clean == 0] == 0)           # No ghost obstacles.
    assert np.any(noisy[clean > 0] == 0)            # Some dropouts.
    assert np.all(noisy >= 0)


def test_scan_updates_at_10_hz_not_every_call():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    r = SimRobot(w)
    first = r.read_lidar()
    r.drive(0.2, 0, 0)
    r.advance(0.05)
    assert r.read_lidar() is first                  # Same scan, as on the robot.
    r.advance(0.06)
    assert r.read_lidar() is not first


def test_collision_is_detected_and_stops_the_robot():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    r = SimRobot(w)
    r.drive(0.5, 0, 0)
    for _ in range(40):
        r.advance(0.1)
    assert r.collided
    assert abs(r.x - (1.0 - ROBOT_RADIUS)) < 0.05   # Stopped at the surface.


# --- scan featurization ---

def test_goal_direction_is_the_middle_bin():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    ranges, _ = w.lidar(0, 0, 0)
    x = D.featurize(ranges, 0.0)
    assert abs(x[0, 36] * D.RANGE_CAP - 1.0) < 0.05


def test_rotating_the_goal_rotates_the_features():
    w = World(boxes=[(1.0, 1.4, -0.3, 0.3)])
    ranges, _ = w.lidar(0, 0, 0)
    a = D.featurize(ranges, 0.0)
    b = D.featurize(ranges, math.pi / 2)
    # Goal turned +90 degrees: the obstacle is now 90 degrees clockwise of it,
    # that is 18 bins below the middle.
    assert int(np.argmax(a[1] * (1 - a[0]))) == 36
    assert int(np.argmax(b[1] * (1 - b[0]))) == 36 - 18


def test_featurize_marks_missing_rays_as_invalid():
    ranges = np.zeros(360)
    x = D.featurize(ranges, 0.0)
    assert x.sum() == 0


def test_rule_outputs_see_a_blocked_path():
    w = World(boxes=[(0.4, 0.8, -0.3, 0.3)])
    ranges, _ = w.lidar(0, 0, 0)
    out = D.rule_outputs(ranges, 0.0)
    assert abs(out["path_dist"] - 0.4) < 0.02
    assert out["gap"] != D.GAP_NONE                 # A way around exists.


# --- optimizer ---

def test_bayes_opt_finds_the_peak_of_a_smooth_function():
    def f(v):
        return -((v[0] - 0.3) ** 2 + (v[1] + 0.5) ** 2)
    res = maximize(f, [(-1, 1), (-1, 1)], n_init=8, n_iter=25, seed=0,
                   n_candidates=2000)
    assert abs(res["best_x"][0] - 0.3) < 0.15
    assert abs(res["best_x"][1] + 0.5) < 0.15
    assert res["best_y"] > -0.03
