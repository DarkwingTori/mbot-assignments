"""The function-style ports must behave like the scripts that run on the robot.

Each test runs the REAL script unchanged in the simulator and the port in the
same world, with no noise (so both are deterministic), and compares the
results. Run from the repo root:  python3 -m pytest ml_navigation/tests
"""

import math
import os

import numpy as np

from ml_navigation.controllers.bug_nav import BugParams
from ml_navigation.controllers.wall_follower import WallParams
from ml_navigation.sim.episodes import run_bug, run_wall
from ml_navigation.sim.run_script import run_script
from ml_navigation.sim.scenarios import bug_scenario, wall_scenario
from ml_navigation.sim.world import World, wrap_to_pi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUG_SCRIPT = os.path.join(ROOT, "bug_navigation", "bug_navigation.py")
WALL_SCRIPT = os.path.join(ROOT, "wall_follower", "wall_follower.py")


def test_script_defaults_match_the_port_defaults():
    """BugParams / WallParams defaults are copies of the script constants."""
    text = open(BUG_SCRIPT).read()
    p = BugParams()
    for name, value in (("SETPOINT", p.setpoint), ("BLOCKED_DIST", p.blocked_dist),
                        ("CLEAR_DIST", p.clear_dist), ("SAFETY_DIST", p.safety_dist),
                        ("FOLLOW_SPEED", p.follow_speed), ("K_FOLLOW", p.k_follow),
                        ("MAX_CORRECTION", p.max_correction), ("K_POS", p.k_pos),
                        ("MAX_SPEED", p.max_speed), ("DEADBAND", p.deadband)):
        line = [l for l in text.splitlines() if l.startswith(name + " ")][0]
        assert abs(float(line.split("=")[1].split("#")[0]) - value) < 1e-9, name

    text = open(WALL_SCRIPT).read()
    w = WallParams()
    for name, value in (("SETPOINT", w.setpoint), ("DEADBAND", w.deadband),
                        ("DRIVE_SPEED", w.drive_speed), ("KP", w.kp),
                        ("MAX_CORRECTION", w.max_correction),
                        ("STALL_DIST", w.stall_dist)):
        line = [l for l in text.splitlines() if l.startswith(name + " ")][0]
        assert abs(float(line.split("=")[1].split("#")[0]) - value) < 1e-9, name


def _check_bug(world, goal):
    robot, out = run_script(BUG_SCRIPT, world,
                            stdin=f"{goal[0]}\n{goal[1]}\n{goal[2]}\n",
                            max_t=60.0)
    real_done = "Goal pose reached." in out
    port = run_bug(world, goal, BugParams(), sigma=0.0, dropout=0.0, max_t=60.0)
    assert real_done == port["success"], (real_done, port["success"])
    assert real_done and not robot.collided
    assert math.hypot(robot.x - port["final_pose"][0],
                      robot.y - port["final_pose"][1]) < 0.08
    assert abs(robot.t - port["time"]) < 0.05 * port["time"] + 0.2


def test_bug_port_matches_script_with_no_obstacle():
    _check_bug(World(), (2.0, 0.5, 0.0))


def test_bug_port_matches_script_around_a_box():
    _check_bug(World(boxes=[(0.9, 1.3, -0.3, 0.3)]), (2.0, 0.0, 0.0))


def test_bug_port_matches_script_around_a_circle():
    _check_bug(World(circles=[(1.1, 0.05, 0.25)]), (2.2, 0.2, 1.0))


def test_bug_port_matches_script_on_random_scenes():
    for seed in (3, 5, 8):
        world, goal = bug_scenario(seed)
        robot, out = run_script(BUG_SCRIPT, world,
                                stdin=f"{goal[0]}\n{goal[1]}\n{goal[2]}\n",
                                max_t=60.0)
        port = run_bug(world, goal, BugParams(), sigma=0.0, dropout=0.0)
        real_done = "Goal pose reached." in out and not robot.collided
        assert real_done == port["success"], (seed, real_done, port["success"])
        if real_done:
            assert math.hypot(robot.x - port["final_pose"][0],
                              robot.y - port["final_pose"][1]) < 0.1, seed


def test_wall_port_matches_script_on_each_wall_kind():
    for kind in ("straight", "inside", "outside"):
        for side in (-1, 1):
            world, start = wall_scenario(kind, 4, side)
            robot, _ = run_script(WALL_SCRIPT, world, start=start, max_t=15.0)
            port = run_wall(world, start, WallParams(), sigma=0.0, dropout=0.0,
                            duration=15.0)
            assert robot.collided == port["collided"], (kind, side)
            end = port["trace"][-1]
            assert math.hypot(robot.x - end[0], robot.y - end[1]) < 0.15, \
                (kind, side, robot.x, robot.y, end)
