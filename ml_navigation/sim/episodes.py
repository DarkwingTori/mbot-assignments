"""Run controllers in the simulator and measure how they did."""

import math

import numpy as np

from ml_navigation.controllers.bug_nav import BugNav, DONE
from ml_navigation.controllers.wall_follower import WallFollower
from ml_navigation.sim.world import SimRobot


def run_bug(world, goal, params, perception=None, seed=0, sigma=0.01,
            dropout=0.03, max_t=60.0):
    """One bug-navigation run to a goal pose.

    Returns:
        dict: success (reached the pose without touching anything), collided,
            time (s), path_length (m), min_clear (closest approach, m),
            final_dist (m to the goal), and states (state per iteration).
    """
    robot = SimRobot(world, seed=seed, sigma=sigma, dropout=dropout)
    nav = BugNav(goal, params, perception)
    done = False
    while robot.t < max_t and not robot.collided:
        ranges, thetas = robot.read_lidar()
        vx, vy, wz, done = nav.step(ranges, thetas, robot.pose())
        if not done:
            robot.drive(vx, vy, wz)
        robot.advance(nav.p.loop_sleep)
        if done:
            break
    robot.stop()
    return {
        "success": bool(done and not robot.collided),
        "collided": robot.collided,
        "time": robot.t,
        "path_length": robot.path_length,
        "min_clear": robot.min_clear,
        "final_dist": math.hypot(goal[0] - robot.x, goal[1] - robot.y),
        "states": nav.log,
        "final_pose": robot.pose(),
    }


def run_wall(world, start, params, seed=0, sigma=0.01, dropout=0.03,
             duration=25.0, target=0.25, settle=3.0):
    """One wall-following run for a fixed time.

    Returns:
        dict: collided, progress (path length, m), rms_error (m, of the
            distance to the nearest surface versus target, after the first
            `settle` seconds), min_clear (m), mean_speed (m/s), trace.
    """
    robot = SimRobot(world, pose=start, seed=seed, sigma=sigma,
                     dropout=dropout)
    follower = WallFollower(params)
    errors, trace = [], []
    while robot.t < duration and not robot.collided:
        ranges, thetas = robot.read_lidar()
        robot.drive(*follower.step(ranges, thetas))
        robot.advance(follower.p.loop_sleep)
        if robot.t > settle:
            errors.append(world.clearance(robot.x, robot.y) - target)
        trace.append((robot.x, robot.y))
    robot.stop()
    return {
        "collided": robot.collided,
        "progress": robot.path_length,
        "rms_error": float(np.sqrt(np.mean(np.square(errors)))) if errors else 9.9,
        "min_clear": robot.min_clear,
        "mean_speed": robot.path_length / max(robot.t, 1e-9),
        "trace": trace,
    }
