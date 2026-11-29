"""Function-style port of bug_navigation.py, so it can be run, tuned and
compared in simulation.

BugParams defaults are the constants in bug_navigation.py. BugNav.step() is
the body of that script's main loop, with the Lidar-based "what is in my way"
questions answered by a pluggable perception object (rules, or a learned
model). tests/test_equivalence.py checks it matches the real script.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ml_navigation.controllers.lidar_ops import (find_gap_direction,
                                                  find_min_dist,
                                                  find_min_ray_in_slice,
                                                  to_lidar_frame)
from ml_navigation.sim.world import wrap_to_pi

DRIVE_TO_GOAL, AVOID_OBSTACLE, TURN_TO_GOAL_ANGLE, DONE = 0, 1, 2, 3
STATE_NAMES = ["DRIVE_TO_GOAL", "AVOID_OBSTACLE", "TURN_TO_GOAL_ANGLE", "DONE"]


@dataclass(frozen=True)
class BugParams:
    pos_tolerance: float = 0.05
    ang_tolerance: float = math.radians(5)
    slice_size: float = math.radians(60)
    blocked_dist: float = 0.45
    clear_dist: float = 0.6
    clear_count: int = 5
    leave_progress: float = 0.1
    gap_slice: float = math.radians(30)
    gap_step: float = math.radians(5)
    gap_max: float = math.radians(150)
    setpoint: float = 0.35
    safety_dist: float = 0.2
    follow_speed: float = 0.3
    deadband: float = 0.05
    k_follow: float = 1.2
    max_correction: float = 0.15
    k_pos: float = 0.9
    k_ang: float = 1.5
    max_speed: float = 0.3
    min_speed: float = 0.06
    max_turn: float = 1.0
    min_turn: float = 0.3
    loop_sleep: float = 0.1

    def with_(self, **changes):
        return replace(self, **changes)


@dataclass
class Observation:
    """What the controller needs to know about the scan on one iteration.

    path_dist: shortest range in the slice toward the goal (None if empty).
    obs_dist, obs_angle: nearest obstacle anywhere, angle in the Lidar frame.
    gap: callable returning the body-frame angle of the nearest clear
        direction toward the goal, or None (only called on entering AVOID).
    """
    path_dist: float
    obs_dist: float
    obs_angle: float
    gap: object = field(default=lambda: None)


class RulePerception:
    """The hand-written perception used by bug_navigation.py."""

    def __init__(self, params):
        self.p = params

    def observe(self, ranges, thetas, goal_angle, dist_to_goal):
        p = self.p
        path_dist, _ = find_min_ray_in_slice(ranges, thetas,
                                             to_lidar_frame(goal_angle),
                                             p.slice_size)
        obs_dist, obs_angle = find_min_dist(ranges, thetas)
        return Observation(
            path_dist, obs_dist, obs_angle,
            lambda: find_gap_direction(ranges, thetas, goal_angle,
                                       p.clear_dist, p.gap_slice, p.gap_step,
                                       p.gap_max))


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class BugNav:
    """The bug navigation state machine."""

    def __init__(self, goal, params=None, perception=None):
        self.goal_x, self.goal_y = goal[0], goal[1]
        self.goal_theta = float(wrap_to_pi(goal[2]))
        self.p = params or BugParams()
        self.perception = perception or RulePerception(self.p)
        self.state = DRIVE_TO_GOAL
        self.follow_dir = 1.0
        self.hit_dist = math.inf
        self.clear_scans = 0
        self.log = []          # (state name) per iteration, for tests/plots

    def step(self, ranges, thetas, pose):
        """One iteration. Returns (vx, vy, wz, done)."""
        p = self.p
        x, y, theta = pose
        dx, dy = self.goal_x - x, self.goal_y - y
        dist = math.hypot(dx, dy)
        goal_angle = float(wrap_to_pi(math.atan2(dy, dx) - theta))
        heading_error = float(wrap_to_pi(self.goal_theta - theta))

        obs = self.perception.observe(ranges, thetas, goal_angle, dist)
        path_dist = obs.path_dist
        in_the_way = path_dist is not None and path_dist < dist
        blocked = in_the_way and path_dist < p.blocked_dist
        clear = (not in_the_way) or path_dist > p.clear_dist

        if self.state == DRIVE_TO_GOAL:
            if dist < p.pos_tolerance:
                self.state = TURN_TO_GOAL_ANGLE
            elif blocked:
                self.state = AVOID_OBSTACLE
                self.clear_scans = 0
                self.hit_dist = dist
                if obs.obs_dist is not None:
                    body = to_lidar_frame(obs.obs_angle)
                    to_obstacle = [math.cos(body), math.sin(body)]
                    along = (-to_obstacle[1], to_obstacle[0])   # z-hat x normal
                    target = obs.gap()
                    if target is None:
                        target = goal_angle
                    to_target = [math.cos(target), math.sin(target)]
                    dot = along[0] * to_target[0] + along[1] * to_target[1]
                    self.follow_dir = 1.0 if dot >= 0 else -1.0
        elif self.state == AVOID_OBSTACLE:
            self.clear_scans = self.clear_scans + 1 if clear else 0
            made_progress = dist < self.hit_dist - p.leave_progress
            nothing_in_sight = obs.obs_dist is None
            if dist < p.pos_tolerance:
                self.state = TURN_TO_GOAL_ANGLE
            elif nothing_in_sight:
                self.state = DRIVE_TO_GOAL
            elif self.clear_scans >= p.clear_count and made_progress:
                self.state = DRIVE_TO_GOAL
        elif self.state == TURN_TO_GOAL_ANGLE:
            if abs(heading_error) < p.ang_tolerance:
                self.state = DONE

        self.log.append(self.state)

        if self.state == DRIVE_TO_GOAL:
            speed = _clamp(p.k_pos * dist, p.min_speed, p.max_speed)
            return (speed * math.cos(goal_angle),
                    speed * math.sin(goal_angle), 0.0, False)
        if self.state == AVOID_OBSTACLE:
            if obs.obs_dist is None:
                return 0.0, 0.0, 0.0, False
            body = to_lidar_frame(obs.obs_angle)
            to_obstacle = np.array([math.cos(body), math.sin(body)])
            along = self.follow_dir * np.array([-to_obstacle[1], to_obstacle[0]])
            error = obs.obs_dist - p.setpoint
            if abs(error) < p.deadband:
                correction = 0.0
            else:
                correction = _clamp(p.k_follow * error, -p.max_correction,
                                    p.max_correction)
            speed = 0.0 if obs.obs_dist < p.safety_dist else p.follow_speed
            velocity = speed * along + correction * to_obstacle
            return float(velocity[0]), float(velocity[1]), 0.0, False
        if self.state == TURN_TO_GOAL_ANGLE:
            wz = float(np.sign(heading_error)) * _clamp(
                abs(p.k_ang * heading_error), p.min_turn, p.max_turn)
            return 0.0, 0.0, wz, False
        return 0.0, 0.0, 0.0, True       # DONE
