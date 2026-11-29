"""Drop-in replacement for RulePerception that uses the trained network.

It needs only numpy (the weights are an .npz file), so it could run on the
robot's Raspberry Pi. The controller code is unchanged: BugNav asks the
perception object the same questions either way.
"""

import math

import numpy as np

from ml_navigation.controllers.bug_nav import Observation
from ml_navigation.controllers.lidar_ops import to_lidar_frame
from ml_navigation.perception import data as D
from ml_navigation.perception.model import forward_numpy
from ml_navigation.sim.world import wrap_to_pi


class LearnedPerception:
    def __init__(self, weights_path):
        self.w = dict(np.load(weights_path))

    def observe(self, ranges, thetas, goal_angle, dist_to_goal):
        ranges = np.asarray(ranges)
        x = D.featurize(ranges, goal_angle)
        if x[1].sum() == 0:                         # Nothing valid in the scan.
            return Observation(None, None, None, lambda: goal_angle)
        out = forward_numpy(self.w, x)

        path = float(out["path"][0]) * D.RANGE_CAP
        near = float(out["nearest"][0]) * D.RANGE_CAP
        sin_c, cos_c = out["direction"][0]
        rel = math.atan2(sin_c, cos_c)
        # Network output: bearing relative to the goal direction, body frame.
        near_body = float(wrap_to_pi(goal_angle + rel))
        gap_logits = out["gap"][0]

        def gap():
            k = int(np.argmax(gap_logits))
            if k == D.GAP_NONE:
                return None
            return float(wrap_to_pi(goal_angle
                                    + (k - D.N_GAP // 2) * D.GAP_STEP))

        return Observation(
            None if path >= D.RANGE_CAP * 0.98 else max(path, 0.0),
            max(near, 0.0),
            to_lidar_frame(near_body),
            gap)
