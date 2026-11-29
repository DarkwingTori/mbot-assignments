"""Function-style port of wall_follower.py, so it can be run and tuned in
simulation. WallParams defaults are the constants in wall_follower.py.
tests/test_equivalence.py checks it follows the real script.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from ml_navigation.sim.world import wrap_to_pi

LIDAR_ANGLE_SIGN = 1.0
LIDAR_ANGLE_OFFSET = 0.0
DRIVE_X_SIGN = 1.0


@dataclass(frozen=True)
class WallParams:
    setpoint: float = 0.25
    deadband: float = 0.02
    drive_speed: float = 0.40
    kp: float = 2.0
    max_correction: float = 0.20
    stall_dist: float = 0.15
    stall_speed: float = 0.15
    side_margin: float = math.radians(20)
    loop_sleep: float = 0.05

    def with_(self, **changes):
        return replace(self, **changes)


def _min_valid(ranges, angles):
    valid = ranges > 0
    if not valid.any():
        return None, None
    idx = np.where(valid)[0]
    k = idx[np.argmin(ranges[idx])]
    return float(ranges[k]), float(angles[k])


class WallFollower:
    """Follows the nearest wall, latching the side on the first valid scan."""

    def __init__(self, params=None):
        self.p = params or WallParams()
        self.wall_side = None

    def step(self, ranges, thetas):
        """One iteration. Returns (vx, vy, wz)."""
        p = self.p
        ranges = np.asarray(ranges)
        angles = wrap_to_pi(LIDAR_ANGLE_SIGN * np.asarray(thetas)
                            + LIDAR_ANGLE_OFFSET)

        if self.wall_side is None:
            first_dist, first_angle = _min_valid(ranges, angles)
            if first_dist is not None:
                self.wall_side = 1.0 if first_angle > 0 else -1.0
        if self.wall_side is None:
            return 0.0, 0.0, 0.0

        on_side = ((self.wall_side * angles > -p.side_margin)
                   | (np.abs(angles) > np.pi - p.side_margin))
        min_dist, angle = _min_valid(ranges[on_side], angles[on_side])
        if min_dist is None:
            return 0.0, 0.0, 0.0

        to_wall = np.array([math.cos(angle), math.sin(angle), 0.0])
        # -wall_side * (z-hat x to_wall): unit vector along the wall, forward.
        along_wall = -self.wall_side * np.array([-to_wall[1], to_wall[0], 0.0])

        if min_dist < p.stall_dist:
            velocity = -p.stall_speed * to_wall
        else:
            error = min_dist - p.setpoint
            if abs(error) < p.deadband:
                correction = 0.0
            else:
                correction = float(np.clip(p.kp * error, -p.max_correction,
                                           p.max_correction))
            velocity = p.drive_speed * along_wall + correction * to_wall
        return DRIVE_X_SIGN * float(velocity[0]), float(velocity[1]), 0.0
