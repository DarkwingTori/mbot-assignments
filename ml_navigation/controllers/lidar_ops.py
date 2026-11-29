"""Lidar helpers shared by the controller ports.

These follow the functions of the same names in bug_navigation.py, so the
ports behave like the scripts that run on the robot. The Lidar frame equals
the robot body frame on our robot (LIDAR_ANGLE_SIGN = 1.0).
"""

import numpy as np

from ml_navigation.sim.world import wrap_to_pi

LIDAR_ANGLE_SIGN = 1.0


def to_lidar_frame(angle):
    """Converts an angle between the body frame and the Lidar frame."""
    return LIDAR_ANGLE_SIGN * angle


def find_min_dist(ranges, thetas):
    """Length and angle of the shortest valid ray, or (None, None)."""
    ranges = np.asarray(ranges)
    valid = ranges > 0
    if not valid.any():
        return None, None
    idx = np.where(valid)[0]
    k = idx[np.argmin(ranges[idx])]
    return float(ranges[k]), float(np.asarray(thetas)[k])


def find_min_ray_in_slice(ranges, thetas, target_angle, slice_size):
    """Shortest valid ray within slice_size/2 of target_angle (Lidar frame).

    Returns:
        tuple: (length, angle), or (None, None) if the slice has no valid ray.
    """
    ranges = np.asarray(ranges)
    thetas = np.asarray(thetas)
    in_slice = (ranges > 0) & (np.abs(wrap_to_pi(thetas - target_angle))
                               <= slice_size / 2)
    if not in_slice.any():
        return None, None
    idx = np.where(in_slice)[0]
    k = idx[np.argmin(ranges[idx])]
    return float(ranges[k]), float(thetas[k])


def find_gap_direction(ranges, thetas, goal_angle, clear_dist, gap_slice,
                       gap_step, gap_max):
    """Closest direction to the goal with nothing nearer than clear_dist.

    Sweeps outward from goal_angle, left then right at each offset. Returns
    the body-frame angle, or None if every direction within gap_max is blocked.
    """
    offset = 0.0
    while offset <= gap_max:
        for direction in (1.0, -1.0):
            angle = float(wrap_to_pi(goal_angle + direction * offset))
            dist, _ = find_min_ray_in_slice(ranges, thetas,
                                            to_lidar_frame(angle), gap_slice)
            if dist is None or dist > clear_dist:
                return angle
            if offset == 0.0:
                break
        offset += gap_step
    return None
