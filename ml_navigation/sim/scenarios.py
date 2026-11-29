"""Seeded random scenarios, so every comparison uses the same worlds.

bug_scenario(seed): a start at the origin, a goal pose 2 to 3.5 m away, and
2 to 6 boxes and circles, most of them near the straight line to the goal.

wall_scenario(kind, seed, side): a wall to follow. Kinds are "straight",
"inside" (the wall ends at a wall across the way) and "outside" (the wall
steps away from the robot).
"""

import math

import numpy as np

from ml_navigation.sim.world import ROBOT_RADIUS, World, wrap_to_pi

START_CLEARANCE = 0.7   # Keep obstacles this far from the start and the goal (m).


def _random_obstacle(rng, cx, cy):
    if rng.random() < 0.5:
        w, h = rng.uniform(0.2, 0.7, 2)
        return ("box", (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2))
    return ("circle", (cx, cy, rng.uniform(0.1, 0.35)))


def bug_scenario(seed, n_range=(2, 6), near_line=0.7):
    """A random open-floor scene.

    Returns:
        tuple: (world, goal) with goal = (x, y, theta) in the odometry frame.
    """
    rng = np.random.default_rng(seed)
    dist = rng.uniform(2.0, 3.5)
    ang = rng.uniform(-0.6, 0.6)
    goal = (dist * math.cos(ang), dist * math.sin(ang),
            float(rng.uniform(-1.5, 1.5)))

    boxes, circles = [], []
    placed, tries = 0, 0
    target = int(rng.integers(n_range[0], n_range[1] + 1))
    while placed < target and tries < 200:
        tries += 1
        if rng.random() < near_line:
            t = rng.uniform(0.25, 0.85)
            lateral = rng.normal(0.0, 0.3)
            cx = t * goal[0] - lateral * math.sin(ang)
            cy = t * goal[1] + lateral * math.cos(ang)
        else:
            cx, cy = rng.uniform(0.3, goal[0] + 0.5), rng.uniform(-1.5, 1.5)
        kind, shape = _random_obstacle(rng, cx, cy)
        probe = World(boxes=[shape] if kind == "box" else (),
                      circles=[shape] if kind == "circle" else ())
        if (probe.clearance(0.0, 0.0) < START_CLEARANCE
                or probe.clearance(goal[0], goal[1]) < START_CLEARANCE):
            continue
        (boxes if kind == "box" else circles).append(shape)
        placed += 1
    return World(boxes=boxes, circles=circles), goal


def wall_scenario(kind, seed, side=-1):
    """A wall to follow, with the robot starting near it.

    Args:
        kind: "straight", "inside" or "outside".
        seed: Picks the starting distance (0.2 to 0.6 m).
        side: -1 for a wall on the right, +1 for a wall on the left.

    Returns:
        tuple: (world, start_pose).
    """
    rng = np.random.default_rng(seed)
    d0 = float(rng.uniform(0.2, 0.6))
    w = World()
    s = float(side)         # The wall is at y = s * d0 (right wall: s = -1).

    if kind == "straight":
        w.add_wall(-1.0, s * d0, 16.0, s * d0)
    elif kind == "inside":
        w.add_wall(-1.0, s * d0, 3.5, s * d0)
        # A long wall across the way. It is left open on purpose: the script
        # only watches the side it latched onto, so a second wall appearing on
        # the other side is a separate limitation (see the README), not
        # something to tune away.
        w.add_wall(3.5, s * d0, 3.5, -s * 14.0)
    elif kind == "outside":
        step = 0.8
        w.add_wall(-1.0, s * d0, 3.0, s * d0)
        w.add_wall(3.0, s * d0, 3.0, s * (d0 + step))   # The wall steps away.
        w.add_wall(3.0, s * (d0 + step), 16.0, s * (d0 + step))
    else:
        raise ValueError(f"unknown wall kind {kind!r}")
    return w, (0.0, 0.0, 0.0)
