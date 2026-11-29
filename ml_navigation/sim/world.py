"""A small 2D world for testing the MBot controllers without a robot.

Obstacles are axis-aligned boxes and circles. The simulated Lidar matches what
we measured on the real robot: 360 rays, angles counter-clockwise from the
robot's +x axis over 0..2*pi, a ray that hits nothing reads 0 (invalid), and
a new scan arrives at about 10 Hz. Noise and random dropouts can be added.

Everything here is an ASSUMED model of the robot, not a measurement of it:
the robot is a disc, it follows its commanded velocity exactly, and the noise
is Gaussian. Results from this simulator say how the algorithms behave under
those assumptions, not how a real MBot behaves.
"""

import math

import numpy as np

ROBOT_RADIUS = 0.13     # Contact distance from center to an obstacle surface (m).
                        # Between the 0.12 and 0.15 m we saw when the real robot jammed.
MAX_RANGE = 8.0         # Rays longer than this read 0 (m).
N_RAYS = 360
SCAN_PERIOD = 0.1       # New Lidar scan every 0.1 s (10 Hz), as on the robot.

# Ray angles in the Lidar frame: 0..2*pi, counter-clockwise, like the robot.
RAY_ANGLES = np.linspace(0.0, 2 * np.pi, N_RAYS, endpoint=False)


def wrap_to_pi(angle):
    """Wraps an angle (or array of angles) to [-pi, pi]."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


class World:
    """A set of obstacles that can be scanned and queried for clearance."""

    def __init__(self, boxes=(), circles=()):
        # Box: (x0, x1, y0, y1). Circle: (cx, cy, r).
        self.boxes = [tuple(map(float, b)) for b in boxes]
        self.circles = [tuple(map(float, c)) for c in circles]

    def add_wall(self, x0, y0, x1, y1, thickness=0.1):
        """Adds a straight axis-aligned wall segment as a thin box."""
        h = thickness / 2
        self.boxes.append((min(x0, x1) - h, max(x0, x1) + h,
                           min(y0, y1) - h, max(y0, y1) + h))

    def clearance(self, x, y):
        """Distance from a point to the nearest obstacle surface (0 inside)."""
        best = math.inf
        for x0, x1, y0, y1 in self.boxes:
            best = min(best, math.hypot(max(x0 - x, 0.0, x - x1),
                                        max(y0 - y, 0.0, y - y1)))
        for cx, cy, r in self.circles:
            best = min(best, max(math.hypot(x - cx, y - cy) - r, 0.0))
        return best

    def lidar(self, x, y, theta, rng=None, sigma=0.0, dropout=0.0):
        """One 360-ray scan from a pose.

        Args:
            x, y, theta: Robot pose in the world.
            rng: numpy Generator for noise (needed if sigma or dropout > 0).
            sigma: Standard deviation of Gaussian range noise (m).
            dropout: Probability that a ray that hit something reads 0.

        Returns:
            tuple: (ranges, thetas), both of length 360. A ray that hits
                nothing within MAX_RANGE reads 0.
        """
        world_angles = theta + RAY_ANGLES
        dx, dy = np.cos(world_angles), np.sin(world_angles)
        # Nudge components that are exactly 0 so the slab test below never
        # divides by zero; a ray parallel to a face then just gets huge t.
        sx = np.where(np.abs(dx) < 1e-12, 1e-12, dx)
        sy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
        best = np.full(N_RAYS, np.inf)

        for x0, x1, y0, y1 in self.boxes:
            tx1, tx2 = (x0 - x) / sx, (x1 - x) / sx
            ty1, ty2 = (y0 - y) / sy, (y1 - y) / sy
            t_near = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            t_far = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            hit = t_far >= np.maximum(t_near, 0.0)
            t = np.where(hit, np.maximum(t_near, 0.0), np.inf)
            best = np.minimum(best, t)

        for cx, cy, r in self.circles:
            px, py = x - cx, y - cy
            b = dx * px + dy * py
            disc = b * b - (px * px + py * py - r * r)
            with np.errstate(invalid="ignore"):
                t = -b - np.sqrt(disc)
            t = np.where((disc >= 0) & (t > 0), t, np.inf)
            best = np.minimum(best, t)

        ranges = np.where(best <= MAX_RANGE, best, 0.0)
        if sigma > 0 or dropout > 0:
            if rng is None:
                raise ValueError("rng is required for a noisy scan")
            hit = ranges > 0
            if sigma > 0:
                ranges = np.where(hit, ranges + rng.normal(0.0, sigma, N_RAYS),
                                  ranges)
            if dropout > 0:
                ranges = np.where(hit & (rng.random(N_RAYS) < dropout),
                                  0.0, ranges)
            ranges = np.maximum(ranges, 0.0)
        return ranges, RAY_ANGLES.copy()


class SimRobot:
    """An omni-drive disc robot with a 10 Hz Lidar and ideal odometry.

    drive() sets a body-frame velocity (vx forward, vy left, wz counter-
    clockwise), as MBot.drive() does. advance() moves the robot forward in
    time and tracks the closest approach to any obstacle, so a collision can
    be detected after the fact.
    """

    def __init__(self, world, pose=(0.0, 0.0, 0.0), seed=0, sigma=0.0,
                 dropout=0.0):
        self.world = world
        self.x, self.y, self.theta = map(float, pose)
        self.vx = self.vy = self.wz = 0.0
        self.t = 0.0
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma
        self.dropout = dropout
        self.scan = None
        self.scan_time = -math.inf
        self.min_clear = world.clearance(self.x, self.y)
        self.path_length = 0.0
        self.collided = False

    def drive(self, vx, vy, wz):
        self.vx, self.vy, self.wz = float(vx), float(vy), float(wz)

    def stop(self):
        self.drive(0.0, 0.0, 0.0)

    def pose(self):
        return [self.x, self.y, self.theta]

    def read_lidar(self):
        """The latest scan; a new one is taken every SCAN_PERIOD seconds."""
        if self.scan is None or self.t - self.scan_time >= SCAN_PERIOD - 1e-9:
            self.scan = self.world.lidar(self.x, self.y, self.theta, self.rng,
                                         self.sigma, self.dropout)
            self.scan_time = self.t
        return self.scan

    def advance(self, dt, step=0.02):
        """Moves the robot for dt seconds with the current command."""
        n = max(1, int(round(dt / step)))
        h = dt / n
        for _ in range(n):
            c, s = math.cos(self.theta), math.sin(self.theta)
            dx = (c * self.vx - s * self.vy) * h
            dy = (s * self.vx + c * self.vy) * h
            if self.collided:
                # A robot that has hit something stops moving.
                dx = dy = 0.0
            self.x += dx
            self.y += dy
            self.theta += self.wz * h
            self.t += h
            self.path_length += math.hypot(dx, dy)
            clear = self.world.clearance(self.x, self.y)
            self.min_clear = min(self.min_clear, clear)
            if clear < ROBOT_RADIUS:
                self.collided = True
