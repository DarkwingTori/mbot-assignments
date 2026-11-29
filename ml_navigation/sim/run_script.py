"""Run one of the real robot scripts (wall_follower.py, bug_navigation.py)
inside the simulator, unchanged.

The script does `from mbot_bridge.api import MBot`; here that name is a fake
robot backed by SimRobot, and time.sleep() advances simulated time instead of
waiting. This lets tests check that the function-style ports in controllers/
behave like the code that actually runs on the robot.
"""

import io
import runpy
import sys
import time
import types

from ml_navigation.sim.world import SimRobot


class _Stop(KeyboardInterrupt):
    """Raised from time.sleep() to end a run, like pressing Ctrl+C."""


def run_script(path, world, start=(0.0, 0.0, 0.0), stdin="", max_t=30.0,
               seed=0, sigma=0.0, dropout=0.0):
    """Runs a script in the simulator.

    Returns:
        tuple: (robot, stdout_text). The robot holds the final pose, the
            simulated time, and whether it collided.
    """
    robot = SimRobot(world, pose=start, seed=seed, sigma=sigma,
                     dropout=dropout)

    class FakeMBot:
        def read_lidar(self):
            return robot.read_lidar()

        def read_odometry(self):
            return robot.pose()

        def drive(self, vx, vy, wz):
            robot.drive(vx, vy, wz)

        def stop(self):
            robot.stop()

        def reset_odometry(self):
            pass            # The simulated robot already starts at its origin.

    def fake_sleep(dt):
        robot.advance(dt)
        if robot.t >= max_t or robot.collided:
            raise _Stop()

    module = types.ModuleType("mbot_bridge")
    api = types.ModuleType("mbot_bridge.api")
    api.MBot = FakeMBot
    module.api = api

    saved = (sys.modules.get("mbot_bridge"), sys.modules.get("mbot_bridge.api"),
             time.sleep, time.time, sys.stdin, sys.stdout)
    out = io.StringIO()
    try:
        sys.modules["mbot_bridge"], sys.modules["mbot_bridge.api"] = module, api
        time.sleep = fake_sleep
        time.time = lambda: robot.t
        sys.stdin = io.StringIO(stdin)
        sys.stdout = out
        try:
            runpy.run_path(path, run_name="__main__")
        except _Stop:
            pass
    finally:
        (m1, m2, time.sleep, time.time, sys.stdin, sys.stdout) = saved
        for name, mod in (("mbot_bridge", m1), ("mbot_bridge.api", m2)):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    return robot, out.getvalue()
