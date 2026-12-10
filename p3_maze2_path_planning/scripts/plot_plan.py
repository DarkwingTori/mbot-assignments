"""Draws a planner file (out.planner) as a picture, to check a plan without the web app.

    python3 scripts/plot_plan.py out_astar.planner maze2_astar.png

The map is drawn with cell (0, 0) at the bottom left, like the web app. Grey
is a wall, light blue is every cell the search visited, the line is the path.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(plan_file, out_png):
    with open(plan_file) as f:
        plan = json.load(f)
    tokens = plan["map"].split()
    width, height = int(tokens[2]), int(tokens[3])
    odds = np.array(tokens[5:], dtype=int).reshape(height, width)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(odds >= -100, origin="lower", cmap="Greys", alpha=0.8)

    visited = np.array(plan["visited_cells"])
    if len(visited):
        ax.scatter(visited[:, 0], visited[:, 1], s=4, c="lightskyblue",
                   marker="s", label=f"visited ({len(visited)})")
    path = np.array(plan["path"])
    if len(path):
        ax.plot(path[:, 0], path[:, 1], "-", c="crimson", lw=2,
                label=f"path ({len(path)} cells)")
    ax.plot(*plan["start"], "o", c="limegreen", ms=10, mec="k", label="start")
    ax.plot(*plan["goal"], "*", c="gold", ms=16, mec="k", label="goal")
    ax.set_title(f"{plan['planning_algo'] or 'plan'} on maze2.map")
    ax.set_xlabel("cell i (x)")
    ax.set_ylabel("cell j (y)")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    print("wrote", out_png)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
