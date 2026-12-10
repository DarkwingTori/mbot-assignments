"""Finds a long route through a map, for demos.

    python3 scripts/pick_route.py -m data/maze2.map

Runs Dijkstra from a free cell to find the cell farthest from it (A), then from A
to find the cell farthest from A (B). A and B are the two ends of a very long
shortest path through the maze, so planning from A to B makes the search work
hard and shows the difference between BFS and A* clearly. (Two sweeps give the
longest shortest path exactly on a tree-like maze and a close answer otherwise.)

Prints the start and goal as cell indices (for path_planner_cli.py) and as
positions in meters (for robot_plan_path.py).
"""

import argparse
import heapq
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.graph import Cell, GridGraph  # noqa: E402


def distances_from(graph, start):
    """Cost (in cells, diagonal = sqrt 2) from start to every reachable cell."""
    dist = np.full((graph.height, graph.width), np.inf)
    dist[start.j, start.i] = 0.0
    heap = [(0.0, start.i, start.j)]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[j, i]:
            continue
        for nbr in graph.find_neighbors(i, j):
            if graph.check_collision(nbr.i, nbr.j):
                continue
            nd = d + np.hypot(nbr.i - i, nbr.j - j)
            if nd < dist[nbr.j, nbr.i]:
                dist[nbr.j, nbr.i] = nd
                heapq.heappush(heap, (nd, nbr.i, nbr.j))
    return dist


def farthest(dist):
    reachable = np.where(np.isfinite(dist), dist, -1.0)
    j, i = np.unravel_index(np.argmax(reachable), reachable.shape)
    return Cell(i, j), float(reachable[j, i])


def pick_route(graph):
    """Returns (start, goal, cost): the two ends of a long shortest path."""
    free = [(i, j) for j in range(graph.height) for i in range(graph.width)
            if not graph.check_collision(i, j)]
    seed = Cell(*free[len(free) // 2])
    a, _ = farthest(distances_from(graph, seed))
    b, cost = farthest(distances_from(graph, a))
    return a, b, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-m", "--map", required=True)
    parser.add_argument("-r", "--collision-radius", type=float, default=0.15)
    args = parser.parse_args()

    graph = GridGraph(args.map, collision_radius=args.collision_radius)
    start, goal, cost = pick_route(graph)
    print(f"start cell {start.i} {start.j}   position (m) "
          f"{graph.cell_to_pos(start.i, start.j)[0]:.3f} {graph.cell_to_pos(start.i, start.j)[1]:.3f}")
    print(f"goal  cell {goal.i} {goal.j}   position (m) "
          f"{graph.cell_to_pos(goal.i, goal.j)[0]:.3f} {graph.cell_to_pos(goal.i, goal.j)[1]:.3f}")
    print(f"shortest path cost: {cost:.1f} cells = {cost * graph.meters_per_cell:.2f} m")
    print(f"python3 path_planner_cli.py -m {args.map} --start {start.i} {start.j} "
          f"--goal {goal.i} {goal.j} --algo astar")


if __name__ == "__main__":
    main()
