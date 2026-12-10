import argparse
import numpy as np
from src.graph import GridGraph, Cell
from src.graph_search import a_star_search, breadth_first_search, depth_first_search
from src.utils import generate_plan_file


def parse_args():
    parser = argparse.ArgumentParser(description="HelloRob Path Planning Client.")
    parser.add_argument("-m", "--map", type=str, required=True, help="Path to the map file.")
    parser.add_argument("--start", type=int, nargs=2, required=True, help="Start cell.")
    parser.add_argument("--goal", type=int, nargs=2, required=True, help="Goal cell.")
    parser.add_argument("--algo", type=str, default="bfs", choices=["bfs", "dfs", "astar"],
                        help="Algorithm to use.")
    parser.add_argument("-r", "--collision-radius", type=float, default=0.15,
                        help="Collision radius (meters).")
    parser.add_argument("--out", type=str, default="out.planner",
                        help="Name of the planner file for the web app.")

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()

    # Construct the graph.
    graph = GridGraph(args.map, collision_radius=args.collision_radius)
    # Construct the start and goal cells.
    start, goal = Cell(*args.start), Cell(*args.goal)

    # Run the planning algorithm of the user's choice.
    if args.algo == "astar":
        path = a_star_search(graph, start, goal)
    elif args.algo == "bfs":
        path = breadth_first_search(graph, start, goal)
    elif args.algo == "dfs":
        path = depth_first_search(graph, start, goal)
    else:
        print("Invalid option:", args.algo)
        exit()

    # Say what happened, so a run can be checked without opening the web app.
    if path:
        cost = sum(np.hypot(b.i - a.i, b.j - a.j) for a, b in zip(path, path[1:]))
        print(f"{args.algo}: found a path of {len(path)} cells "
              f"(cost {cost:.1f} cells = {cost * graph.meters_per_cell:.2f} m), "
              f"visited {len(graph.visited_cells)} cells.")
    else:
        print(f"{args.algo}: no path from {start} to {goal}. "
              f"Is the start or goal inside a wall or too close to one for "
              f"a {args.collision_radius} m collision radius?")

    # Output the planning file for visualization.
    generate_plan_file(graph, start, goal, path, algo=args.algo, out_name=args.out)
