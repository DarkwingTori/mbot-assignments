import argparse
from mbot_bridge.api import MBot

from src.graph import GridGraph, Cell
from src.graph_search import a_star_search, breadth_first_search, depth_first_search
from src.utils import generate_plan_file


def cells_to_poses(path, g):
    return [[*g.cell_to_pos(c.i, c.j), 0] for c in path]


def parse_args():
    parser = argparse.ArgumentParser(description="HelloRob Path Planning on the Robot.")
    parser.add_argument("-m", "--map", type=str, default="/home/mbot/current.map", help="Path to the map file.")
    parser.add_argument("--goal", type=float, nargs=2, default=[0, 0], help="Goal position.")
    # The collision radius is in METERS. The template's default of 15 would
    # have blocked every cell of the map; 0.15 m is a robot-sized default.
    parser.add_argument("-r", "--collision-radius", type=float, default=0.15, help="Collision radius (meters).")
    parser.add_argument("--algo", type=str, default="astar", choices=["bfs", "dfs", "astar"],
                        help="Algorithm to use.")

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()

    # Create the GridGraph using the robot map. HINT: You may want to set a new
    # value for the collision radius than the default.
    graph = GridGraph(args.map, collision_radius=args.collision_radius)
    goal = graph.pos_to_cell(*args.goal)

    # Initialize the MBot object.
    robot = MBot()
    # Get the current SLAM pose and convert it to a start cell.
    start_pose = robot.read_slam_pose()
    start = graph.pos_to_cell(*start_pose[:2])

    search = {"astar": a_star_search, "bfs": breadth_first_search,
              "dfs": depth_first_search}[args.algo]
    path = search(graph, start, goal)

    # Genererate the path file for visualization, even if no path was found.
    generate_plan_file(graph, start, goal, path, algo=args.algo)

    if not path:
        # Driving an empty path would do nothing, so say why instead.
        print(f"No path from {start} to {goal}. The start or goal may be in a wall "
              f"or closer to one than the collision radius ({args.collision_radius} m).")
        raise SystemExit(1)

    # Send the path to the robot.
    print(f"Found path of length {len(path)}. Driving to the goal!")
    robot.drive_path(cells_to_poses(path, graph))
