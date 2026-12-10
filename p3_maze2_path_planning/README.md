# Project 3: Path Planning - Python (F23)

Template code for Project 3 (Path Planning) in Python.
See [project instructions](https://hellorob.org/projects/p3) for more details.

## What is implemented

| File | What it does |
| --- | --- |
| `src/graph.py` | `Cell` (compared and hashed by its indices); node data kept in numpy arrays (`parent_i`, `parent_j`, `dist`, `closed`); `init_graph()`, `get_parent()`, and `find_neighbors()` (8-connected, and a diagonal may not cut the corner of an obstacle). `check_collision()` now remembers its answers, which are cleared when the collision radius changes. |
| `src/graph_search.py` | `breadth_first_search`, `a_star_search` (octile-distance heuristic, so the path is optimal), and the optional `depth_first_search`. Every search fills `graph.visited_cells` for the web app and returns `[]` when there is no path or the start or goal is blocked. |
| `path_planner_cli.py` | Added `-r/--collision-radius`, `--out`, and a printed summary (path cost, cells visited). |
| `robot_plan_path.py` | Fills the `TODO` (choose the algorithm with `--algo`, default A*) and stops with a message when no path exists. Fixed the template's collision radius default of `15` (meters!) to `0.15`. |
| `scripts/pick_route.py` | Finds a long route through a map for demos. |
| `scripts/plot_plan.py` | Draws a `.planner` file as a picture, to check a plan without the web app. |
| `tests/test_planner.py` | 20 tests; see below. |

Cells are `Cell(i, j)` with `i` the column (x) and `j` the row (y); odds are indexed `cell_odds[j, i]`.

## Testing your code on example maps

This repository includes a helper script to visualize plan outputs compatible with the
[navigation web app](https://hellorob.org/nav-app/). A tutorial is available [here](https://hellorob.org/tutorials/app).
You can run this file on your laptop (as long as you have Python 3 installed). To do so, do:
```bash
python path_planner_cli.py -m [PATH/TO/MAP] --start [START_i START_j] --goal [GOAL_i GOAL_j]
```
The map can be any map in the `data/` folder. You can also make your own or use maps from the robot to test! The start and goal should be represented by cell indices. You can also upload maps to the web app so that you can choose good start and goal cells to test. To test a different algorithm, you can pass `--algo [astar | bfs | dfs]`. The default is `bfs`.

This script will generate the file `out.planner`, which you can upload to the web app.

Use `python path_planner_cli.py -h` to show usage.

## Results on maze2.map

The demo route is the longest shortest path through the maze, found with `python scripts/pick_route.py -m data/maze2.map`:
start cell `(62, 58)` to goal cell `(7, 94)`, 11.57 m of path through the maze, collision radius 0.15 m.

```bash
python path_planner_cli.py -m data/maze2.map --start 62 58 --goal 7 94 --algo bfs   --out out_bfs.planner
python path_planner_cli.py -m data/maze2.map --start 62 58 --goal 7 94 --algo astar --out out_astar.planner
python path_planner_cli.py -m data/maze2.map --start 62 58 --goal 7 94 --algo dfs   --out out_dfs.planner
```

| Algorithm | Path (cells) | Path cost | Cells visited |
| --- | --- | --- | --- |
| BFS | 203 | 231.4 cells (11.57 m) | 5,904 |
| A* | 203 | 231.4 cells (11.57 m) | 4,155 |
| DFS | 2,930 | 2,929 cells (146.45 m) | 5,754 |

BFS and A* both find the shortest path here. A* looks at about 30% fewer cells, which is less than it saves
in open space, because the maze walls keep sending the search away from the straight line to the goal. DFS
finds a path but a very long one, as expected, since it only follows the first unexplored neighbour. Pictures
of each plan are in `maze2_bfs.png`, `maze2_astar.png` and `maze2_dfs.png`.

![A* on maze2](maze2_astar.png)

### Recording the run in the web app

1. Open <https://hellorob.org/nav-app/> and upload `data/maze2.map`.
2. Upload `out_astar.planner` (and then `out_bfs.planner`) and press play to watch the search and the path.
3. Record the screen while doing steps 1 and 2 (on a Mac, Cmd+Shift+5).

`*.planner` files are git-ignored (they are large and easy to regenerate with the commands above).

## Tests

```bash
python -m pytest tests
```

The tests compare the searches with a separate reference solver that works on the raw grid: A* must match
Dijkstra's cost on random maps, BFS must find the fewest steps, every returned path must be made of adjacent,
collision-free cells that never cut an obstacle corner, and no-path cases (a wall across the map, a start or
goal inside a wall or off the map) must return `[]`. There are also tests on `maze2.map` itself and on the
planner file the web app reads.

## Planning on the robot

To run your code on the robot, you will first need to have [made a map and be localized in it](https://hellorob.org/mbot/mapping).
Then, on the robot, do:
```bash
python robot_plan_path.py --goal [GOAL_x GOAL_y]
```
The goal is an x and y position in meters. Use the robot's web app to pick a good goal by clicking the cell you want to navigate to and noting its coordinates.

You will likely want to change the default collision radius. You can do this with argument `-r [RADIUS]`.

Use `python robot_plan_path.py -h` to show usage.

The robot script has **not** been run on a robot; the searches are tested on the simulator maps only. Note that
`check_collision()` blocks cells within `ceil(radius / meters_per_cell) - 1` cells of a wall, so a 0.15 m radius
on a 0.05 m map keeps the path 2 cells (about 0.10 m) from the nearest wall.
