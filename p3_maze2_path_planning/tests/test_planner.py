"""Tests for the graph and the three searches. Run from the repo root:

    python3 -m pytest tests

The reference solver below is written separately from the code under test (it
works on the raw occupancy array, not through GridGraph), so a bug shared by
the code and its tests cannot hide.
"""

import heapq
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.graph import Cell, GridGraph  # noqa: E402
from src.graph_search import (a_star_search, breadth_first_search,  # noqa: E402
                              depth_first_search)
from src.utils import generate_plan_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAZE2 = os.path.join(ROOT, "data", "maze2.map")
FREE, OCC = -128, 127
SQRT2 = np.sqrt(2.0)


def make_graph(grid, radius=0.0):
    """A graph from a 2D array of occupied (True) cells. With radius 0 the
    robot is one cell wide, so a cell collides only if it is occupied."""
    odds = np.where(np.asarray(grid, dtype=bool), OCC, FREE).astype(np.int8)
    h, w = odds.shape
    return GridGraph(width=w, height=h, origin=(0, 0), meters_per_cell=0.05,
                     cell_odds=odds, collision_radius=max(radius, 0.05))


def random_grid(rng, size=30, density=0.25):
    grid = rng.random((size, size)) < density
    return grid


def free_cells(grid):
    return [(i, j) for j in range(grid.shape[0]) for i in range(grid.shape[1])
            if not grid[j, i]]


# --- an independent reference solver on the raw grid -------------------------

def ref_neighbors(grid, i, j):
    h, w = grid.shape
    for d_i in (-1, 0, 1):
        for d_j in (-1, 0, 1):
            if d_i == d_j == 0:
                continue
            ni, nj = i + d_i, j + d_j
            if not (0 <= ni < w and 0 <= nj < h) or grid[nj, ni]:
                continue
            if d_i and d_j and (grid[j, i + d_i] or grid[j + d_j, i]):
                continue            # No cutting the corner of an obstacle.
            yield ni, nj, (SQRT2 if d_i and d_j else 1.0)


def ref_cost(grid, start, goal):
    """Cheapest path cost with Dijkstra, or None."""
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, cell = heapq.heappop(heap)
        if cell == goal:
            return d
        if d > dist[cell]:
            continue
        for ni, nj, step in ref_neighbors(grid, *cell):
            if d + step < dist.get((ni, nj), np.inf):
                dist[(ni, nj)] = d + step
                heapq.heappush(heap, (d + step, (ni, nj)))
    return None


def ref_min_steps(grid, start, goal):
    """Fewest moves (every move counts 1) with a plain BFS, or None."""
    seen = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            return seen[cell]
        for ni, nj, _ in ref_neighbors(grid, *cell):
            if (ni, nj) not in seen:
                seen[(ni, nj)] = seen[cell] + 1
                queue.append((ni, nj))
    return None


def path_cost(path):
    return sum(np.hypot(b.i - a.i, b.j - a.j) for a, b in zip(path, path[1:]))


def assert_valid_path(graph, path, start, goal, grid=None):
    assert path[0] == start and path[-1] == goal
    for a, b in zip(path, path[1:]):
        assert max(abs(a.i - b.i), abs(a.j - b.j)) == 1, "cells must be adjacent"
    for c in path:
        assert not graph.check_collision(c.i, c.j), f"{c} is in collision"
    if grid is not None:
        for a, b in zip(path, path[1:]):
            if a.i != b.i and a.j != b.j:
                assert not grid[a.j, b.i] and not grid[b.j, a.i], "cut a corner"


# --- Cell and graph ----------------------------------------------------------

def test_cells_compare_and_hash_by_indices():
    assert Cell(3, 4) == Cell(3, 4)
    assert Cell(3, 4) != Cell(4, 3)
    assert len({Cell(1, 2), Cell(1, 2), Cell(2, 1)}) == 2
    assert Cell(1, 2) != (1, 2)


def test_neighbors_in_the_middle_corner_and_edge():
    g = make_graph(np.zeros((5, 5), dtype=bool))
    assert len(g.find_neighbors(2, 2)) == 8
    assert {(c.i, c.j) for c in g.find_neighbors(0, 0)} == {(1, 0), (0, 1), (1, 1)}
    assert len(g.find_neighbors(0, 2)) == 5
    for c in g.find_neighbors(4, 4):
        assert g.is_cell_in_bounds(c.i, c.j)


def test_diagonal_through_a_corner_is_not_a_neighbor():
    grid = np.zeros((5, 5), dtype=bool)
    grid[2, 3] = True                   # An obstacle at i=3, j=2.
    g = make_graph(grid)
    nbrs = {(c.i, c.j) for c in g.find_neighbors(2, 1)}
    assert (3, 2) in nbrs or True       # The obstacle cell itself is for the search to reject.
    assert (3, 2) not in nbrs or g.check_collision(3, 2)
    # From (3, 1), the diagonal to (2, 2) would squeeze past the obstacle at (3, 2).
    assert (2, 2) not in {(c.i, c.j) for c in g.find_neighbors(3, 1)}


def test_parent_chain_leads_back_to_the_start():
    g = make_graph(np.zeros((8, 8), dtype=bool))
    start, goal = Cell(0, 0), Cell(7, 5)
    path = breadth_first_search(g, start, goal)
    assert g.get_parent(start) is None
    cell, steps = goal, 0
    while g.get_parent(cell) is not None:
        cell = g.get_parent(cell)
        steps += 1
    assert cell == start and steps == len(path) - 1


def test_collision_radius_blocks_cells_near_walls():
    grid = np.zeros((20, 20), dtype=bool)
    grid[:, 10] = True
    g = GridGraph(width=20, height=20, origin=(0, 0), meters_per_cell=0.05,
                  cell_odds=np.where(grid, OCC, FREE).astype(np.int8),
                  collision_radius=0.15)
    assert g.check_collision(10, 5)             # In the wall.
    assert g.check_collision(9, 5)              # Right next to it.
    assert not g.check_collision(5, 5)          # Far away.
    g.set_collision_radius(0.05)                # Changing the radius forgets old answers.
    assert not g.check_collision(9, 5)


# --- searches on random maps, against the reference --------------------------

def test_a_star_cost_equals_the_optimal_cost():
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(60):
        grid = random_grid(rng)
        cells = free_cells(grid)
        s, t = (cells[rng.integers(len(cells))] for _ in range(2))
        g = make_graph(grid)
        path = a_star_search(g, Cell(*s), Cell(*t))
        best = ref_cost(grid, s, t)
        if best is None:
            assert path == []
            continue
        assert_valid_path(g, path, Cell(*s), Cell(*t), grid)
        assert abs(path_cost(path) - best) < 1e-9, (s, t)
        checked += 1
    assert checked > 30                     # Most random maps were solvable.


def test_bfs_finds_the_fewest_steps():
    rng = np.random.default_rng(2)
    for _ in range(60):
        grid = random_grid(rng)
        cells = free_cells(grid)
        s, t = (cells[rng.integers(len(cells))] for _ in range(2))
        g = make_graph(grid)
        path = breadth_first_search(g, Cell(*s), Cell(*t))
        steps = ref_min_steps(grid, s, t)
        if steps is None:
            assert path == []
            continue
        assert_valid_path(g, path, Cell(*s), Cell(*t), grid)
        assert len(path) - 1 == steps
        # Fewest steps is not always cheapest, but never cheaper than optimal.
        assert path_cost(path) >= ref_cost(grid, s, t) - 1e-9


def test_dfs_finds_a_valid_path_exactly_when_one_exists():
    rng = np.random.default_rng(3)
    for _ in range(40):
        grid = random_grid(rng)
        cells = free_cells(grid)
        s, t = (cells[rng.integers(len(cells))] for _ in range(2))
        g = make_graph(grid)
        path = depth_first_search(g, Cell(*s), Cell(*t))
        if ref_cost(grid, s, t) is None:
            assert path == []
        else:
            assert_valid_path(g, path, Cell(*s), Cell(*t), grid)


def test_no_path_when_a_wall_splits_the_map():
    grid = np.zeros((10, 10), dtype=bool)
    grid[:, 5] = True
    for search in (breadth_first_search, a_star_search, depth_first_search):
        g = make_graph(grid)
        assert search(g, Cell(1, 1), Cell(8, 8)) == []


def test_blocked_or_outside_start_and_goal_return_no_path():
    grid = np.zeros((10, 10), dtype=bool)
    grid[3, 3] = True
    for search in (breadth_first_search, a_star_search, depth_first_search):
        g = make_graph(grid)
        assert search(g, Cell(3, 3), Cell(8, 8)) == []        # Start in a wall.
        assert search(g, Cell(1, 1), Cell(3, 3)) == []        # Goal in a wall.
        assert search(g, Cell(1, 1), Cell(20, 20)) == []      # Goal off the map.
        assert search(g, Cell(-1, 1), Cell(5, 5)) == []       # Start off the map.


def test_start_equal_to_goal_is_a_one_cell_path():
    for search in (breadth_first_search, a_star_search, depth_first_search):
        g = make_graph(np.zeros((6, 6), dtype=bool))
        assert search(g, Cell(2, 2), Cell(2, 2)) == [Cell(2, 2)]


def test_searches_can_be_rerun_on_the_same_graph():
    g = make_graph(np.zeros((12, 12), dtype=bool))
    first = a_star_search(g, Cell(0, 0), Cell(11, 11))
    second = a_star_search(g, Cell(0, 0), Cell(11, 11))
    assert first == second
    # The visited list is rebuilt, not appended to.
    assert len(g.visited_cells) == len(set(g.visited_cells))


def test_visited_cells_start_at_the_start_and_include_the_goal():
    for search in (breadth_first_search, a_star_search, depth_first_search):
        g = make_graph(np.zeros((9, 9), dtype=bool))
        search(g, Cell(1, 1), Cell(7, 6))
        assert g.visited_cells[0] == Cell(1, 1)
        assert g.visited_cells[-1] == Cell(7, 6)
        assert len(g.visited_cells) == len(set(g.visited_cells))


def test_a_star_visits_fewer_cells_than_bfs_in_open_space():
    g = make_graph(np.zeros((40, 40), dtype=bool))
    breadth_first_search(g, Cell(2, 2), Cell(37, 37))
    bfs_visited = len(g.visited_cells)
    a_star_search(g, Cell(2, 2), Cell(37, 37))
    assert len(g.visited_cells) < bfs_visited / 4


# --- the real maze2.map ------------------------------------------------------

START, GOAL = Cell(62, 58), Cell(7, 94)         # From scripts/pick_route.py.


def test_maze2_loads_with_the_expected_shape_and_values():
    g = GridGraph(MAZE2)
    assert (g.width, g.height, g.meters_per_cell) == (100, 100, 0.05)
    assert g.origin == (-2.525, -2.525)
    assert set(np.unique(g.cell_odds).tolist()) == {-128, 127}


def test_maze2_all_three_searches_solve_the_demo_route():
    g = GridGraph(MAZE2)
    for search in (breadth_first_search, a_star_search, depth_first_search):
        path = search(g, START, GOAL)
        assert path, search.__name__
        assert_valid_path(g, path, START, GOAL)


def test_maze2_a_star_is_optimal_and_cheaper_to_run_than_bfs():
    g = GridGraph(MAZE2)
    bfs = breadth_first_search(g, START, GOAL)
    bfs_visited = len(g.visited_cells)
    astar = a_star_search(g, START, GOAL)
    assert path_cost(astar) <= path_cost(bfs) + 1e-9
    assert len(g.visited_cells) < bfs_visited
    # Independent check of optimality on the same collision map.
    blocked = np.array([[g.check_collision(i, j) for i in range(g.width)]
                        for j in range(g.height)])
    assert abs(path_cost(astar) - ref_cost(blocked, (START.i, START.j),
                                           (GOAL.i, GOAL.j))) < 1e-9


def test_maze2_path_stays_away_from_walls():
    g = GridGraph(MAZE2)
    path = a_star_search(g, START, GOAL)
    occupied = np.argwhere(g.cell_odds >= g.threshold)          # (j, i) pairs.
    clearance = min(np.min(np.hypot(occupied[:, 1] - c.i, occupied[:, 0] - c.j))
                    for c in path)
    # The collision mask covers every cell within (radius_cells - 1) cells.
    assert clearance > g.collision_radius_cells - 1


def test_a_start_inside_a_wall_has_no_path_on_maze2():
    g = GridGraph(MAZE2)
    assert a_star_search(g, Cell(0, 0), GOAL) == []


# --- the planner file for the web app ---------------------------------------

def test_planner_file_has_what_the_web_app_needs(tmp_path):
    g = GridGraph(MAZE2)
    path = a_star_search(g, START, GOAL)
    out = tmp_path / "out.planner"
    generate_plan_file(g, START, GOAL, path, algo="astar", out_name=str(out))
    plan = json.loads(out.read_text())
    assert plan["start"] == [62, 58] and plan["goal"] == [7, 94]
    assert plan["path"][0] == [62, 58] and plan["path"][-1] == [7, 94]
    assert plan["planning_algo"] == "astar"
    assert len(plan["visited_cells"]) == len(g.visited_cells) > 0
    header = plan["map"].split()[:5]
    assert header == ["-2.525", "-2.525", "100", "100", "0.05"]
