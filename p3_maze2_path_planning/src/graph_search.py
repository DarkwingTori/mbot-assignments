import heapq
from collections import deque

import numpy as np
from .graph import Cell
from .utils import trace_path

"""
General graph search instructions:

First, define the correct data type to keep track of your visited cells
and add the start cell to it. If you need to initialize any properties
of the start cell, do that too.

Next, implement the graph search function. When you find a path, use the
trace_path() function to return a path given the goal cell and the graph. You
must have kept track of the parent of each node correctly and have implemented
the graph.get_parent() function for this to work. If you do not find a path,
return an empty list.

To visualize which cells are visited in the navigation webapp, save each
visited cell in the list in the graph class as follows:
     graph.visited_cells.append(Cell(cell_i, cell_j))
where cell_i and cell_j are the cell indices of the visited cell you want to
visualize.

How the node data is kept (see GridGraph.init_graph in graph.py): the arrays
graph.parent_i / parent_j (the cell each cell was reached from), graph.dist
(cost of the best path found so far) and graph.closed (True once a cell has
been reached by the search). All three searches fill them in the same way, so
trace_path() works the same for all of them.
"""


def _cannot_search(graph, start, goal):
    """True if the start or goal is outside the map or the robot would collide
    there, so no path can exist."""
    for cell in (start, goal):
        if not graph.is_cell_in_bounds(cell.i, cell.j):
            return True
        if graph.check_collision(cell.i, cell.j):
            return True
    return False


def _step_cost(cell, nbr):
    """1 for a straight step, sqrt(2) for a diagonal one."""
    return float(np.hypot(nbr.i - cell.i, nbr.j - cell.j))


def _octile(a, b):
    """Shortest possible cost between two cells on an 8-connected grid. It never
    overestimates the true cost, so A* stays optimal."""
    d_i, d_j = abs(a.i - b.i), abs(a.j - b.j)
    return (d_i + d_j) + (np.sqrt(2.0) - 2.0) * min(d_i, d_j)


def depth_first_search(graph, start, goal):
    """Depth First Search (DFS) algorithm. This algorithm is optional for P3.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    if _cannot_search(graph, start, goal):
        return []

    # The stack holds (cell, the cell we came from). A cell is finished when it
    # is popped for the first time; later copies of it are ignored.
    stack = [(start, None)]
    while stack:
        cell, parent = stack.pop()
        if graph.closed[cell.j, cell.i]:
            continue
        graph.closed[cell.j, cell.i] = True
        graph.set_parent(cell, parent)
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell == goal:
            return trace_path(cell, graph)

        # Reversed, so the first neighbour is the one explored first.
        for nbr in reversed(graph.find_neighbors(cell.i, cell.j)):
            if graph.closed[nbr.j, nbr.i] or graph.check_collision(nbr.i, nbr.j):
                continue
            stack.append((nbr, cell))

    # If no path was found, return an empty list.
    return []


def breadth_first_search(graph, start, goal):
    """Breadth First Search (BFS) algorithm.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    if _cannot_search(graph, start, goal):
        return []

    # A cell is marked closed the moment it is first reached (put in the
    # queue), so it is never queued twice.
    graph.closed[start.j, start.i] = True
    graph.dist[start.j, start.i] = 0.0
    graph.set_parent(start, None)
    queue = deque([start])

    while queue:
        cell = queue.popleft()
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell == goal:
            return trace_path(cell, graph)

        for nbr in graph.find_neighbors(cell.i, cell.j):
            if graph.closed[nbr.j, nbr.i] or graph.check_collision(nbr.i, nbr.j):
                continue
            graph.closed[nbr.j, nbr.i] = True
            graph.dist[nbr.j, nbr.i] = graph.dist[cell.j, cell.i] + _step_cost(cell, nbr)
            graph.set_parent(nbr, cell)
            queue.append(nbr)

    # If no path was found, return an empty list.
    return []


def a_star_search(graph, start, goal):
    """A* Search (BFS) algorithm.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    if _cannot_search(graph, start, goal):
        return []

    graph.dist[start.j, start.i] = 0.0
    graph.set_parent(start, None)
    # Heap entries are (f, tie-breaker, cell) with f = cost so far + heuristic.
    # The counter keeps heapq from ever comparing two cells when the f values
    # tie, and makes ties resolve in the order they were added.
    counter = 0
    heap = [(_octile(start, goal), counter, start)]

    while heap:
        _, _, cell = heapq.heappop(heap)
        if graph.closed[cell.j, cell.i]:
            continue            # A cheaper entry for this cell was already used.
        graph.closed[cell.j, cell.i] = True
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell == goal:
            return trace_path(cell, graph)

        for nbr in graph.find_neighbors(cell.i, cell.j):
            if graph.closed[nbr.j, nbr.i] or graph.check_collision(nbr.i, nbr.j):
                continue
            cost = graph.dist[cell.j, cell.i] + _step_cost(cell, nbr)
            if cost < graph.dist[nbr.j, nbr.i]:
                graph.dist[nbr.j, nbr.i] = cost
                graph.set_parent(nbr, cell)
                counter += 1
                heapq.heappush(heap, (cost + _octile(nbr, goal), counter, nbr))

    # If no path was found, return an empty list.
    return []
