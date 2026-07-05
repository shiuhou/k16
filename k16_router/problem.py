from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

Coordinate = Tuple[int, int]

# Fixed 4x4 grid coordinates for the 16 terminals.
GRID_COORDS: List[Coordinate] = [
    (0, 0), (10, 0), (20, 0), (30, 0),
    (0, 10), (10, 10), (20, 10), (30, 10),
    (0, 20), (10, 20), (20, 20), (30, 20),
    (0, 30), (10, 30), (20, 30), (30, 30),
]

# Complete graph K16: 120 undirected edges.
K16_EDGE_LIST: List[Tuple[int, int]] = [
    (i, j) for i in range(16) for j in range(i + 1, 16)
]


@dataclass(frozen=True)
class RouterConfig:
    """Configuration for a single routing problem instance."""

    grid_size: int = 4
    layers: int = 4
    edges_per_layer: int = 30
    terminals: List[Coordinate] = field(default_factory=lambda: list(GRID_COORDS))
