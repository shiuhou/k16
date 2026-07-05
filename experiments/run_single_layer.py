from __future__ import annotations

from k16_router.cpsat_router import solve_single_layer
from k16_router.problem import RouterConfig


def main() -> None:
    """Run a toy single-layer solve with an empty edge list."""
    config = RouterConfig()
    solution = solve_single_layer([], config=config)
    print(solution)


if __name__ == "__main__":
    main()
