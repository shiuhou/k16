# K16 Manhattan Router

This repository contains a Python project skeleton for solving the K16 Manhattan routing problem on a fixed 4x4 grid.

## Project goal

The long-term goal is to route the complete graph on 16 fixed terminals arranged on a 4x4 grid into 4 layers, where each layer contains 30 edges structured as 4 copies of K4 plus 6 inter-cluster edges.

## Current status

The project currently provides:

- core domain data for the 16 terminals and the 120 edges of K16
- basic configuration structures using dataclasses
- placeholder interfaces for geometry, terminal boxes, candidate path generation, CP-SAT solving, verification, and visualization
- a minimal pytest test suite

## Planned solving flow

1. Define the fixed terminal coordinates and the complete graph edge set.
2. Partition the 120 edges into 4 layers.
3. For each layer, generate candidate Manhattan paths without crossings or overlaps.
4. Solve the layer routing problem with CP-SAT.
5. Verify the resulting layer solution.
6. Visualize the final routing layout.

## Development setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
pytest
```
