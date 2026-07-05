# K16 4×4 Grid Manhattan Routing System

## 0. Problem Overview

We consider a fixed 4×4 grid with 16 nodes:

```python
coords = {
    0: (0, 0),   1: (10, 0),   2: (20, 0),   3: (30, 0),
    4: (0, 10),  5: (10, 10),  6: (20, 10),  7: (30, 10),
    8: (0, 20),  9: (10, 20), 10: (20, 20), 11: (30, 20),
    12: (0, 30), 13: (10, 30), 14: (20, 30), 15: (30, 30),
}

We must route the complete graph K16:

Nodes: 16
Edges: C(16,2) = 120
1. Target Output

We must construct:

4 layers (planes)
Each layer:
30 edges
structured as:
4 disjoint K4 subgraphs (24 edges)
6 inter-group edges

Total:

4 layers × 30 edges = 120 edges

Constraints:

Each edge appears exactly once across all layers
No duplicates
Manhattan routing only (horizontal/vertical segments)
No crossings or overlaps within same layer
Shared endpoints allowed
No passing through non-terminal nodes or forbidden regions
2. System Architecture

The system is decomposed into 4 major modules:

(A) Edge Decomposition Module

Responsible for:

Partitioning K16 edges into 4 layers
Each layer:
4 K4 groups (disjoint node clusters)
6 inter-group edges

Key outputs:

layer_edges[l]
(B) Terminal Box & Port System

Each node has:

terminal box (local forbidden region)
multiple ports (dynamic based on degree)

Rules:

ports ≥ node degree in layer
ports distributed on N/E/S/W sides
ports must lie on routing grid
no port sharing between edges
(C) Route Generation Module

For each edge:

Generate multiple Manhattan route candidates:

L-shape routes
Z-shape routes
U-shape routes
Outer perimeter routes

Each route is:

RouteOption:
    edge
    polyline
    grid_edges
    grid_vertices
    ports
    cost metrics
(D) CP-SAT Routing Solver

We solve per-layer routing using:

Binary variables:

x[e, p] ∈ {0,1}

Constraints:

each edge selects exactly one route
no grid edge overlap
no vertex conflicts (except terminals)
no port reuse

Objective:

minimize length
minimize bends
minimize congestion
3. Terminal Box Model

Each node is assigned:

TerminalBox:
    node
    center
    bbox
    ports[]

Ports:

dynamically generated
at least equal to node degree
placed on boundary
each port is unique resource
4. Routing Resource Model

Each route is converted into resources:

grid edges
grid vertices
ports
forbidden terminal box regions

Conflict rules:

grid edge overlap → forbidden
vertex overlap → forbidden
port reuse → forbidden
crossing terminal box → forbidden
5. CP-SAT Formulation
Variables
x[e,p] ∈ {0,1}
Constraints
Edge assignment:
∀e: Σp x[e,p] = 1
Grid edge conflict:
∀g: Σ x[e,p] ≤ 1
Vertex conflict:
∀v: Σ x[e,p] ≤ 1
Port uniqueness:
∀port: Σ x[e,p] ≤ 1
6. Failure Modes

The system may fail due to:

insufficient routing options
insufficient ports
overly strict terminal box constraints
congestion hotspots
poor edge decomposition
7. Debug Strategy

When failure occurs:

identify edges with few routes
identify congested grid regions
identify high-degree nodes
check terminal box size
increase:
ports
grid margin
route diversity
re-run decomposition
8. Iterative Global Loop
repeat:
    generate edge decomposition
    for each layer:
        generate routes
        solve CP-SAT
        if fail:
            feed failure metrics back
            adjust decomposition
9. Key Design Principle

This is NOT a graph theory problem.

It is:
# K16 4×4 Grid Manhattan Routing System

## 0. Problem Overview

We consider a fixed 4×4 grid with 16 nodes:

```python
coords = {
    0: (0, 0),   1: (10, 0),   2: (20, 0),   3: (30, 0),
    4: (0, 10),  5: (10, 10),  6: (20, 10),  7: (30, 10),
    8: (0, 20),  9: (10, 20), 10: (20, 20), 11: (30, 20),
    12: (0, 30), 13: (10, 30), 14: (20, 30), 15: (30, 30),
}

We must route the complete graph K16:

Nodes: 16
Edges: C(16,2) = 120
1. Target Output

We must construct:

4 layers (planes)
Each layer:
30 edges
structured as:
4 disjoint K4 subgraphs (24 edges)
6 inter-group edges

Total:

4 layers × 30 edges = 120 edges

Constraints:

Each edge appears exactly once across all layers
No duplicates
Manhattan routing only (horizontal/vertical segments)
No crossings or overlaps within same layer
Shared endpoints allowed
No passing through non-terminal nodes or forbidden regions
2. System Architecture

The system is decomposed into 4 major modules:

(A) Edge Decomposition Module

Responsible for:

Partitioning K16 edges into 4 layers
Each layer:
4 K4 groups (disjoint node clusters)
6 inter-group edges

Key outputs:

layer_edges[l]
(B) Terminal Box & Port System

Each node has:

terminal box (local forbidden region)
multiple ports (dynamic based on degree)

Rules:

ports ≥ node degree in layer
ports distributed on N/E/S/W sides
ports must lie on routing grid
no port sharing between edges
(C) Route Generation Module

For each edge:

Generate multiple Manhattan route candidates:

L-shape routes
Z-shape routes
U-shape routes
Outer perimeter routes

Each route is:

RouteOption:
    edge
    polyline
    grid_edges
    grid_vertices
    ports
    cost metrics
(D) CP-SAT Routing Solver

We solve per-layer routing using:

Binary variables:

x[e, p] ∈ {0,1}

Constraints:

each edge selects exactly one route
no grid edge overlap
no vertex conflicts (except terminals)
no port reuse

Objective:

minimize length
minimize bends
minimize congestion
3. Terminal Box Model

Each node is assigned:

TerminalBox:
    node
    center
    bbox
    ports[]

Ports:

dynamically generated
at least equal to node degree
placed on boundary
each port is unique resource
4. Routing Resource Model

Each route is converted into resources:

grid edges
grid vertices
ports
forbidden terminal box regions

Conflict rules:

grid edge overlap → forbidden
vertex overlap → forbidden
port reuse → forbidden
crossing terminal box → forbidden
5. CP-SAT Formulation
Variables
x[e,p] ∈ {0,1}
Constraints
Edge assignment:
∀e: Σp x[e,p] = 1
Grid edge conflict:
∀g: Σ x[e,p] ≤ 1
Vertex conflict:
∀v: Σ x[e,p] ≤ 1
Port uniqueness:
∀port: Σ x[e,p] ≤ 1
6. Failure Modes

The system may fail due to:

insufficient routing options
insufficient ports
overly strict terminal box constraints
congestion hotspots
poor edge decomposition
7. Debug Strategy

When failure occurs:

identify edges with few routes
identify congested grid regions
identify high-degree nodes
check terminal box size
increase:
ports
grid margin
route diversity
re-run decomposition
8. Iterative Global Loop
repeat:
    generate edge decomposition
    for each layer:
        generate routes
        solve CP-SAT
        if fail:
            feed failure metrics back
            adjust decomposition
9. Key Design Principle

This is NOT a graph theory problem.

It is:

constrained multi-layer grid routing with structured decomposition + combinatorial optimization.

10. Minimal Viable Version (MVP)

First implement:

L-shape routing only
single-layer CP-SAT
simple terminal boxes
basic conflict detection
visualization

Then extend to:

multi-route generation
full 4-layer system
constrained multi-layer grid routing with structured decomposition + combinatorial optimization.

10. Minimal Viable Version (MVP)

First implement:

L-shape routing only
single-layer CP-SAT
simple terminal boxes
basic conflict detection
visualization

Then extend to:

multi-route generation
full 4-layer system