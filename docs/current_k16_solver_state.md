# Current K16 Solver State Handoff

Generated from the current repo state. This is a handoff note only; no new solver work is implied here.

## 1. Current Goal

- Target graph: K16, 120 edges.
- Target decomposition: 4 layers.
- Per layer: 30 edges.
- Required layer structure: 4 disjoint K4 groups plus 6 inter-group edges.
- Routing requirement: strict legal Manhattan routing.

## 2. Current Stage

- Stage 6C.15B is complete.
- Next step: Stage 6C.15C Runtime-aware Candidate Retention Ablation.

## 3. Completed Key Stages And Conclusions

### Stage 5 known-good / solver / verifier

- command: `.venv/bin/python experiments/run_cpsat_layer30.py`
- output path: `outputs/layer30_solution.json`, `outputs/layer30_solution.png`, `outputs/layer30_attempts.json`
- key result: the local 30-edge benchmark routed as a strict legal layer under CP-SAT with verifier/resource checks.
- conclusion: the single-layer candidate generation, CP-SAT selection, resource model, and strict verifier have a valid known-good baseline.

### Stage 6A random decomposition

- command: `.venv/bin/python experiments/run_decomposition_search.py --output-dir outputs/decomposition_search --max-decompositions 10 --seed 0 --per-layer-time-limit 5 --max-routes-per-edge 20 --grid-margin 15`
- output path: `outputs/decomposition_search/run_summary.json`
- key result: 10 decompositions tested; 7 skipped by planarity, 3 all-planar, no full solution found.
- conclusion: random full K16 decomposition search is not the productive path.

### Stage 6B planar layer reroute

- command: `.venv/bin/python experiments/reroute_planar_layers_from_trials.py --trials-file outputs/decomposition_search/pilot_seed0/decomposition_trials.jsonl --output-dir outputs/decomposition_search/pilot_seed0_layer_reroute_strong --sample-size 30 --config-name strong`
- output path: `outputs/decomposition_search/pilot_seed0_layer_reroute_strong/layer_reroute_summary.json`
- key result: 678 unique planar layers extracted; 30 routed; 0 legal; failures were `TYPE D: grid_vertex_bottleneck`.
- conclusion: abstract planarity is insufficient; strict Manhattan routing fails on grid vertex pressure.

### Stage 6C.1 known-good calibration

- command: `.venv/bin/python experiments/calibrate_known_good_layers.py`
- output path: `outputs/legal_layer_pool/calibration/known_good_summary.json`, `outputs/legal_layer_pool/calibration/known_good_layers.jsonl`
- key result: 8 D4 transforms of the local known-good layer are all `OPTIMAL` and strict legal.
- conclusion: known-good legal count is 8; calibration is stable and should remain the baseline.

### Stage 6C.3 degree-preserving mutation

- command: `bash scripts/start_degree_preserving_smoke.sh`
- output path: `outputs/overnight/gated_degree_preserving_smoke_20260706_140119/summary.json`, `outputs/overnight/gated_degree_preserving_smoke_20260706_140119/gate3_long_pool/legal_layers.jsonl`
- key result: gate1 produced 24 legal layers, including 16 mutated legal layers; unique legal edge coverage reached 40/120.
- conclusion: degree-preserving mutations can add legal layers, but coverage remains far below full K16.

### Stage 6C.5A provenance audit

- command: `.venv/bin/python experiments/audit_legal_layer_provenance.py`
- output path: `outputs/legal_layer_pool/audit/legal_layer_provenance_summary.json`
- key result: known-good legal count 8; C63/C64 legal count 24; mutated legal count 16; unique legal edge count 40; no invalid legal layers.
- conclusion: legal layer provenance is clean; discrepancy came from saturation enumerating only K4 quotient matchings while mutated legal layers used non-K4 quotient profiles.

### Stage 6C.7 structural coverage upper bound

- command: `.venv/bin/python experiments/analyze_structural_coverage_upper_bound.py`
- output path: `outputs/legal_layer_pool/structural_coverage/summary.json`, `outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl`
- key result: structural reachable edge coverage is 80/120; planar structural reachable edge coverage is 76/120; 562 planar structural candidates.
- conclusion: structural enumeration can theoretically extend coverage, but routing legality remains the hard filter.

### Stage 6C.8 targeted routing

- command: `.venv/bin/python experiments/route_planar_structural_candidates.py --output-dir outputs/legal_layer_pool/structural_routing --sample-size 50 --config-name quick`
- output path: `outputs/legal_layer_pool/structural_routing/summary.json`
- key result: targeted planar structural candidates did not produce new legal layers.
- conclusion: simply routing high-priority planar structural candidates is not enough.

### Stage 6C.9 failure triage

- command: `.venv/bin/python experiments/diagnose_structural_routing_failures.py`
- output path: `outputs/legal_layer_pool/structural_routing_diagnostics/summary.json`, `outputs/legal_layer_pool/structural_routing_diagnostics/coverage_gap_summary.json`
- key result: failures localized to routing resource pressure rather than structural coverage alone.
- conclusion: next work had to focus on pin access, terminal stubs, and body-grid pressure rather than more random structures.

### Stage 6C.10 pin access

- command: `.venv/bin/python experiments/diagnose_pin_access_upgrade_effect.py`
- output path: `outputs/legal_layer_pool/pin_access_diagnostics/summary.json`
- key result: pin-access upgrade reached final candidates and gave average max subset after upgrade of 21, but dominant subtype stayed `D2: terminal_stub_still_bottleneck`.
- conclusion: pin access helped candidate availability but did not solve strict routing.

### Stage 6C.11 pin differential

- command: `.venv/bin/python experiments/route_planar_structural_candidates.py --output-dir outputs/legal_layer_pool/structural_routing_pin_access --pin-access-upgrade --sample-size 50 --config-name quick`
- output path: `outputs/legal_layer_pool/structural_routing_pin_access/summary.json`, `outputs/legal_layer_pool/pin_access_diagnostics/candidate_diff.jsonl`
- key result: pin-only changes did not increase legal edge coverage beyond 40/120.
- conclusion: terminal-local routing constraints remained the next bottleneck.

### Stage 6C.12 terminal stub compatibility

- command: `.venv/bin/python experiments/route_planar_structural_candidates.py --output-dir outputs/legal_layer_pool/structural_routing_terminal_patterns --pin-access-upgrade --terminal-stub-pattern-upgrade --sample-size 10 --config-name quick`
- output path: `outputs/legal_layer_pool/structural_routing_terminal_patterns/summary.json`
- key result: 10/10 tested candidates were locally terminal-stub feasible; legal layer count stayed 0; all failed with `TYPE D: grid_vertex_bottleneck`.
- conclusion: terminal-local compatibility is clear; remaining failure moved to global grid/vertex pressure.

### Stage 6C.13 body grid diagnosis

- command: `.venv/bin/python experiments/diagnose_global_body_grid_pressure.py`
- output path: `outputs/legal_layer_pool/body_grid_diagnostics/summary.json`
- key result: diagnosis type `GB1: body_grid_vertex_pressure` for 10/10 diagnosed candidates; top conflict type was `TERMINAL_TO_BODY_FUNNEL_HOTSPOT`.
- conclusion: current bottleneck is global body grid vertex pressure / funnel hotspot.

### Stage 6C.14 body-entry dispersion

- command: `.venv/bin/python experiments/route_planar_structural_candidates.py --output-dir outputs/legal_layer_pool/structural_routing_body_entry --pin-access-upgrade --terminal-stub-pattern-upgrade --body-entry-dispersion --sample-size 3 --config-name quick`
- output path: `outputs/legal_layer_pool/body_entry_diagnostics/summary.json`
- key result: local body-entry feasibility reached 3/3, but legal count stayed 0 and unique legal edge coverage stayed 40.
- conclusion: body-entry dispersion was retained locally but did not reduce downstream funnel hotspots enough.

### Stage 6C.15B pruning ablation

- command: `.venv/bin/python experiments/diagnose_candidate_retention_ablation.py --quick --output-dir outputs/legal_layer_pool/pruning_ablation`
- output path: `outputs/legal_layer_pool/pruning_ablation/summary.json`
- key result: 5 selected candidates across 5 configs all hit `DIAGNOSTIC_TIMEOUT: route_generation_or_solver_timeout`; small diagnostic run showed no legal layers and persistent grid vertex bottleneck.
- conclusion: Stage 6C.15B is complete but timeout-limited; next ablation must be runtime-aware.

## 4. Most Important Numbers

- known-good legal count: 8.
- mutated legal count: 16.
- unique legal edge coverage: 40/120.
- structural reachable: 80/120.
- planar structural reachable: 76/120.
- current bottleneck: global body grid vertex pressure / funnel hotspot.
- Stage 6C.15B timeout issue: full pruning ablation timed out during route generation or solver for all 5 sampled candidates/configs.

## 5. Current Key Output File Paths

- `outputs/legal_layer_pool/calibration/known_good_layers.jsonl`: exists.
- `outputs/overnight/gated_degree_preserving_smoke_20260706_140119/legal_layers.jsonl`: missing. Current observed legal path is `outputs/overnight/gated_degree_preserving_smoke_20260706_140119/gate3_long_pool/legal_layers.jsonl`.
- `outputs/overnight/gated_c64_smoke/legal_layers.jsonl`: exists.
- `outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl`: exists.
- `outputs/legal_layer_pool/structural_routing_terminal_patterns/failed_layers.jsonl`: exists.
- `outputs/legal_layer_pool/body_grid_diagnostics/summary.json`: exists.
- `outputs/legal_layer_pool/pruning_ablation/summary.json`: exists.

## 6. Current Related Code File Summary

- `k16_router/route_generation.py`: defines `CandidateRouteConfig`, `RouteOption`, route option generation, candidate pruning, and newer pin/stub/body-entry candidate families.
- `k16_router/cpsat_router.py`: builds and solves the CP-SAT route selection model, including port, grid edge, terminal stub, body grid, and grid vertex capacity constraints plus failure diagnostics.
- `k16_router/resources.py`: normalizes route records and builds grid edge / grid vertex resource usage maps for congestion and heatmap diagnostics.
- `k16_router/verifier.py`: strict route legality checks for layer solutions, conflicts, forbidden terminal regions, and resource-level validation.
- `k16_router/terminal_stub_compatibility.py`: extracts terminal escape signatures, generates terminal escape patterns, and analyzes local stub compatibility per terminal node.
- `k16_router/body_entry_compatibility.py`: extracts body-entry signatures, generates body-entry dispersion patterns, and detects local body-entry / funnel conflicts.
- `experiments/route_planar_structural_candidates.py`: targeted router for planar structural candidates; selects candidate samples, solves them, writes legal/failed/trial JSONL files, and updates coverage summaries.
- `experiments/diagnose_candidate_retention_ablation.py`: Stage 6C.15 pruning/candidate-retention ablation runner with timeout handling, config comparisons, retention stats, resource relaxation, and summary classification.
- `experiments/diagnose_global_body_grid_pressure.py`: diagnoses terminal-pattern failures as global body-grid pressure, classifies body vertex conflicts, funnel hotspots, and recommended next action.

## 7. Current Do Not Do

- Do not run 10 hours.
- Do not continue ROW_K4.
- Do not disable the strict verifier.
- Do not disable vertex capacity.
- Do not treat relaxed solutions as legal.
- Do not run random full K16 search.

## 8. Recommended Next Step

Stage 6C.15C Runtime-aware Candidate Retention Ablation.

Purpose: repeat the retention/pruning comparison with runtime-aware bounds so that the result distinguishes candidate-generation timeout from true routing infeasibility.
