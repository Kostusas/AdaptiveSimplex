# Benchmarks

AdaptiveSimplex includes benchmark executables for the intended level-set
workflow and for lower-level implementation diagnostics. The benchmarks emit
newline-delimited JSON, with one JSON object per run/configuration/repetition.

## Build

```bash
cmake -S . -B build/bench -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/bench
```

## Run

```bash
build/bench/adaptivesimplex_level_set_scaling_benchmark --repetitions 5
build/bench/adaptivesimplex_level_set_overhead_benchmark --repetitions 5
build/bench/adaptivesimplex_two_peak_benchmark --repetitions 5
build/bench/adaptivesimplex_grid_overhead_benchmark --repetitions 5
```

## Benchmark Cases

- `level_set_scaling`

  End-to-end adaptive cut-simplex integration in 2D and 3D over increasing
  refinement budgets. This benchmark exercises cached vertex evaluations,
  adaptive refinement, preview estimates, and `cut::simplex_moments(...)`.

- `level_set_overhead`

  Separates mesh construction/refinement, vertex-cache filling, and cut-simplex
  moment evaluation over increasingly refined 2D and 3D meshes.

- `two_peak`

  Smooth integrand diagnostic and counterexample. This is useful for checking
  that AdaptiveSimplex is not presented as a universal replacement for tensor
  grids or standard quadrature.

- `grid_overhead`

  Geometry-only uniform refinement diagnostic.

## Output Fields

Common fields include:

- `evaluations`: cumulative new vertex evaluations
- `cached_vertices`: number of entries stored in `VertexCache`
- `refinements`: number of adaptive simplex refinements
- `active_simplices`: current active simplex count
- `absolute_error`: true error for benchmark problems with analytic references

Level-set-specific fields include:

- `cut_calls`: calls to `cut::simplex_moments(...)`
- `ns_per_cut_call`: isolated cut-moment cost in the scaling benchmark
- `ns_per_cut_simplex`: isolated cut-moment cost in the overhead benchmark
- `ns_per_vertex_cache_fill`: vertex cache fill cost in the overhead benchmark

In these benchmarks, `cached_vertices` should usually match `evaluations`. In a real
application, the cost hidden behind each vertex evaluation may be much larger
than the toy level-set calculation used here.

## Interpreting Local Numbers

Run benchmarks on your own build and machine before quoting performance. On one
local run, the overhead benchmark reported roughly:

- vertex cache fill: `~0.4 us / vertex`
- cut-simplex moments: `~1-2 us / simplex`
- geometry refinement bookkeeping: `~7-10 us / active simplex` at the largest
  tested rows

These numbers are representative diagnostics, not performance guarantees.
