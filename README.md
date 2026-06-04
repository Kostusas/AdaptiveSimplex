# AdaptiveSimplex

AdaptiveSimplex is a small C++20 library for adaptive simplex integration.
It owns the generic mesh mechanics: dyadic vertices, simplex topology,
vertex-value caching, preview-based error correction, and adaptive refinement.

Domain code lives outside this repository. A downstream project provides an
integrand that evaluates vertices and estimates simplex contributions.

## Library Shape

- `adaptivesimplex::core`: geometry, root mesh construction, simplices,
  dyadic vertices, and `VertexCache<T>`.
- `adaptivesimplex::adaptive`: adaptive loop types, missing-vertex evaluation,
  refinement queue, `DenseValue<T>`, and `adaptive::run(...)`.

Public headers are under `include/adaptivesimplex`. The only compiled source is
the generic geometry implementation in `src/core`.

## Integrand Contract

```cpp
struct MyIntegrand {
    using vertex_value_type = ...;
    using value_type = ...;

    auto &cache();

    vertex_value_type evaluate_vertex(
        adaptivesimplex::core::Geometry &geometry,
        adaptivesimplex::core::VertexId vertex_id
    );

    std::vector<adaptivesimplex::adaptive::Estimate<value_type>> estimate_simplices(
        adaptivesimplex::core::Geometry &geometry,
        std::span<const adaptivesimplex::core::SimplexId> simplex_ids,
        std::uint32_t preview_depth
    );

    value_type zero_value() const;
    double error_norm(const value_type &correction) const;
};
```

The adaptive layer batches missing vertices, optionally evaluates them with
OpenMP, inserts them into the cache, and then asks the integrand to estimate
simplex values and corrections. Refinement batch options control how many
simplices are popped from the error queue at each adaptive step.

## Example Use

```cpp
namespace core = adaptivesimplex::core;
namespace adaptive = adaptivesimplex::adaptive;

auto geometry = core::root_geometry(1, 2);
auto cache = core::VertexCache<double>{};
auto integrand = MyIntegrand{cache};

auto result = adaptive::run(geometry, integrand, adaptive::Options{
    .target_error = 1e-6,
    .max_refinements = 1000,
    .preview_depth = 1,
    .min_refinement_batch_size = 1,
    .max_refinement_batch_size = 100,
});
```

See `examples/scalar_integral.cpp` and `examples/vector_integral.cpp` for
complete examples.

## Local Development

```bash
pixi install
pixi run test
```

The same flow without Pixi is:

```bash
cmake -S . -B build/local -DBUILD_TESTING=ON
cmake --build build/local
ctest --test-dir build/local --output-on-failure
```

OpenMP is optional. If CMake finds it, `adaptivesimplex::adaptive` links it and
the missing-vertex loop in `adaptive/evaluation.h` can run in parallel.
