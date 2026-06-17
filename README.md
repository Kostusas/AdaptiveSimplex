# AdaptiveSimplex

AdaptiveSimplex is a small header-only C++20 library for adaptive simplex
integration. It owns the generic mesh mechanics: dyadic vertices, simplex
topology, vertex-value caching, preview-based error correction, and adaptive
refinement.

Domain code lives outside the core library. A downstream project provides an
integrand that evaluates vertices and estimates simplex contributions.

## Library Shape

- `adaptivesimplex::core`: geometry, root mesh construction, simplices,
  dyadic vertices, and `VertexCache<T>`.
- `adaptivesimplex::adaptive`: adaptive loop types, missing-vertex evaluation,
  refinement queue, `DenseValue<T>`, and `adaptive::run(...)`.
- `adaptivesimplex::cut`: level-set cut-simplex moments for integrating
  linearly interpolated payloads over clipped simplex regions.

Public headers are under `include/adaptivesimplex`. The package exports
`adaptivesimplex::core` and `adaptivesimplex::adaptive`; OpenMP is optional.

Umbrella headers are available for convenience:

```cpp
#include <adaptivesimplex/core.h>
#include <adaptivesimplex/adaptive.h>
#include <adaptivesimplex/cut.h>
#include <adaptivesimplex/adaptivesimplex.h>
```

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

`adaptive::run` also has an observer overload for tracing:

```cpp
auto result = adaptive::run(geometry, integrand, options, [](const auto &event) {
    // event.step, event.value, event.error_scalar, event.new_child_ids, ...
});
```

See `examples/scalar_integral.cpp`, `examples/vector_integral.cpp`,
`examples/two_peak_integral.cpp`, and `examples/level_set_integral.cpp` for
complete examples.

## Comparison Animations

The level-set example shows the intended cut-simplex use case: a discontinuous
indicator with a curved interface. AdaptiveSimplex refines near the interface,
while the tensor grid advances by cumulative new function evaluations.

![Level-set comparison](docs/assets/level_set_comparison.gif)

The smooth two-peak example is a counterexample: for smooth functions, tensor
grids can be very competitive and AdaptiveSimplex is not automatically better.

![Smooth two-peak comparison](docs/assets/two_peak_comparison.gif)

## Using the Package

After installing AdaptiveSimplex:

```cmake
find_package(adaptivesimplex CONFIG REQUIRED)

add_executable(my_integrator main.cpp)
target_compile_features(my_integrator PRIVATE cxx_std_20)
target_link_libraries(my_integrator PRIVATE adaptivesimplex::adaptive)
```

With CMake `FetchContent`:

```cmake
include(FetchContent)

FetchContent_Declare(
  adaptivesimplex
  GIT_REPOSITORY <repository-url>
  GIT_TAG v0.1.0
)
FetchContent_MakeAvailable(adaptivesimplex)

target_link_libraries(my_integrator PRIVATE adaptivesimplex::adaptive)
```

When used as a subproject, tests and examples default to off. The main CMake
options are:

- `ADAPTIVESIMPLEX_BUILD_TESTING`
- `ADAPTIVESIMPLEX_BUILD_EXAMPLES`
- `ADAPTIVESIMPLEX_BUILD_BENCHMARKS`
- `ADAPTIVESIMPLEX_ENABLE_OPENMP`

## Local Development

```bash
pixi install
pixi run test
```

The same flow without Pixi is:

```bash
cmake -S . -B build/local \
  -DADAPTIVESIMPLEX_BUILD_TESTING=ON \
  -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON \
  -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/local
ctest --test-dir build/local --output-on-failure
```

OpenMP is optional. If CMake finds it and `ADAPTIVESIMPLEX_ENABLE_OPENMP` is on,
`adaptivesimplex::adaptive` links `OpenMP::OpenMP_CXX` and the missing-vertex
loop in `adaptive/evaluation.h` can run in parallel.

## Benchmarks

Build benchmarks with:

```bash
cmake -S . -B build/bench -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/bench
```

Run the two dependency-free benchmark executables:

```bash
build/bench/adaptivesimplex_two_peak_benchmark --repetitions 5
build/bench/adaptivesimplex_grid_overhead_benchmark --repetitions 5
```

Both emit newline-delimited JSON. The two-peak benchmark measures full adaptive
integration throughput and error. The grid-overhead benchmark measures root mesh
construction plus deterministic refinement overhead without expensive integrand
work.

## Visualization

The README GIFs are committed under `docs/assets/`. Regenerate them with:

```bash
cmake -S . -B build/viz -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON
cmake --build build/viz --target adaptivesimplex_readme_comparison_frames

build/viz/adaptivesimplex_readme_comparison_frames \
  --case level-set \
  --output-dir docs/generated/level_set_frames

build/viz/adaptivesimplex_readme_comparison_frames \
  --case two-peak \
  --output-dir docs/generated/two_peak_frames

mkdir -p docs/assets

ffmpeg -y -framerate 12 \
  -i docs/generated/level_set_frames/frame_%04d.ppm \
  -vf "palettegen" \
  docs/generated/level_set_palette.png

ffmpeg -y -framerate 12 \
  -i docs/generated/level_set_frames/frame_%04d.ppm \
  -i docs/generated/level_set_palette.png \
  -lavfi "paletteuse" \
  docs/assets/level_set_comparison.gif

ffmpeg -y -framerate 12 \
  -i docs/generated/two_peak_frames/frame_%04d.ppm \
  -vf "palettegen" \
  docs/generated/two_peak_palette.png

ffmpeg -y -framerate 12 \
  -i docs/generated/two_peak_frames/frame_%04d.ppm \
  -i docs/generated/two_peak_palette.png \
  -lavfi "paletteuse" \
  docs/assets/two_peak_comparison.gif
```

The raw frames and palettes under `docs/generated/` are generated artifacts and
are ignored by git.

The older visualization examples still write self-contained HTML files with
interactive controls:

```bash
cmake -S . -B build/viz -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON
cmake --build build/viz --target adaptivesimplex_two_peak_visualization
cmake --build build/viz --target adaptivesimplex_level_set_visualization

build/viz/adaptivesimplex_two_peak_visualization --output two_peak_visualization.html
build/viz/adaptivesimplex_level_set_visualization --output level_set_visualization.html
```

Open the generated HTML files in a browser. `two_peak_visualization.html`
demonstrates a smooth case where uniform tensor grids can be very competitive.
`level_set_visualization.html` demonstrates a discontinuous level-set case where
adaptive refinement should concentrate near the interface. The generated files
are output artifacts and are not intended to be committed.
