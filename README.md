# AdaptiveSimplex

AdaptiveSimplex is a header-only C++20 library for adaptive simplex integration
of cached vertex data, with utilities for cut-simplex level-set integrals.

![Level-set comparison](docs/assets/level_set_comparison.gif)

The animation shows the intended use case: integration over a discontinuous
level-set region. AdaptiveSimplex refines near the interface, while the tensor
grid advances by cumulative new function evaluations. Orange marks the
AdaptiveSimplex mesh and error curve; cyan marks the trapezoidal grid and its
error curve.

## Problem Class

The motivating problem is not generic smooth quadrature. It is integration over
regions or occupations defined by a scalar level set:

$$
I = \int_\Omega g(x)\,\mathbf{1}_{\phi(x)\le \ell}\,dx.
$$

On a simplex \(T\), AdaptiveSimplex approximates the level value and payload
from vertex data:

$$
\phi_h(x)=\sum_i\phi_i\lambda_i(x),
\qquad
g_h(x)=\sum_i g_i\lambda_i(x).
$$

The clipped region is:

$$
T^-=\{x\in T:\phi_h(x)\le \ell\}.
$$

The cut utility computes barycentric moments:

$$
M_i=\int_{T^-}\lambda_i(x)\,dx,
\qquad
I_T=\sum_i g_iM_i.
$$

This is intended for problems such as Fermi-sea or zero-temperature occupation
integrals, cut-cell volume/area calculations, discontinuous level-set
indicators, and expensive vertex-evaluation workflows where cache reuse matters.

## When To Use This

Good fits:

- discontinuous or non-smooth integrands localized around interfaces
- regions defined by a level-set condition
- simplex or cut-cell formulations
- expensive vertex evaluations where already-sampled vertices should be reused
- local refinement indicators based on interface uncertainty, spectral bounds,
  or other vertex-level information

Poor fits:

- generic smooth low-dimensional integrals
- cases where tensor grids, sparse grids, or standard quadrature already
  converge cleanly
- problems where the discontinuity/interface cannot be represented usefully
  through vertex-level data
- very cheap smooth integrands where adaptive bookkeeping costs dominate

## Library Shape

The package exports three CMake targets:

- `adaptivesimplex::core`: geometry, root mesh construction, simplices, dyadic
  vertices, and `VertexCache<T>`
- `adaptivesimplex::cut`: level-set cut-simplex moments for integrating
  linearly interpolated payloads over clipped simplex regions
- `adaptivesimplex::adaptive`: adaptive loop types, missing-vertex evaluation,
  refinement queue, `DenseValue<T>`, and `adaptive::run(...)`

The adaptive layer depends on `core`, but it does not depend on `cut`. Link
`adaptivesimplex::cut` when your code directly includes or uses the cut-simplex
utility.

Public headers are under `include/adaptivesimplex`:

```cpp
#include <adaptivesimplex/core.h>
#include <adaptivesimplex/cut.h>
#include <adaptivesimplex/adaptive.h>
#include <adaptivesimplex/adaptivesimplex.h>
```

## Minimal Level-Set Example

For a simplex already present in a `core::Geometry`, users can keep any
application-specific cache value type and provide level values with an accessor:

```cpp
namespace core = adaptivesimplex::core;
namespace cut = adaptivesimplex::cut;

auto moments = cut::simplex_moments(
    geometry,
    simplex_id,
    [&](core::VertexId vertex_id) {
        return cache.get(vertex_id).level_value;
    },
    cut::LevelOptions{.level = 1.0}
);

double contribution = cut::integrate_simplex_linear(
    geometry,
    simplex_id,
    moments,
    [&](core::VertexId vertex_id) {
        return cache.get(vertex_id).payload;
    }
);
```

If the payload is the indicator itself, the clipped volume is already available:

```cpp
double occupied_volume = moments.volume;
```

See `examples/level_set_integral.cpp` for a complete adaptive level-set
example. The canonical reusable problem definition lives in
`examples/common/adaptivesimplex_examples/level_set_function.h`.

## Integrand Contract

AdaptiveSimplex keeps the adaptive loop generic. Domain code provides an
integrand with this shape:

```cpp
struct MyIntegrand {
    using vertex_value_type = ...;
    using value_type = ...;

    auto& cache();

    vertex_value_type evaluate_vertex(
        adaptivesimplex::core::Geometry& geometry,
        adaptivesimplex::core::VertexId vertex_id
    );

    std::vector<adaptivesimplex::adaptive::Estimate<value_type>> estimate_simplices(
        adaptivesimplex::core::Geometry& geometry,
        std::span<const adaptivesimplex::core::SimplexId> simplex_ids,
        std::uint32_t preview_depth
    );

    value_type zero_value() const;
    double error_norm(const value_type& correction) const;
};
```

Each `adaptive::Estimate<T>` contains a simplex value, a signed correction, and
a local marking indicator. The correction contributes to the global estimated
error through `error_norm(...)`. The indicator decides refinement priority. They
do not need to be identical: for level-set or Fermi-surface problems, Weyl
bounds, interface uncertainty, or other domain-specific scores usually belong in
the indicator even when the signed correction is small.

`adaptive::run(...)` evaluates missing vertices, inserts them into
`VertexCache<T>`, asks the integrand for simplex estimates, and refines the
highest-priority simplices until the requested stopping criteria are met.

## Smooth Counterexample

The smooth two-peak case is intentionally included as a limitation: for smooth
low-dimensional integrands, tensor grids can be competitive or better.

![Smooth two-peak comparison](docs/assets/two_peak_comparison.gif)

## Package Use

After installing AdaptiveSimplex:

```cmake
find_package(adaptivesimplex CONFIG REQUIRED)

add_executable(my_integrator main.cpp)
target_compile_features(my_integrator PRIVATE cxx_std_20)
target_link_libraries(my_integrator PRIVATE adaptivesimplex::adaptive)
```

If your code uses cut-simplex moments directly:

```cmake
target_link_libraries(
  my_integrator PRIVATE
  adaptivesimplex::cut
  adaptivesimplex::adaptive
)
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

When used as a subproject, tests, examples, benchmarks, and documentation tools
default to off. Main CMake options:

- `ADAPTIVESIMPLEX_BUILD_TESTING`
- `ADAPTIVESIMPLEX_BUILD_EXAMPLES`
- `ADAPTIVESIMPLEX_BUILD_BENCHMARKS`
- `ADAPTIVESIMPLEX_BUILD_DOC_TOOLS`
- `ADAPTIVESIMPLEX_ENABLE_OPENMP`

## Examples

User-facing examples:

- `examples/level_set_integral.cpp`: adaptive integration of a level-set
  indicator using `adaptivesimplex::cut`
- `examples/two_peak_integral.cpp`: smooth two-peak integral, useful as a
  counterexample where tensor grids can be competitive
- `examples/scalar_integral.cpp`: minimal scalar integrand contract
- `examples/vector_integral.cpp`: vector-valued result type

Build and run examples:

```bash
cmake -S . -B build/examples -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON
cmake --build build/examples

build/examples/adaptivesimplex_level_set_integral
build/examples/adaptivesimplex_two_peak_integral
```

## Development

This project has no Python or runtime dependency. Direct CMake commands are the
canonical development workflow:

```bash
cmake -S . -B build/local \
  -DADAPTIVESIMPLEX_BUILD_TESTING=ON \
  -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON \
  -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/local
ctest --test-dir build/local --output-on-failure
```

CI runs the package check on Ubuntu GCC, Ubuntu Clang, and macOS Clang. The
package check builds tests/examples/benchmarks, runs the tests, smoke-runs the
benchmarks, installs the package, and builds a downstream package consumer.

OpenMP is optional. If CMake finds it and `ADAPTIVESIMPLEX_ENABLE_OPENMP` is on,
`adaptivesimplex::adaptive` links `OpenMP::OpenMP_CXX` and the missing-vertex
loop in `adaptive/evaluation.h` can run in parallel.

## Benchmarks

```bash
cmake -S . -B build/bench -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/bench

build/bench/adaptivesimplex_level_set_scaling_benchmark --repetitions 5
build/bench/adaptivesimplex_level_set_overhead_benchmark --repetitions 5
build/bench/adaptivesimplex_two_peak_benchmark --repetitions 5
build/bench/adaptivesimplex_grid_overhead_benchmark --repetitions 5
```

Benchmark executables emit newline-delimited JSON:

- `level_set_scaling`: end-to-end adaptive cut-simplex integration in 2D and
  3D over increasing refinement budgets
- `level_set_overhead`: geometry construction, vertex-cache filling, and
  cut-simplex moment cost over increasing 2D and 3D mesh sizes
- `two_peak`: smooth counterexample smoke benchmark
- `grid_overhead`: geometry-only uniform refinement diagnostic

## Regenerating README Animations

The README GIFs are committed under `docs/assets/`. The normal examples own the
mathematical problem definitions, while `docs/tools/readme_comparison_frames.cpp`
only renders documentation frames from those shared examples.

Regenerate README animations with:

```bash
cmake -S . -B build/docs -DADAPTIVESIMPLEX_BUILD_DOC_TOOLS=ON
cmake --build build/docs --target adaptivesimplex_readme_comparison_frames

build/docs/adaptivesimplex_readme_comparison_frames \
  --case level-set \
  --output-dir docs/generated/level_set_frames

build/docs/adaptivesimplex_readme_comparison_frames \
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

Raw frames and palettes under `docs/generated/` are generated artifacts and are
ignored by git. The GIFs under `docs/assets/` are intended to be committed.
