# AdaptiveSimplex

AdaptiveSimplex is a header-only C++20 library for adaptive simplex integration
of cached vertex data, with cut-simplex utilities for level-set and occupation
integrals.

![Level-set comparison](docs/assets/level_set_comparison.gif)

Built for integrals of the form

$$
I = \int_\Omega g(x)\,\mathbf{1}_{\phi(x)\le \ell}\,dx,
$$

where the hard part is resolving a localized interface without wasting
expensive vertex evaluations.

- 🔁 Reuses every evaluated vertex through `VertexCache<T>`
- ✂️ Integrates level-set cut simplices with barycentric moments
- 🎯 Refines near local error or interface indicators
- ⚙️ Keeps the adaptive loop generic: users provide the physics/domain logic
- 🚀 Low overhead in the supplied benchmarks: cut moments are about
  `1-2 us/simplex`, cache fill is about `0.4 us/vertex`, and geometry
  bookkeeping is single-digit to low-tens `us/simplex`
- 🧵 Supports OpenMP parallel missing-vertex evaluation when available

Orange marks AdaptiveSimplex refinement; cyan marks a trapezoidal tensor grid
using the same cumulative new function-evaluation budget.

## When To Use This

Good fits:

- level-set-defined regions
- discontinuous indicator functions
- cut-cell volume/area integration
- Fermi-sea or zero-temperature occupation calculations
- expensive vertex calculations where cache reuse matters

Poor fits:

- generic smooth low-dimensional quadrature
- cheap smooth integrands
- problems where tensor grids or sparse grids already converge cleanly
- interfaces not meaningfully represented by vertex-level data

## Quick Start: Level-Set Integral

The level-set example integrates the occupied part of a rotated ellipse,
defined by `level_value(x, y) <= 1`.

```cpp
namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;
namespace examples = adaptivesimplex::examples;

auto function = examples::LevelSetIndicator2D{};
auto geometry = examples::level_set_geometry();
auto cache = core::VertexCache<examples::LevelSetVertexValue>{};
auto integrand = examples::LevelSetIntegrand{cache, function};

const auto result =
    adaptive::run(geometry, integrand, examples::level_set_options());
```

The pieces are:

- `function` defines the level-set problem.
- `geometry` owns the adaptive simplex mesh.
- `cache` stores each vertex evaluation once.
- `integrand` tells the generic adaptive loop how to evaluate vertices, compute
  simplex contributions, estimate error, and choose refinement priority.

See [examples/level_set_integral.cpp](examples/level_set_integral.cpp) for the
complete runnable version.

## Cut-Simplex Moments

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

Users keep arbitrary cache value types and provide level values through an
accessor:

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

If the payload is just an indicator for the clipped region, the contribution is
already available as:

```cpp
double occupied_volume = moments.volume;
```

## Essential API Concepts

- `core::Geometry`

  Owns the dimension, dyadic vertices, active simplices, refinement, and simplex
  volumes.

- `core::VertexCache<T>`

  Stores user-defined vertex data keyed by `VertexId`. Missing vertices are
  evaluated once; reused vertices are not counted again as work.

- `Integrand`

  User-provided object that connects domain logic to the adaptive loop.

- `evaluate_vertex(...)`

  Computes the cache value for one vertex.

- `simplex_value(...)`

  Computes the domain-specific integral contribution for one simplex. For
  level-set integrals this usually calls `cut::simplex_moments(...)`.

- `estimate_simplices(...)`

  Returns one `adaptive::Estimate<T>` per simplex.

- `adaptive::Estimate<T>`

  Contains `value` for the simplex contribution, `correction` for the signed
  global error estimate, and `indicator` for local refinement priority. The
  correction and indicator do not need to be identical; interface uncertainty,
  Weyl bounds, or other domain scores often belong in `indicator`.

- `adaptive::run(...)`

  Evaluates missing vertices, updates estimates, refines high-priority
  simplices, and returns result value, work, and refinement counts.

## Library Targets

The package exports:

- `adaptivesimplex::core`
- `adaptivesimplex::cut`
- `adaptivesimplex::adaptive`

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

## Build And Use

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

## Smooth Counterexample

AdaptiveSimplex is not a smooth-quadrature silver bullet. The smooth two-peak
example is included because tensor grids can be competitive or better on cheap
smooth low-dimensional integrands.

![Smooth two-peak comparison](docs/assets/two_peak_comparison.gif)

## Benchmarks

The benchmark suite includes end-to-end adaptive level-set scaling, isolated
geometry/cache/cut overhead, a smooth two-peak diagnostic, and a geometry-only
refinement diagnostic.

Benchmark details and commands live in
[docs/benchmarks.md](docs/benchmarks.md).

## Documentation Tools

README animation regeneration instructions live in
[docs/animations.md](docs/animations.md).

## Development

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
