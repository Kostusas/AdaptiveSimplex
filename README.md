# AdaptiveSimplex

AdaptiveSimplex is a header-only C++20 library for adaptive integration of
discontinuous or localized non-smooth functions on simplex meshes.

It is built for high-performance computing workflows where function or vertex
evaluation is expensive, and the important structure lives near an interface.
A typical example is a level-set or occupation integral:

$$
I = \int_\Omega g(x)\,\mathbf{1}_{\phi(x)\le \ell}\,dx,
$$

![Level-set comparison](docs/assets/level_set_comparison.gif)

Why AdaptiveSimplex?

- ⚡ **Low overhead**: mesh, cache, and cut-simplex bookkeeping stay near the
  microsecond scale in the supplied benchmarks, so expensive application work
  can dominate.

- 🎯 **Adaptive by target**: set an error target and refinement budget; the
  algorithm samples where the current estimator says more information is needed,
  instead of committing to a fixed tensor grid up front.

- 🔁 **Strong vertex reuse**: every evaluated vertex is stored in
  `VertexCache<T>`, so shared simplex vertices are reused instead of
  re-evaluated.

- 📈 **Incremental updates**: refinement updates the integral through local
  corrections, evaluating only newly introduced vertices and avoiding full
  recomputation.

- 🧵 **Parallel vertex evaluation**: missing vertices can be evaluated in
  parallel with OpenMP when available.

- ✂️ **Interface-aware simplex integration**: for level-set problems, each cut
  simplex contributes the clipped volume or barycentric moments implied by the
  vertex data.

## When To Use This

Good fits:

- discontinuous or non-smooth integrands with localized structure
- level-set-defined regions, cut cells, and occupation functions
- Fermi-sea or zero-temperature occupation calculations
- expensive vertex evaluations where reuse matters
- problems with a meaningful local error or interface indicator

Poor fits:

- smooth integrals

For smooth integrands, use standard quadrature methods, sparse grids, or even
uniform grids. They are usually simpler, faster, and more accurate for that
problem class.

## Quick Start: Level-Set Integral

This example integrates the occupied part of a rotated ellipse:

$$
\phi(x,y) \le 1.
$$

The example header defines the problem-specific pieces:

- `LevelSetIndicator2D`: evaluates the ellipse level value \(\phi(x,y)\)
- `LevelSetVertexValue`: stores per-vertex data in the cache
- `LevelSetIntegrand`: connects the level-set problem to the adaptive loop

The executable constructs the mesh, cache, integrand, and options explicitly:

```cpp
#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"
#include "adaptivesimplex_examples/level_set_function.h"

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;
namespace examples = adaptivesimplex::examples;

auto function = examples::LevelSetIndicator2D{};

// A 2D root mesh over [0, 1]^2, with a modest initial subdivision.
auto geometry = core::root_geometry(2, 2);

// Stores level values and payloads for vertices that have actually been
// evaluated. Reused vertices are fetched from this cache.
auto cache = core::VertexCache<examples::LevelSetVertexValue>{};

// The integrand owns no mesh data. It references the cache and carries the
// function object used when new vertices are requested.
auto integrand = examples::LevelSetIntegrand{cache, function};

auto options = adaptive::Options{
    .target_error = 5e-3,
    .max_refinements = 2048,
    .preview_depth = 2,
    .min_refinement_batch_size = 1,
    .max_refinement_batch_size = 4,
};

const auto result = adaptive::run(geometry, integrand, options);
```

The important data flow is:

1. `adaptive::run(...)` asks the mesh which vertices are missing.
2. `integrand.evaluate_vertex(...)` computes data for each missing vertex.
3. `VertexCache<T>` stores that data by `VertexId`.
4. `integrand.estimate_simplices(...)` computes simplex values and refinement
   indicators.
5. The adaptive loop refines high-priority simplices and repeats.

The integrand is ordinary user code. There is no base class: the adaptive loop
requires a small set of names and functions.

Required pieces:

- `using vertex_value_type = ...`

  The type stored for one evaluated vertex.

- `using value_type = ...`

  The type used for the integral value and error correction. This can be
  `double` or a small struct. It must support `+=` and `-=`.

- `cache()`

  Returns the `core::VertexCache<vertex_value_type>&` used by the adaptive loop.

- `zero_value()`

  Returns the additive zero for `value_type`.

- `error_norm(correction)`

  Converts the accumulated correction into one scalar stopping criterion.

- `evaluate_vertex(geometry, vertex_id)`

  Computes the vertex data for one missing vertex.

- `estimate_simplices(geometry, simplex_ids, preview_depth)`

  Returns one `adaptive::Estimate<value_type>` per simplex. Each estimate
  contains the simplex contribution, a signed correction, and a local refinement
  priority.

The level-set example uses this complete integrand shape:

```cpp
struct LevelSetVertexValue {
    double level_value = 0.0;
    double payload = 1.0;
};

struct LevelSetEstimateValue {
    double integral = 0.0;
    double interface_error = 0.0;

    LevelSetEstimateValue& operator+=(const LevelSetEstimateValue& other) {
        integral += other.integral;
        interface_error += other.interface_error;
        return *this;
    }

    LevelSetEstimateValue& operator-=(const LevelSetEstimateValue& other) {
        integral -= other.integral;
        interface_error -= other.interface_error;
        return *this;
    }
};

struct LevelSetIntegrand {
    using vertex_value_type = LevelSetVertexValue;
    using value_type = LevelSetEstimateValue;

    core::VertexCache<LevelSetVertexValue>& vertex_cache;
    LevelSetIndicator2D function;

    core::VertexCache<LevelSetVertexValue>& cache() {
        return vertex_cache;
    }

    LevelSetEstimateValue zero_value() const {
        return {};
    }

    double error_norm(LevelSetEstimateValue correction) const {
        return std::abs(correction.integral)
             + std::max(0.0, correction.interface_error);
    }

    LevelSetVertexValue evaluate_vertex(
        core::Geometry& geometry,
        core::VertexId vertex_id
    ) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        return {
            .level_value = function.level_value(point[0], point[1]),
            .payload = 1.0,
        };
    }

    double simplex_value(
        const core::Geometry& geometry,
        core::SimplexId simplex_id
    ) const {
        const auto moments = cut::simplex_moments(
            geometry,
            simplex_id,
            [&](core::VertexId vertex_id) {
                return vertex_cache.get(vertex_id).level_value;
            },
            cut::LevelOptions{.level = function.level()}
        );
        return moments.volume;
    }

    bool simplex_straddles_interface(
        const core::Geometry& geometry,
        core::SimplexId simplex_id
    ) const {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        double min_level_value =
            vertex_cache.get(simplex.vertex_ids.front()).level_value;
        double max_level_value = min_level_value;

        for (const auto vertex_id : simplex.vertex_ids) {
            const double level_value = vertex_cache.get(vertex_id).level_value;
            min_level_value = std::min(min_level_value, level_value);
            max_level_value = std::max(max_level_value, level_value);
        }

        return min_level_value <= function.level()
            && max_level_value >= function.level();
    }

    double interface_uncertainty(
        const core::Geometry& geometry,
        std::span<const core::SimplexId> simplex_ids
    ) const {
        double uncertainty = 0.0;
        for (const auto simplex_id : simplex_ids) {
            if (simplex_straddles_interface(geometry, simplex_id)) {
                uncertainty += geometry.simplices().simplex(simplex_id).volume;
            }
        }
        return uncertainty;
    }

    std::vector<adaptive::Estimate<value_type>> estimate_simplices(
        core::Geometry& geometry,
        std::span<const core::SimplexId> simplex_ids,
        std::uint32_t preview_depth
    ) const {
        std::vector<adaptive::Estimate<value_type>> estimates;
        estimates.reserve(simplex_ids.size());

        for (const auto simplex_id : simplex_ids) {
            const double coarse = simplex_value(geometry, simplex_id);

            double preview = 0.0;
            const auto preview_ids =
                geometry.preview_active(simplex_id, preview_depth);
            for (const auto preview_id : preview_ids) {
                preview += simplex_value(geometry, preview_id);
            }

            const double integral_correction = preview - coarse;
            const double interface_error =
                interface_uncertainty(geometry, preview_ids);

            estimates.push_back(adaptive::Estimate<value_type>{
                .value = {
                    .integral = preview,
                    .interface_error = interface_error,
                },
                .correction = {
                    .integral = integral_correction,
                    .interface_error = interface_error,
                },
                .indicator = std::abs(integral_correction) + interface_error,
            });
        }

        return estimates;
    }
};
```

The `adaptive::Estimate` fields mean:

- `value`: the simplex contribution used in the integral
- `correction`: the signed difference between preview and coarse values
- `indicator`: the local refinement priority

In this example the indicator combines the signed integral correction with an
interface term, so the algorithm still refines simplices cut by the level set
even when signed errors cancel.

See [examples/level_set_integral.cpp](examples/level_set_integral.cpp) for the
runnable example, and
[examples/common/adaptivesimplex_examples/level_set_function.h](examples/common/adaptivesimplex_examples/level_set_function.h)
for the problem-specific integrand.

## Why Cut-Simplex Moments?

Adaptive refinement decides *where* to refine. Cut-simplex moments decide
*what a simplex contributes* when a discontinuity crosses it.

For a level-set integral, simply averaging vertex indicator values is a poor
local quadrature rule: the function jumps across an interface. Instead,
AdaptiveSimplex linearly interpolates the level value on each simplex \(T\):

$$
\phi_h(x)=\sum_i\phi_i\lambda_i(x),
$$

clips the simplex to the occupied region

$$
T^-=\{x\in T:\phi_h(x)\le \ell\},
$$

and computes barycentric moments

$$
M_i=\int_{T^-}\lambda_i(x)\,dx.
$$

If the payload is also linearly interpolated,

$$
g_h(x)=\sum_i g_i\lambda_i(x),
$$

then the clipped contribution is

$$
I_T=\int_{T^-}g_h(x)\,dx=\sum_i g_iM_i.
$$

For an indicator-only volume calculation, the moment routine already returns
the occupied simplex volume. That is why the `simplex_value(...)` method above
returns `moments.volume`.

For a non-constant payload, use the barycentric moments to integrate the
linearly interpolated payload:

```cpp
double contribution = cut::integrate_simplex_linear(
    geometry,
    simplex_id,
    moments,
    [&](core::VertexId vertex_id) {
        return cache.get(vertex_id).payload;
    }
);
```

This is the main reason `adaptivesimplex::cut` exists: it turns a
level-set-defined discontinuity into a deterministic simplex contribution that
can be reused by the adaptive algorithm.

## Essential API Concepts

- `core::Geometry`

  Owns the dimension, dyadic vertices, active simplices, refinement, and simplex
  volumes. Create a basic domain with `core::root_geometry(dimension, depth)`.

- `core::VertexCache<T>`

  Stores user-defined vertex data keyed by `VertexId`. Missing vertices are
  evaluated once; reused vertices are not counted again as work.

- `Integrand`

  User-provided object that connects domain logic to the adaptive loop. It
  usually stores a reference to `VertexCache<T>` and any function/problem data
  needed to evaluate vertices and simplices.

- `evaluate_vertex(...)`

  Computes the cache value for one vertex. In a physics code, this is where an
  expensive Hamiltonian diagonalization or band calculation would usually live.

- `simplex_value(...)`

  Computes the domain-specific integral contribution for one simplex. For
  level-set integrals this usually calls `cut::simplex_moments(...)`.

- `estimate_simplices(...)`

  Returns one `adaptive::Estimate<T>` per simplex. This is where the integrand
  can compare a coarse value to preview-refined children and attach an
  interface/error indicator.

- `adaptive::Estimate<T>`

  Contains `value` for the simplex contribution, `correction` for the signed
  global error estimate, and `indicator` for local refinement priority. The
  correction and indicator do not need to be identical; interface uncertainty,
  Weyl bounds, or other domain scores often belong in `indicator`.

- `adaptive::Options`

  Controls stopping and refinement behavior: target error, maximum refinements,
  preview depth, and refinement batch size.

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
