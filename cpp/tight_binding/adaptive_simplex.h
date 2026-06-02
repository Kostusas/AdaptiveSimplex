#pragma once

#include "tight_binding/charge_integrator.h"
#include "tight_binding/density_components.h"
#include "tight_binding/density_integrator.h"
#include "core/geometry.h"
#include "tight_binding/simplex_evaluator.h"
#include "tight_binding/provider.h"
#include "core/vertex_cache.h"

namespace adaptivesimplex::tight_binding {

class TightBindingAdaptiveSimplex {
public:
    using Cache = core::VertexCache<TightBindingProvider>;
    using Evaluator = SimplexEvaluator<TightBindingProvider>;

    explicit TightBindingAdaptiveSimplex(
        TightBindingProvider provider,
        std::int64_t root_subcells_per_axis = 2,
        double tol = 1e-14
    );

    TightBindingAdaptiveSimplex(const TightBindingAdaptiveSimplex &) = delete;
    TightBindingAdaptiveSimplex &operator=(const TightBindingAdaptiveSimplex &) = delete;
    TightBindingAdaptiveSimplex(TightBindingAdaptiveSimplex &&) = delete;
    TightBindingAdaptiveSimplex &operator=(TightBindingAdaptiveSimplex &&) = delete;

    core::Geometry &geometry() noexcept { return geometry_; }
    const core::Geometry &geometry() const noexcept { return geometry_; }
    const Cache &cache() const noexcept { return cache_; }

    size_t n_leaves() const noexcept { return geometry_.n_active(); }
    size_t n_leaf_vertices() const { return geometry_.n_leaf_vertices(); }
    size_t cache_size() const noexcept { return cache_.size(); }

    ChargeResult solve_charge(double filling, const ChargeOptions &options);
    DensityResult integrate_density(
        double mu,
        const DensityComponents &components,
        const DensityOptions &options
    );

private:
    core::Geometry geometry_;
    size_t ndof_ = 0;
    double spectral_bound_ = 0.0;
    Cache cache_;
    Evaluator evaluator_;
};

}  // namespace adaptivesimplex::tight_binding
