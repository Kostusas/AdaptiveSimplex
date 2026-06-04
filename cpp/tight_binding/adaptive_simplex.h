#pragma once

#include "charge/integrator.h"
#include "core/geometry.h"
#include "core/vertex_cache.h"
#include "tight_binding/charge_integrator.h"
#include "tight_binding/density_components.h"
#include "tight_binding/density_integrator.h"
#include "tight_binding/provider.h"
#include "tight_binding/simplex_evaluator.h"
#include "tight_binding/types.h"

#include <cstddef>
#include <cstdint>

namespace adaptivesimplex::tight_binding {

class TightBindingAdaptiveSimplex {
public:
    using Provider = TightBindingProvider;
    using Cache = core::VertexCache<Eigensystem>;
    using Evaluator = SimplexEvaluator;

    explicit TightBindingAdaptiveSimplex(
        Provider provider,
        std::uint32_t root_level = 1,
        double tol = 1e-14
    );

    TightBindingAdaptiveSimplex(const TightBindingAdaptiveSimplex &) = delete;
    TightBindingAdaptiveSimplex &operator=(const TightBindingAdaptiveSimplex &) = delete;
    TightBindingAdaptiveSimplex(TightBindingAdaptiveSimplex &&) = delete;
    TightBindingAdaptiveSimplex &operator=(TightBindingAdaptiveSimplex &&) = delete;

    core::Geometry &geometry() noexcept { return geometry_; }
    const core::Geometry &geometry() const noexcept { return geometry_; }
    const Cache &cache() const noexcept { return cache_; }

    size_t n_active_simplices() const noexcept { return geometry_.simplices().n_active(); }
    size_t n_active_vertices() const { return geometry_.n_active_vertices(); }
    size_t cache_size() const noexcept { return cache_.size(); }

    ChargeResult solve_charge(double filling, const ChargeOptions &options);
    ::adaptivesimplex::charge::Result integrate_charge(
        double mu,
        const ::adaptivesimplex::charge::Options &options
    );
    DensityResult integrate_density(
        double mu,
        const DensityComponents &components,
        const DensityOptions &options
    );

private:
    core::Geometry geometry_;
    Provider provider_;
    size_t ndof_ = 0;
    double spectral_bound_ = 0.0;
    Cache cache_;
    Evaluator evaluator_;
};

}  // namespace adaptivesimplex::tight_binding
