#include "tight_binding/adaptive_simplex.h"

#include "core/root_mesh.h"

#include <span>
#include <utility>
#include <vector>

namespace adaptivesimplex::tight_binding {

TightBindingAdaptiveSimplex::TightBindingAdaptiveSimplex(
    Provider provider,
    std::uint32_t root_level,
    double tol
)
    : geometry_(core::root_geometry(provider.ndim(), root_level)),
      provider_(std::move(provider)),
      ndof_(provider_.ndof()),
      spectral_bound_(provider_.spectral_bound()),
      cache_(),
      evaluator_(geometry_, cache_, ndof_, spectral_bound_, tol) {}

ChargeResult TightBindingAdaptiveSimplex::solve_charge(
    double filling,
    const ChargeOptions &options
) {
    auto evaluate_vertices = [this](
                                 core::Geometry &geometry,
                                 std::span<const core::VertexId> vertex_ids
                             ) {
        std::vector<Eigensystem> values;
        values.reserve(vertex_ids.size());
        for (const auto vertex_id : vertex_ids) {
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            values.push_back(provider_.evaluate(point));
        }
        return values;
    };
    ChargeIntegrator<Evaluator, Cache, decltype(evaluate_vertices)> charge(
        geometry_,
        evaluator_,
        cache_,
        evaluate_vertices
    );
    return charge.solve(filling, options);
}

::adaptivesimplex::charge::Result TightBindingAdaptiveSimplex::integrate_charge(
    double mu,
    const ::adaptivesimplex::charge::Options &options
) {
    auto evaluate_vertices = [this](
                                 core::Geometry &geometry,
                                 std::span<const core::VertexId> vertex_ids
                             ) {
        std::vector<Eigensystem> values;
        values.reserve(vertex_ids.size());
        for (const auto vertex_id : vertex_ids) {
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            values.push_back(provider_.evaluate(point));
        }
        return values;
    };
    return ::adaptivesimplex::charge::integrate(
        geometry_,
        cache_,
        evaluate_vertices,
        evaluator_,
        mu,
        options
    );
}

DensityResult TightBindingAdaptiveSimplex::integrate_density(
    double mu,
    const DensityComponents &components,
    const DensityOptions &options
) {
    auto evaluate_vertices = [this](
                                 core::Geometry &geometry,
                                 std::span<const core::VertexId> vertex_ids
                             ) {
        std::vector<Eigensystem> values;
        values.reserve(vertex_ids.size());
        for (const auto vertex_id : vertex_ids) {
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            values.push_back(provider_.evaluate(point));
        }
        return values;
    };
    DensityIntegrator<Evaluator> density(geometry_, evaluator_);
    return density.integrate(cache_, evaluate_vertices, mu, components, options);
}

}  // namespace adaptivesimplex::tight_binding
