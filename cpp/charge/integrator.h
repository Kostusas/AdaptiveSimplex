#pragma once

#include "adaptive/adaptive_loop.h"
#include "core/geometry.h"
#include "core/vertex_cache.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::charge {

struct Options {
    double atol = 1e-6;
    std::int64_t max_refinements = -1;
    std::uint32_t preview_depth = 1;
};

struct Result {
    double value = 0.0;
    double correction = 0.0;
    double error = 0.0;
    std::int64_t evaluator_evals = 0;
    std::int64_t refinements = 0;
    std::int64_t n_active_simplices = 0;
    std::int64_t n_active_vertices = 0;
    bool converged = false;
};

template <class Evaluator, class VertexEvaluator>
Result integrate(
    core::Geometry &geometry,
    core::VertexCache<typename Evaluator::value_type> &vertex_cache,
    VertexEvaluator evaluate_vertex,
    Evaluator &evaluator,
    double mu,
    const Options &options
) {
    using VertexValue = typename Evaluator::value_type;
    struct ChargeIntegrand {
        using vertex_value_type = VertexValue;
        using value_type = double;

        core::VertexCache<VertexValue> &vertex_cache;
        VertexEvaluator vertex_evaluator;
        Evaluator &simplex_evaluator;
        double mu;

        core::VertexCache<VertexValue> &cache() { return vertex_cache; }
        double zero_value() const { return 0.0; }
        double error_norm(double correction) const { return std::abs(correction); }

        VertexValue evaluate_vertex(
            core::Geometry &geometry,
            core::VertexId vertex_id
        ) {
            return vertex_evaluator(geometry, vertex_id);
        }

        std::vector<adaptive::Estimate<double>> estimate_simplices(
            core::Geometry &geometry,
            std::span<const core::SimplexId> simplex_ids,
            std::uint32_t preview_depth
        ) {
            std::vector<adaptive::Estimate<double>> estimates;
            estimates.reserve(simplex_ids.size());

            for (const auto simplex_id : simplex_ids) {
                const double coarse_value = charge(simplex_id);
                double preview_value = 0.0;
                for (const auto preview_id : geometry.preview_active(simplex_id, preview_depth)) {
                    preview_value += charge(preview_id);
                }

                const double correction = preview_value - coarse_value;
                estimates.push_back(adaptive::Estimate<double>{
                    .value = preview_value,
                    .correction = correction,
                    .indicator = std::abs(correction),
                });
            }
            return estimates;
        }

        double charge(core::SimplexId simplex_id) {
            double value = 0.0;
            double derivative = 0.0;
            bool derivative_exact = true;
            simplex_evaluator.evaluate_charge_simplex(
                simplex_id,
                mu,
                value,
                derivative,
                derivative_exact
            );
            return value;
        }
    };

    auto integrand = ChargeIntegrand{
        .vertex_cache = vertex_cache,
        .vertex_evaluator = evaluate_vertex,
        .simplex_evaluator = evaluator,
        .mu = mu,
    };
    const auto adaptive_result = adaptive::run(geometry, integrand, adaptive::Options{
        .target_error = options.atol,
        .max_refinements = options.max_refinements,
        .preview_depth = options.preview_depth,
    });

    Result result;
    result.value = adaptive_result.value;
    result.correction = adaptive_result.correction;
    result.error = adaptive_result.error_scalar;
    result.evaluator_evals = adaptive_result.work;
    result.refinements = adaptive_result.refinements;
    result.n_active_simplices = static_cast<std::int64_t>(geometry.simplices().n_active());
    result.n_active_vertices = static_cast<std::int64_t>(geometry.n_active_vertices());
    result.converged = adaptive_result.converged;
    return result;
}

}  // namespace adaptivesimplex::charge
