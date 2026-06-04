#pragma once

#include "adaptive/adaptive_loop.h"
#include "adaptive/dense_value.h"
#include "core/geometry.h"
#include "core/vertex_cache.h"
#include "tight_binding/density_components.h"
#include "tight_binding/types.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace adaptivesimplex::tight_binding {

template <class Evaluator>
class DensityIntegrator {
public:
    DensityIntegrator(core::Geometry &geometry, Evaluator &evaluator)
        : geometry_(geometry), evaluator_(evaluator) {}

    template <class VertexEvaluator>
    DensityResult integrate(
        core::VertexCache<typename Evaluator::value_type> &vertex_cache,
        VertexEvaluator evaluate_vertex,
        double mu,
        const DensityComponents &components,
        const DensityOptions &options
    ) {
        using VertexValue = typename Evaluator::value_type;
        using Value = adaptive::DenseValue<std::complex<double>>;
        struct DensityIntegrand {
            using vertex_value_type = VertexValue;
            using value_type = Value;

            core::VertexCache<VertexValue> &vertex_cache;
            VertexEvaluator vertex_evaluator;
            Evaluator &simplex_evaluator;
            double mu;
            const DensityComponents &components;

            core::VertexCache<VertexValue> &cache() { return vertex_cache; }
            Value zero_value() const { return Value(components.component_count()); }
            double error_norm(const Value &correction) const { return correction.max_abs(); }

            VertexValue evaluate_vertex(
                core::Geometry &geometry,
                core::VertexId vertex_id
            ) {
                return vertex_evaluator(geometry, vertex_id);
            }

            std::vector<adaptive::Estimate<Value>> estimate_simplices(
                core::Geometry &geometry,
                std::span<const core::SimplexId> simplex_ids,
                std::uint32_t preview_depth
            ) {
                std::vector<adaptive::Estimate<Value>> estimates;
                estimates.reserve(simplex_ids.size());

                for (const auto simplex_id : simplex_ids) {
                    const auto coarse =
                        simplex_evaluator.evaluate_density_simplex(simplex_id, mu, components);
                    auto preview_sum = zero_value();
                    for (const auto preview_id : geometry.preview_active(simplex_id, preview_depth)) {
                        const auto preview =
                            simplex_evaluator.evaluate_density_simplex(preview_id, mu, components);
                        for (size_t comp = 0; comp < components.component_count(); ++comp) {
                            preview_sum[comp] += preview.estimate[comp];
                        }
                    }

                    auto correction = zero_value();
                    for (size_t comp = 0; comp < components.component_count(); ++comp) {
                        correction[comp] = preview_sum[comp] - coarse.estimate[comp];
                    }
                    const double indicator = error_norm(correction);
                    estimates.push_back(adaptive::Estimate<Value>{
                        .value = std::move(preview_sum),
                        .correction = std::move(correction),
                        .indicator = indicator,
                    });
                }
                return estimates;
            }
        };

        auto integrand = DensityIntegrand{
            .vertex_cache = vertex_cache,
            .vertex_evaluator = evaluate_vertex,
            .simplex_evaluator = evaluator_,
            .mu = mu,
            .components = components,
        };
        const auto adaptive_result = adaptive::run(geometry_, integrand, adaptive::Options{
            .target_error = options.density_atol,
            .max_refinements = options.max_refinements,
            .preview_depth = options.preview_depth,
        });

        DensityResult result;
        result.estimate = adaptive_result.value.values();
        result.error_vector.assign(components.component_count(), 0.0);
        for (size_t comp = 0; comp < components.component_count(); ++comp) {
            result.error_vector[comp] = std::abs(adaptive_result.correction[comp]);
        }
        result.error_scalar = adaptive_result.error_scalar;
        result.evaluator_evals = adaptive_result.work;
        result.refinements = adaptive_result.refinements;
        result.n_active_simplices = static_cast<std::int64_t>(geometry_.simplices().n_active());
        result.n_active_vertices = static_cast<std::int64_t>(geometry_.n_active_vertices());
        result.converged = adaptive_result.converged;
        return result;
    }

private:
    core::Geometry &geometry_;
    Evaluator &evaluator_;
};

}  // namespace adaptivesimplex::tight_binding
