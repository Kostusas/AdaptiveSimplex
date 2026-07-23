#pragma once

#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/core/geometry.h"

#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace adaptivesimplex::adaptive {

template <class IntegralValue, class Cache>
struct SimplexEstimateContext {
    const core::Geometry& geometry;
    core::SimplexId simplex_id = 0;
    std::span<const core::SimplexId> preview_ids;
    const Cache& cache;
    const IntegralValue& coarse;
    const IntegralValue& preview;
    const IntegralValue& correction;
};

template <class Cache, class VertexEvaluator, class SimplexRule, class Policies>
class SimplexIntegrand {
  public:
    using vertex_value_type =
        std::invoke_result_t<const VertexEvaluator&, std::span<const double>>;
    using integral_value_type =
        std::invoke_result_t<const SimplexRule&, const core::Geometry&, core::SimplexId, Cache&>;

    SimplexIntegrand(Cache& vertex_cache, VertexEvaluator vertex_evaluator,
                     SimplexRule simplex_rule, Policies policies)
        : vertex_cache_(vertex_cache),
          vertex_evaluator_(std::move(vertex_evaluator)),
          simplex_rule_(std::move(simplex_rule)),
          policies_(std::move(policies)) {}

    Cache& cache() {
        return vertex_cache_;
    }

    auto stopping_global_error() const {
        return policies_.stopping_global_error;
    }

    vertex_value_type evaluate_vertex(core::Geometry& geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        return std::invoke(vertex_evaluator_,
                           std::span<const double>(point.data(), point.size()));
    }

    integral_value_type simplex_contribution(const core::Geometry& geometry,
                                             core::SimplexId simplex_id) const {
        return std::invoke(simplex_rule_, geometry, simplex_id, vertex_cache_);
    }

    std::vector<SimplexEstimate<integral_value_type>>
    estimate_simplices(core::Geometry& geometry, std::span<const core::SimplexId> simplex_ids,
                       std::uint32_t preview_depth) const {
        std::vector<SimplexEstimate<integral_value_type>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            auto coarse = simplex_contribution(geometry, simplex_id);
            auto preview = integral_value_type{};
            const auto preview_ids = geometry.preview_active(simplex_id, preview_depth);
            if (preview_depth == 0) {
                preview += coarse;
            } else {
                for (const auto preview_id : preview_ids) {
                    preview += simplex_contribution(geometry, preview_id);
                }
            }

            auto correction = preview;
            correction -= coarse;
            const auto context = SimplexEstimateContext<integral_value_type, Cache>{
                .geometry = geometry,
                .simplex_id = simplex_id,
                .preview_ids = std::span<const core::SimplexId>(preview_ids.data(),
                                                                preview_ids.size()),
                .cache = vertex_cache_,
                .coarse = coarse,
                .preview = preview,
                .correction = correction,
            };
            const double refinement_score =
                static_cast<double>(std::invoke(policies_.refinement_score, context));

            estimates.push_back(SimplexEstimate<integral_value_type>{
                .coarse = std::move(coarse),
                .preview = std::move(preview),
                .correction = std::move(correction),
                .refinement_score = refinement_score,
            });
        }
        return estimates;
    }

  private:
    Cache& vertex_cache_;
    VertexEvaluator vertex_evaluator_;
    SimplexRule simplex_rule_;
    Policies policies_;
};

template <class Cache, class VertexEvaluator, class SimplexRule, class Policies>
auto simplex_integrand(Cache& cache, VertexEvaluator vertex_evaluator, SimplexRule simplex_rule,
                       Policies policies) {
    return SimplexIntegrand<Cache, std::decay_t<VertexEvaluator>, std::decay_t<SimplexRule>,
                            std::decay_t<Policies>>{
        cache,
        std::move(vertex_evaluator),
        std::move(simplex_rule),
        std::move(policies),
    };
}

template <class Cache, class VertexEvaluator, class SimplexRule>
auto simplex_integrand(Cache& cache, VertexEvaluator vertex_evaluator, SimplexRule simplex_rule) {
    return simplex_integrand(
        cache,
        std::move(vertex_evaluator),
        std::move(simplex_rule),
        estimation_policies<>{}
    );
}

}  // namespace adaptivesimplex::adaptive
