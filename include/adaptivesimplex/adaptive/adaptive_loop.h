#pragma once

#include "adaptivesimplex/adaptive/evaluation.h"
#include "adaptivesimplex/adaptive/refinement_queue.h"
#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/core/geometry.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adaptivesimplex::adaptive {

template <class Integrand, class Observer>
auto run(core::Geometry& geometry, Integrand& integrand, Options options, Observer&& observer) {
    using IntegralValue = typename Integrand::integral_value_type;
    using StoppingGlobalError =
        std::remove_cvref_t<decltype(integrand.stopping_global_error())>;

    const auto preview_depth = options.preview_depth;
    auto remaining = options.max_refinements;
    auto queue = RefinementQueue{};
    auto result = IntegrationResult<IntegralValue>{};
    auto stopping_global_error = integrand.stopping_global_error();
    auto stopping_accumulator = stopping_global_error.template zero<IntegralValue>();
    auto active_estimates = std::unordered_map<core::SimplexId, IntegralValue>{};

    const auto store_estimate = [&](core::SimplexId simplex_id,
                                    SimplexEstimate<IntegralValue> estimate) {
        queue.push(simplex_id, estimate.refinement_score);
        auto local_estimate = preview_depth == 0 ? std::move(estimate.coarse)
                                                 : std::move(estimate.correction);
        stopping_global_error.template add_local_estimate<IntegralValue>(
            stopping_accumulator, local_estimate);
        active_estimates.emplace(simplex_id, std::move(local_estimate));
    };

    const auto active = geometry.simplices().active_simplices();
    const auto active_simplices = std::vector<core::SimplexId>(active.begin(), active.end());
    active_estimates.reserve(active_simplices.size());
    evaluate_vertices(geometry, integrand, active_simplices, preview_depth,
                      result.evaluations);
    for (const auto simplex_id : active_simplices) {
        auto estimate = integrand.estimate_simplex(geometry, simplex_id, preview_depth);
        result.integral += estimate.coarse;
        result.integral += estimate.correction;
        result.correction += estimate.correction;
        store_estimate(simplex_id, std::move(estimate));
    }

    result.stopping_error = stopping_global_error.template error<IntegralValue>(
        stopping_accumulator, result.correction);
    observer(StepEvent<IntegralValue>{
        .phase = StepPhase::initial,
        .step = 0,
        .evaluations = result.evaluations,
        .refinements = result.refinements,
        .stopping_error = result.stopping_error,
        .integral = result.integral,
        .correction = result.correction,
        .refined_parent_ids = {},
        .new_child_ids = {},
    });

    auto step = size_t{0};
    while (true) {
        if (result.stopping_error <= options.target_error) {
            result.converged = true;
            return result;
        }

        if (remaining == 0) {
            throw std::runtime_error("Adaptive simplex loop did not converge");
        }

        const auto parents = queue.select_for_reduction(
            result.stopping_error - options.target_error, remaining,
            options.min_refinement_batch_size, options.max_refinement_batch_size);
        if (parents.empty()) {
            throw std::runtime_error("Adaptive simplex loop did not converge");
        }

        for (const auto parent_id : parents) {
            const auto parent = active_estimates.find(parent_id);
            if (parent == active_estimates.end()) {
                throw std::runtime_error("Adaptive simplex loop: missing active estimate");
            }
            if (preview_depth == 0) {
                result.integral -= parent->second;
            } else {
                result.correction -= parent->second;
            }
            stopping_global_error.template remove_local_estimate<IntegralValue>(
                stopping_accumulator, parent->second);
            active_estimates.erase(parent);
        }

        const auto children = geometry.refine_active(parents, preview_depth);
        evaluate_vertices(geometry, integrand, children, preview_depth,
                          result.evaluations);
        for (const auto simplex_id : children) {
            auto estimate = integrand.estimate_simplex(geometry, simplex_id, preview_depth);
            if (preview_depth == 0) {
                result.integral += estimate.coarse;
            } else {
                result.integral += estimate.correction;
            }
            result.correction += estimate.correction;
            store_estimate(simplex_id, std::move(estimate));
        }

        const auto refined_count = static_cast<std::int64_t>(parents.size());
        result.refinements += refined_count;
        if (remaining > 0) {
            remaining -= refined_count;
            if (remaining < 0) {
                throw std::runtime_error("Adaptive simplex loop did not converge");
            }
        }

        result.stopping_error = stopping_global_error.template error<IntegralValue>(
            stopping_accumulator, result.correction);
        ++step;
        observer(StepEvent<IntegralValue>{
            .phase = StepPhase::refined,
            .step = step,
            .evaluations = result.evaluations,
            .refinements = result.refinements,
            .stopping_error = result.stopping_error,
            .integral = result.integral,
            .correction = result.correction,
            .refined_parent_ids = std::span<const core::SimplexId>(parents.data(), parents.size()),
            .new_child_ids = std::span<const core::SimplexId>(children.data(), children.size()),
        });
    }
}

template <class Integrand>
auto run(core::Geometry& geometry, Integrand& integrand, Options options) {
    const auto ignore_step = [](const auto&) {};
    return run(geometry, integrand, options, ignore_step);
}

} // namespace adaptivesimplex::adaptive
