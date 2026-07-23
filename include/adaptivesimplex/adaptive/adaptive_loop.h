#pragma once

#include "adaptivesimplex/adaptive/evaluation.h"
#include "adaptivesimplex/adaptive/refinement_queue.h"
#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/core/geometry.h"

#include <algorithm>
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
    using StoppingContribution =
        typename StoppingGlobalError::template state_type<IntegralValue>;

    struct StoredEstimate {
        SimplexEstimate<IntegralValue> estimate;
        StoppingContribution stopping_contribution;
    };

    const auto preview_depth = options.preview_depth;
    auto remaining = options.max_refinements;
    auto queue = RefinementQueue{};
    auto result = IntegrationResult<IntegralValue>{};
    auto stopping_global_error = integrand.stopping_global_error();
    auto stopping_state = stopping_global_error.template zero<IntegralValue>();
    auto active_estimates = std::unordered_map<core::SimplexId, StoredEstimate>{};

    const auto store_estimate = [&](core::SimplexId simplex_id,
                                    SimplexEstimate<IntegralValue> estimate) {
        auto stopping_contribution =
            stopping_global_error.template contribution<IntegralValue>(estimate);
        stopping_global_error.template add<IntegralValue>(stopping_state, stopping_contribution);
        queue.push(simplex_id, estimate.refinement_score);
        active_estimates.emplace(
            simplex_id,
            StoredEstimate{
                .estimate = std::move(estimate),
                .stopping_contribution = std::move(stopping_contribution),
            }
        );
    };

    const auto active = geometry.simplices().active_simplices();
    const auto active_simplices = std::vector<core::SimplexId>(active.begin(), active.end());
    active_estimates.reserve(active_simplices.size());
    for (size_t index = 0; const auto& estimate :
         estimate_simplices(geometry, integrand, active_simplices, preview_depth,
                            result.evaluations)) {
        result.integral += estimate.preview;
        result.correction += estimate.correction;
        store_estimate(active_simplices[index], estimate);
        ++index;
    }

    result.stopping_error = stopping_global_error.template error<IntegralValue>(stopping_state);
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
                result.integral -= parent->second.estimate.preview;
            }
            result.correction -= parent->second.estimate.correction;
            stopping_global_error.template remove<IntegralValue>(
                stopping_state,
                parent->second.stopping_contribution
            );
            active_estimates.erase(parent);
        }

        const auto children = geometry.refine_active(parents, preview_depth);
        for (size_t index = 0; const auto& estimate :
             estimate_simplices(geometry, integrand, children, preview_depth,
                                result.evaluations)) {
            if (preview_depth == 0) {
                result.integral += estimate.preview;
            } else {
                result.integral += estimate.correction;
            }
            result.correction += estimate.correction;
            store_estimate(children[index], estimate);
            ++index;
        }

        const auto refined_count = static_cast<std::int64_t>(parents.size());
        result.refinements += refined_count;
        if (remaining > 0) {
            remaining -= refined_count;
            if (remaining < 0) {
                throw std::runtime_error("Adaptive simplex loop did not converge");
            }
        }

        result.stopping_error =
            stopping_global_error.template error<IntegralValue>(stopping_state);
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
