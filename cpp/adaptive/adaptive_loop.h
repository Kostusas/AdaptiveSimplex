#pragma once

#include "adaptive/refinement_queue.h"
#include "core/geometry.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace adaptivesimplex::adaptive {

struct AdaptiveLoopOptions {
    double target_error = 0.0;
    std::int64_t max_refinements = 0;
    std::uint32_t preview_depth = 1;
};

template <class Value>
struct SimplexContribution {
    Value value;
    Value signed_error;
    double error = 0.0;
    std::int64_t work = 0;
};

template <class Value>
struct AdaptiveLoopResult {
    Value value;
    Value signed_error;
    double error_scalar = 0.0;
    std::int64_t work = 0;
    std::int64_t refinements = 0;
    bool converged = false;
};

template <class Problem>
auto refine_to_target(
    core::Geometry &geometry,
    Problem &problem,
    AdaptiveLoopOptions options
) {
    using Value = typename Problem::value_type;

    AdaptiveLoopResult<Value> result;
    result.value = problem.zero();
    result.signed_error = problem.zero();

    RefinementQueue queue;
    const auto preview_depth = std::max<std::uint32_t>(options.preview_depth, 1);
    auto remaining = options.max_refinements;
    std::unordered_map<core::SimplexId, SimplexContribution<Value>> active_contributions;

    for (const auto simplex_id : geometry.simplices().active_simplices()) {
        const auto simplex = problem.estimate_simplex(simplex_id, preview_depth);
        problem.add_to(result.value, simplex.value);
        problem.add_to(result.signed_error, simplex.signed_error);
        queue.push(simplex_id, simplex.error);
        result.work += simplex.work;
        active_contributions.emplace(simplex_id, simplex);
    }

    while (true) {
        result.error_scalar = problem.error_scalar(result.signed_error);
        if (result.error_scalar <= options.target_error) {
            result.converged = true;
            return result;
        }
        if (remaining == 0) {
            throw std::runtime_error("Adaptive simplex loop did not converge");
        }

        const auto selected = queue.select_for_reduction(
            result.error_scalar - options.target_error,
            remaining
        );
        if (selected.empty()) {
            throw std::runtime_error("Adaptive simplex loop did not converge");
        }

        for (const auto simplex_id : selected) {
            const auto active = active_contributions.find(simplex_id);
            if (active == active_contributions.end()) {
                throw std::runtime_error("Adaptive simplex loop selected an inactive simplex");
            }
            problem.add_to(result.value, active->second.signed_error);
            problem.subtract_from(result.signed_error, active->second.signed_error);
            active_contributions.erase(active);
        }

        const auto replacements = geometry.refine_active(selected, preview_depth);
        const auto refined_count = static_cast<std::int64_t>(selected.size());
        result.refinements += refined_count;
        if (remaining > 0) {
            remaining -= refined_count;
            if (remaining < 0) {
                throw std::runtime_error("Adaptive simplex loop did not converge");
            }
        }

        for (const auto simplex_id : replacements) {
            const auto simplex = problem.estimate_simplex(simplex_id, preview_depth);
            problem.add_to(result.signed_error, simplex.signed_error);
            queue.push(simplex_id, simplex.error);
            result.work += simplex.work;
            active_contributions.emplace(simplex_id, simplex);
        }
    }
}

}  // namespace adaptivesimplex::adaptive
