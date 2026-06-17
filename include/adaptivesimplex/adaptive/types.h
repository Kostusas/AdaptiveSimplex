#pragma once

#include "adaptivesimplex/core/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace adaptivesimplex::adaptive {

enum class StepPhase {
    initial,
    refined,
};

struct Options {
    double target_error = 0.0;
    std::int64_t max_refinements = 0;
    std::uint32_t preview_depth = 1;
    size_t min_refinement_batch_size = 1;
    size_t max_refinement_batch_size = 100;
};

template <class Value> struct Estimate {
    Value value;
    Value correction;
    double indicator = 0.0;
};

template <class Value> struct Result {
    Value value;
    Value correction;
    double error_scalar = 0.0;
    std::int64_t work = 0;
    std::int64_t refinements = 0;
    bool converged = false;
};

template <class Value> struct StepEvent {
    StepPhase phase = StepPhase::initial;
    size_t step = 0;
    std::int64_t work = 0;
    std::int64_t refinements = 0;
    double error_scalar = 0.0;
    const Value& value;
    const Value& correction;
    std::span<const core::SimplexId> refined_parent_ids;
    std::span<const core::SimplexId> new_child_ids;
};

} // namespace adaptivesimplex::adaptive
