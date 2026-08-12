#pragma once

#include "adaptivesimplex/core/types.h"

#include <algorithm>
#include <cmath>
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

template <class IntegralValue> struct SimplexEstimate {
    IntegralValue coarse;
    IntegralValue correction;
    double refinement_score = 0.0;
};

template <class IntegralValue> struct IntegrationResult {
    IntegralValue integral;
    IntegralValue correction;
    double stopping_error = 0.0;
    std::int64_t evaluations = 0;
    std::int64_t refinements = 0;
    bool converged = false;
};

struct empty_stopping_accumulator {};

struct signed_correction_error {
    template <class IntegralValue> using state_type = empty_stopping_accumulator;

    template <class IntegralValue> state_type<IntegralValue> zero() const {
        return {};
    }

    template <class IntegralValue>
    void add_local_estimate(state_type<IntegralValue>&, const IntegralValue&) const {}

    template <class IntegralValue>
    void remove_local_estimate(state_type<IntegralValue>&, const IntegralValue&) const {}

    template <class IntegralValue>
    double error(const state_type<IntegralValue>&,
                 const IntegralValue& global_correction) const {
        using std::abs;
        return static_cast<double>(abs(global_correction));
    }
};

struct unsigned_correction_error {
    template <class IntegralValue> using state_type = double;

    template <class IntegralValue> state_type<IntegralValue> zero() const {
        return 0.0;
    }

    template <class IntegralValue>
    void add_local_estimate(state_type<IntegralValue>& accumulator,
                            const IntegralValue& local_estimate) const {
        using std::abs;
        accumulator += static_cast<double>(abs(local_estimate));
    }

    template <class IntegralValue>
    void remove_local_estimate(state_type<IntegralValue>& accumulator,
                               const IntegralValue& local_estimate) const {
        using std::abs;
        accumulator -= static_cast<double>(abs(local_estimate));
    }

    template <class IntegralValue>
    double error(const state_type<IntegralValue>& accumulator,
                 const IntegralValue&) const {
        return std::max(0.0, accumulator);
    }
};

struct absolute_local_correction {
    template <class LocalEstimate> double operator()(const LocalEstimate& local) const {
        using std::abs;
        return static_cast<double>(abs(local.correction));
    }
};

template <class StoppingGlobalError = signed_correction_error,
          class RefinementScore = absolute_local_correction>
struct estimation_policies {
    StoppingGlobalError stopping_global_error{};
    RefinementScore refinement_score{};
};

// Clang before 17 does not synthesize aggregate deduction candidates.
template <class StoppingGlobalError, class RefinementScore>
estimation_policies(StoppingGlobalError, RefinementScore)
    -> estimation_policies<StoppingGlobalError, RefinementScore>;

template <class IntegralValue> struct StepEvent {
    StepPhase phase = StepPhase::initial;
    size_t step = 0;
    std::int64_t evaluations = 0;
    std::int64_t refinements = 0;
    double stopping_error = 0.0;
    const IntegralValue& integral;
    const IntegralValue& correction;
    std::span<const core::SimplexId> refined_parent_ids;
    std::span<const core::SimplexId> new_child_ids;
};

} // namespace adaptivesimplex::adaptive
