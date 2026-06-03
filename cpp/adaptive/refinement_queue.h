#pragma once

#include "core/types.h"

#include <cstdint>
#include <queue>
#include <vector>

namespace adaptivesimplex::adaptive {

struct RefinementCandidate {
    double error = 0.0;
    core::SimplexId simplex_id = 0;

    bool operator<(const RefinementCandidate &other) const noexcept {
        return error < other.error;
    }
};

class RefinementQueue {
public:
    void push(core::SimplexId simplex_id, double error) {
        if (error > 0.0) {
            heap_.push(RefinementCandidate{error, simplex_id});
        }
    }

    std::vector<core::SimplexId> select_for_reduction(
        double target_reduction,
        std::int64_t remaining_refinements
    ) {
        std::vector<core::SimplexId> selected;
        double accumulated = 0.0;
        while (!heap_.empty() && accumulated < target_reduction) {
            if (
                remaining_refinements > 0 &&
                selected.size() >= static_cast<size_t>(remaining_refinements)
            ) {
                break;
            }
            const auto top = heap_.top();
            heap_.pop();
            if (top.error <= 0.0) {
                break;
            }
            selected.push_back(top.simplex_id);
            accumulated += top.error;
        }
        return selected;
    }

private:
    std::priority_queue<RefinementCandidate> heap_;
};

}  // namespace adaptivesimplex::adaptive
