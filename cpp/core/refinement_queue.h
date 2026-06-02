#pragma once

#include <cstdint>
#include <queue>
#include <vector>

namespace adaptivesimplex::core {

struct RefinementCandidate {
    double error = 0.0;
    std::int64_t simplex_id = -1;

    bool operator<(const RefinementCandidate &other) const noexcept {
        return error < other.error;
    }
};

class RefinementQueue {
public:
    void push(std::int64_t simplex_id, double error) {
        if (simplex_id >= 0 && error > 0.0) {
            heap_.push(RefinementCandidate{error, simplex_id});
        }
    }

    std::vector<std::int64_t> select_for_reduction(
        double target_reduction,
        std::int64_t remaining_refinements
    ) {
        std::vector<std::int64_t> selected;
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
            if (top.simplex_id < 0 || top.error <= 0.0) {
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

}  // namespace adaptivesimplex::core
