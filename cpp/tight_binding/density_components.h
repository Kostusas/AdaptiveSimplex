#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::tight_binding {

struct DensityPairGroup {
    size_t row = 0;
    size_t col = 0;
    std::vector<size_t> key_indices;
    std::vector<size_t> component_indices;
};

class DensityComponents {
public:
    DensityComponents(
        size_t ndim,
        size_t ndof,
        std::vector<double> keys,
        size_t key_count,
        std::vector<std::int64_t> rows,
        std::vector<std::int64_t> cols,
        std::vector<std::int64_t> key_indices
    );

    size_t ndim() const noexcept { return ndim_; }
    size_t ndof() const noexcept { return ndof_; }
    size_t key_count() const noexcept { return key_count_; }
    size_t component_count() const noexcept { return component_count_; }
    size_t pair_count() const noexcept { return pair_groups_.size(); }

    double key_value(size_t key_index, size_t axis) const {
        return keys_[key_index * ndim_ + axis];
    }

    std::span<const double> keys() const noexcept { return keys_; }
    std::span<const DensityPairGroup> pair_groups() const noexcept { return pair_groups_; }

private:
    size_t ndim_ = 0;
    size_t ndof_ = 0;
    size_t key_count_ = 0;
    size_t component_count_ = 0;
    std::vector<double> keys_;
    std::vector<DensityPairGroup> pair_groups_;
};

}  // namespace adaptivesimplex::tight_binding
