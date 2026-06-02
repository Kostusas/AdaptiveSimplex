#include "tight_binding/density_components.h"

#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace adaptivesimplex::tight_binding {

DensityComponents::DensityComponents(
    size_t ndim,
    size_t ndof,
    std::vector<double> keys,
    size_t key_count,
    std::vector<std::int64_t> rows,
    std::vector<std::int64_t> cols,
    std::vector<std::int64_t> key_indices
)
    : ndim_(ndim),
      ndof_(ndof),
      key_count_(key_count),
      component_count_(rows.size()),
      keys_(std::move(keys)) {
    if (ndim_ == 0 || ndof_ == 0 || key_count_ == 0) {
        throw std::runtime_error("DensityComponents: dimensions and keys must be non-empty");
    }
    if (keys_.size() != key_count_ * ndim_) {
        throw std::runtime_error("DensityComponents: key array shape is invalid");
    }
    if (cols.size() != component_count_ || key_indices.size() != component_count_) {
        throw std::runtime_error("DensityComponents: component arrays must have matching length");
    }

    struct Component {
        size_t row = 0;
        size_t col = 0;
        size_t key_index = 0;
        size_t component_index = 0;
    };
    std::vector<Component> components;
    components.reserve(component_count_);

    for (size_t index = 0; index < component_count_; ++index) {
        if (rows[index] < 0 || cols[index] < 0 || key_indices[index] < 0) {
            throw std::runtime_error("DensityComponents: indices must be non-negative");
        }
        const size_t row = static_cast<size_t>(rows[index]);
        const size_t col = static_cast<size_t>(cols[index]);
        const size_t key_index = static_cast<size_t>(key_indices[index]);
        if (row >= ndof_ || col >= ndof_) {
            throw std::runtime_error("DensityComponents: row/column out of bounds");
        }
        if (key_index >= key_count_) {
            throw std::runtime_error("DensityComponents: key index out of bounds");
        }
        components.push_back(Component{row, col, key_index, index});
    }

    std::sort(
        components.begin(),
        components.end(),
        [](const Component &lhs, const Component &rhs) {
            return std::tie(lhs.row, lhs.col, lhs.key_index, lhs.component_index) <
                   std::tie(rhs.row, rhs.col, rhs.key_index, rhs.component_index);
        }
    );

    for (size_t index = 1; index < components.size(); ++index) {
        const auto &prev = components[index - 1];
        const auto &curr = components[index];
        if (std::tie(prev.row, prev.col, prev.key_index) ==
            std::tie(curr.row, curr.col, curr.key_index)) {
            throw std::runtime_error("DensityComponents: duplicate component");
        }
    }

    for (const auto &component : components) {
        if (
            pair_groups_.empty() ||
            pair_groups_.back().row != component.row ||
            pair_groups_.back().col != component.col
        ) {
            DensityPairGroup group;
            group.row = component.row;
            group.col = component.col;
            pair_groups_.push_back(std::move(group));
        }
        auto &group = pair_groups_.back();
        group.key_indices.push_back(component.key_index);
        group.component_indices.push_back(component.component_index);
    }
}

}  // namespace adaptivesimplex::tight_binding
