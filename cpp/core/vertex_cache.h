#pragma once

#include "core/geometry.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace adaptivesimplex::core {

template <class Provider>
class VertexCache {
public:
    using value_type = typename Provider::value_type;

    explicit VertexCache(Provider provider, size_t initial_reserve = 1'000'000)
        : provider_(std::move(provider)) {
        entries_.reserve(initial_reserve);
    }

    VertexCache(const VertexCache &) = delete;
    VertexCache &operator=(const VertexCache &) = delete;
    VertexCache(VertexCache &&) noexcept = default;
    VertexCache &operator=(VertexCache &&) noexcept = default;

    void clear() {
        entries_.clear();
        cached_count_ = 0;
    }

    size_t size() const noexcept { return cached_count_; }

    const value_type &entry_for_vertex(const Geometry &geometry, std::int64_t vertex_id) {
        const auto point = geometry.vertex_point(vertex_id);
        const auto index = static_cast<size_t>(vertex_id); // will need to reevaluate types later
        if (index >= entries_.size()) {
            entries_.resize(index + 1);
        }

        auto &entry = entries_[index];
        if (entry == nullptr) {
            entry = std::make_unique<value_type>(provider_.evaluate(point));
            ++cached_count_;
        }
        return *entry;
    }

private:
    Provider provider_;
    size_t cached_count_ = 0;
    std::vector<std::unique_ptr<value_type>> entries_;
};

}  // namespace adaptivesimplex::core
