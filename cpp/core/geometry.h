#pragma once

#include "core/types.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adaptivesimplex::core {

class Geometry {
public:
    Geometry(size_t ndim, std::int64_t root_subcells_per_axis = 2, double tol = 1e-14);

    static Geometry root(
        size_t ndim,
        std::int64_t root_subcells_per_axis = 2,
        double tol = 1e-14
    );

    size_t ndim() const noexcept { return ndim_; }
    std::int64_t root_subcells_per_axis() const noexcept { return root_subcells_per_axis_; }
    std::uint64_t generation() const noexcept { return generation_; }
    size_t n_vertices() const noexcept { return vertex_count_; }
    size_t n_simplices() const noexcept { return simplex_records_.size(); }
    size_t n_active() const noexcept { return active_simplex_ids_.size(); }
    size_t n_leaf_vertices() const;

    std::span<const double> vertices() const noexcept { return vertices_; }
    std::span<const double> vertex_point(std::int64_t vertex_id) const;
    std::span<const std::int64_t> active_simplex_ids() const noexcept {
        return active_simplex_ids_;
    }
    const std::vector<std::int64_t> &active_simplex_ids_vector() const noexcept {
        return active_simplex_ids_;
    }
    const std::vector<std::int64_t> &simplex_vertex_ids_vector(std::int64_t simplex_id) const;

    std::vector<double> simplex_points_flat(std::int64_t simplex_id) const;
    double simplex_volume(std::int64_t simplex_id);

    void descendant_leaves_into(
        std::int64_t simplex_id,
        std::int64_t levels,
        std::vector<std::int64_t> &out
    );
    RefinementBatch refine_simplices(
        const std::vector<std::int64_t> &simplex_ids,
        std::int64_t levels = 1
    );

private:
    void build_root();
    std::int64_t get_or_add_vertex(std::span<const double> point);
    std::int64_t add_simplex(
        const std::vector<std::int64_t> &vertex_ids,
        std::int64_t parent_id = -1,
        size_t level = 0,
        bool active = true
    );
    const SimplexRecord &simplex_record(std::int64_t simplex_id) const;
    void ensure_volume_cache_size();
    double simplex_volume_impl(std::int64_t simplex_id) const;
    std::pair<std::int64_t, std::int64_t> longest_edge(std::int64_t simplex_id) const;
    const std::vector<std::int64_t> &ensure_children_impl(std::int64_t simplex_id);
    void descendant_leaves_impl(
        std::int64_t simplex_id,
        std::int64_t levels,
        std::vector<std::int64_t> &out
    );

    size_t ndim_ = 0;
    std::int64_t root_subcells_per_axis_ = 2;
    double tol_ = 1e-14;
    std::uint64_t generation_ = 0;
    size_t vertex_count_ = 0;
    std::vector<double> vertices_;
    std::unordered_map<std::string, std::int64_t> vertex_lookup_;
    std::vector<SimplexRecord> simplex_records_;
    std::vector<double> simplex_volume_cache_;
    std::vector<std::int64_t> active_simplex_ids_;
};

}  // namespace adaptivesimplex::core
