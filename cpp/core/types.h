#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace adaptivesimplex::core {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct RefinementBatch {
    std::int64_t refinements = 0;
    std::vector<std::int64_t> parent_ids;
    std::vector<std::int64_t> child_offsets{0};
    std::vector<std::int64_t> child_ids;
    std::vector<std::int64_t> parent_vertex_ids;
    std::vector<std::int64_t> child_vertex_ids;
    std::vector<std::int64_t> midpoint_ids;
    std::vector<std::int64_t> bisected_edges;
};

struct SimplexRecord {
    std::int64_t simplex_id = -1;
    std::vector<std::int64_t> vertex_ids;
    std::int64_t parent_id = -1;
    std::vector<std::int64_t> children;
    bool active = true;
    size_t level = 0;
    std::array<std::int64_t, 2> split_edge{-1, -1};
    std::int64_t midpoint_vertex_id = -1;
};

}  // namespace adaptivesimplex::core
