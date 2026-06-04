#pragma once

#include "adaptivesimplex/core/simplex_table.h"
#include "adaptivesimplex/core/vertex_table.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::core {

class Geometry {
public:
    Geometry(size_t ndim, VertexTable vertices, SimplexTable simplices);

    size_t ndim() const noexcept { return ndim_; }
    const VertexTable &vertices() const noexcept { return vertices_; }
    const SimplexTable &simplices() const noexcept { return simplices_; }
    size_t n_active_vertices() const;

    std::vector<SimplexId> preview_active(SimplexId simplex_id, std::uint32_t depth);
    std::vector<VertexId> required_vertices(
        std::span<const SimplexId> simplex_ids,
        std::uint32_t preview_depth
    );
    template <class Cache>
    std::vector<VertexId> missing_vertices(
        std::span<const SimplexId> simplex_ids,
        const Cache &cache,
        std::uint32_t preview_depth
    ) {
        std::vector<VertexId> missing;
        for (const auto vertex_id : required_vertices(simplex_ids, preview_depth)) {
            if (!cache.contains(vertex_id)) {
                missing.push_back(vertex_id);
            }
        }
        return missing;
    }
    std::vector<SimplexId> refine_active(
        const std::vector<SimplexId> &simplex_ids,
        std::uint32_t depth = 1
    );

private:
    std::array<SimplexId, 2> bisect(SimplexId simplex_id);
    void subdivide(SimplexId simplex_id, std::uint32_t depth, std::vector<SimplexId> &out);
    std::array<size_t, 2> longest_edge(const Simplex &simplex) const;

    size_t ndim_ = 0;
    VertexTable vertices_;
    SimplexTable simplices_;
};

}  // namespace adaptivesimplex::core
