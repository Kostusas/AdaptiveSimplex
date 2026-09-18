#include "adaptivesimplex/core/evaluated_partition.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace core = adaptivesimplex::core;

void cache_vertices(const core::Geometry &geometry, core::VertexCache<double> &cache,
                    const std::vector<core::SimplexId> &ids) {
    for (const auto id : ids) {
        for (const auto vertex : geometry.simplices().simplex(id).vertex_ids) {
            cache.insert(vertex, 1.0);
        }
    }
}

// Every root-to-leaf path must cross exactly one selected cell. This checks
// coverage and ancestor overlap independently of floating-point volume sums.
void check_frontier(const core::Geometry &geometry, core::SimplexId id,
                    const std::set<core::SimplexId> &selected, int ancestors = 0) {
    ancestors += selected.contains(id);
    assert(ancestors <= 1);
    const auto &simplex = geometry.simplices().simplex(id);
    if (simplex.children) {
        for (const auto child : simplex.children->simplex_ids) {
            check_frontier(geometry, child, selected, ancestors);
        }
    } else {
        assert(ancestors == 1);
    }
}

void verify(const core::Geometry &geometry, const core::VertexCache<double> &cache,
            const std::vector<core::EvaluatedSimplex> &partition) {
    std::set<core::SimplexId> selected;
    double volume = 0.0;
    for (const auto cell : partition) {
        assert(selected.insert(cell.simplex_id).second);
        assert(geometry.simplices().is_active(cell.active_ancestor_id));
        const auto &simplex = geometry.simplices().simplex(cell.simplex_id);
        volume += simplex.volume;
        for (const auto vertex : simplex.vertex_ids) {
            assert(cache.contains(vertex));
        }
    }
    assert(std::abs(volume - 1.0) < 1e-12);
    for (const auto active : geometry.simplices().active_simplices()) {
        check_frontier(geometry, active, selected);
    }
    std::cout << "dimension=" << geometry.ndim()
              << " volume_error=" << std::abs(volume - 1.0) << '\n';
}

int main() {
    for (std::size_t dimension = 1; dimension <= 4; ++dimension) {
        auto geometry = core::root_geometry(dimension, 0);
        auto cache = core::VertexCache<double>(0);
        const auto active_span = geometry.simplices().active_simplices();
        const std::vector<core::SimplexId> active(active_span.begin(), active_span.end());
        bool threw = false;
        try {
            core::evaluated_partition(geometry, cache);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw);
        cache_vertices(geometry, cache, active);
        assert(core::evaluated_partition(geometry, cache).size() == active.size());

        for (const auto id : active) {
            cache_vertices(geometry, cache, geometry.preview_active(id, 2));
        }
        const auto expected = core::evaluated_partition(geometry, cache);
        assert(expected.size() == 4 * active.size());
        verify(geometry, cache, expected);
        // New geometry alone is not evidence of new evaluated data.
        for (const auto id : active) {
            geometry.preview_active(id, 4);
        }
        const auto simplex_count = geometry.simplices().size();
        const auto vertex_count = geometry.vertices().size();
        const auto cache_count = cache.size();
        assert(core::evaluated_partition(geometry, cache) == expected);
        assert(core::evaluated_partition(geometry, cache) == expected);
        assert(geometry.simplices().size() == simplex_count);
        assert(geometry.vertices().size() == vertex_count);
        assert(cache.size() == cache_count);
        const auto after = geometry.simplices().active_simplices();
        assert(std::vector<core::SimplexId>(after.begin(), after.end()) == active);
        verify(geometry, cache, expected);

        auto control = geometry;
        const auto replacements = geometry.refine_active({active.front()}, 1);
        assert(replacements == control.refine_active({active.front()}, 1));
        assert(core::evaluated_partition(geometry, cache) ==
               core::evaluated_partition(control, cache));
    }

    // Mixed-depth 1D fixture: retain x=1/8 even while x=1/4 is missing.
    auto line = core::root_geometry(1, 0);
    line.preview_active(0, 3);
    auto cache = core::VertexCache<double>(0);
    for (std::size_t vertex = 0; vertex < line.vertices().size(); ++vertex) {
        const auto x = line.vertices().dyadic_vertex(vertex).to_point()[0];
        if (x == 0.0 || x == 0.5 || x == 1.0 || x == 0.125 || x == 0.75) {
            cache.insert(vertex, x);
        }
    }
    const auto partition = core::evaluated_partition(line, cache);
    assert(partition.size() == 3);  // [0,1/2], [1/2,3/4], [3/4,1]
    verify(line, cache, partition);
    std::set<core::VertexId> used;
    for (const auto cell : partition) {
        for (const auto vertex : line.simplices().simplex(cell.simplex_id).vertex_ids) {
            used.insert(vertex);
        }
    }
    assert(cache.size() == used.size() + 1);
    return 0;
}
