#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"
#include "adaptivesimplex/core/dyadic_vertex.h"

#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#ifdef NB_VERSION_MAJOR
#error "Generic core headers must not include nanobind"
#endif

namespace {

struct FakeValue {
    double x = 0.0;
};

std::vector<std::int64_t> coords(const adaptivesimplex::core::DyadicVertex &vertex) {
    return std::vector<std::int64_t>(vertex.coords().begin(), vertex.coords().end());
}

}  // namespace

int main() {
    namespace core = adaptivesimplex::core;

    {
        auto previewless = core::root_geometry(1, 0);
        const auto simplex_count = previewless.simplices().size();
        const auto vertex_count = previewless.vertices().size();

        const auto preview = previewless.preview_active(0, 0);
        assert(preview.size() == 1);
        assert(preview.front() == 0);
        assert(previewless.simplices().size() == simplex_count);
        assert(previewless.vertices().size() == vertex_count);

        const auto children = previewless.refine_active({0}, 0);
        assert(children.size() == 2);
        assert(previewless.simplices().n_active() == 2);
        assert(previewless.vertices().size() == vertex_count + 1);
    }

    core::Geometry line = core::root_geometry(1, 1);
    assert(line.ndim() == 1);
    assert(line.simplices().n_active() == 2);
    assert(line.vertices().size() == 3);
    assert(line.simplices().simplex(0).volume == 0.5);

    auto replacements = line.refine_active({0});
    assert(line.simplices().n_active() == 3);
    assert(replacements.size() == 2);
    assert(line.simplices().simplex(replacements[0]).volume == 0.25);
    assert(line.simplices().simplex(replacements[1]).volume == 0.25);

    core::Geometry plane = core::root_geometry(2, 1);
    assert(plane.ndim() == 2);
    assert(plane.simplices().n_active() == 8);
    assert(plane.vertices().size() == 9);

    core::Geometry fine_plane = core::root_geometry(2, 2);
    assert(fine_plane.simplices().n_active() == 32);
    assert(fine_plane.vertices().size() == 25);

    core::Geometry square = core::root_geometry(2, 0);
    assert(square.simplices().n_active() == 2);
    assert(square.vertices().size() == 4);
    assert(square.simplices().simplex(0).volume == 0.5);
    assert(square.simplices().simplex(1).volume == 0.5);
    auto square_replacements = square.refine_active({0, 1});
    assert(square_replacements.size() == 4);
    assert(square.simplices().n_active() == 4);
    assert(square.vertices().size() == 5);

    core::Geometry periodic_line = core::root_geometry(1, 1);
    core::VertexCache<FakeValue> cache;
    assert(!cache.contains(0));
    cache.insert(0, FakeValue{0.0});
    const auto &a = cache.get(0);
    const auto &b = cache.get(0);
    assert(&a == &b);
    assert(cache.size() == 1);

    std::vector<core::VertexId> inserted_ids{1};
    std::vector<FakeValue> inserted_values{FakeValue{0.5}};
    cache.insert_many(inserted_ids, std::move(inserted_values));
    assert(cache.size() == 2);

    const auto active = periodic_line.simplices().active_simplices();
    std::vector<core::SimplexId> active_ids(active.begin(), active.end());
    const auto required = periodic_line.required_vertices(active_ids, 1);
    const auto missing = periodic_line.missing_vertices(active_ids, cache, 1);
    assert(required.size() >= missing.size());
    assert(!missing.empty());
    for (const auto vertex_id : missing) {
        assert(!cache.contains(vertex_id));
    }

    core::VertexTable dyadic(1);
    const auto zero = dyadic.get_or_add(core::DyadicVertex({0}, 0));
    const auto one = dyadic.get_or_add(core::DyadicVertex({1}, 0));
    const auto half = dyadic.midpoint(zero, one);
    const auto quarter = dyadic.midpoint(zero, half);
    assert(coords(dyadic.dyadic_vertex(half)) == std::vector<std::int64_t>{1});
    assert(dyadic.dyadic_vertex(half).level() == 1);
    assert(coords(dyadic.dyadic_vertex(quarter)) == std::vector<std::int64_t>{1});
    assert(dyadic.dyadic_vertex(quarter).level() == 2);
    assert(dyadic.get_or_add(core::DyadicVertex({2}, 1)) == one);
    assert(dyadic.dyadic_vertex(zero).squared_distance_to(dyadic.dyadic_vertex(one)) == 1.0L);
    assert(dyadic.dyadic_vertex(zero).squared_distance_to(dyadic.dyadic_vertex(half)) == 0.25L);

    return 0;
}
