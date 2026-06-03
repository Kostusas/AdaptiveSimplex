#include "core/geometry.h"
#include "core/root_mesh.h"
#include "core/vertex_cache.h"
#include "core/dyadic_vertex.h"

#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

#ifdef NB_VERSION_MAJOR
#error "Generic core headers must not include nanobind"
#endif

namespace {

struct FakeValue {
    double x = 0.0;
};

struct FakeProvider {
    using value_type = FakeValue;

    FakeValue evaluate(std::span<const double> point) const {
        return FakeValue{point.empty() ? 0.0 : point[0]};
    }
};

std::vector<std::int64_t> coords(const adaptivesimplex::core::DyadicVertex &vertex) {
    return std::vector<std::int64_t>(vertex.coords().begin(), vertex.coords().end());
}

}  // namespace

int main() {
    namespace core = adaptivesimplex::core;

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
    core::VertexCache<FakeProvider> cache(FakeProvider{});
    const auto &a = cache.entry_for_vertex(periodic_line, 0);
    const auto &b = cache.entry_for_vertex(periodic_line, 0);
    assert(&a == &b);
    assert(cache.size() == 1);

    cache.entry_for_vertex(periodic_line, 1);
    assert(cache.size() == 2);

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
