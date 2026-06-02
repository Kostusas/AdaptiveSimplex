#include "core/geometry.h"
#include "core/vertex_cache.h"

#include <cassert>
#include <cstdint>
#include <span>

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

}  // namespace

int main() {
    namespace core = adaptivesimplex::core;

    core::Geometry line(1, 2);
    assert(line.ndim() == 1);
    assert(line.n_active() == 2);
    assert(line.n_vertices() == 3);

    auto batch = line.refine_simplices({0});
    assert(batch.refinements == 1);
    assert(line.n_active() == 3);
    assert(batch.child_ids.size() == 2);

    core::Geometry periodic_line(1, 2);
    core::VertexCache<FakeProvider> cache(FakeProvider{});
    const auto &a = cache.entry_for_vertex(periodic_line, 0);
    const auto &b = cache.entry_for_vertex(periodic_line, 0);
    assert(&a == &b);
    assert(cache.size() == 1);

    cache.entry_for_vertex(periodic_line, 1);
    assert(cache.size() == 2);

    return 0;
}
