#include <adaptivesimplex/adaptivesimplex.h>
#include <adaptivesimplex/cut.h>

#include <cassert>
#include <vector>

int main() {
    namespace core = adaptivesimplex::core;
    namespace cut = adaptivesimplex::cut;

    auto geometry = core::root_geometry(2, 0);
    assert(geometry.ndim() == 2);
    assert(geometry.simplices().n_active() == 2);

    auto cache = core::VertexCache<double>(0);
    for (std::size_t id = 0; id < geometry.vertices().size(); ++id) {
        cache.insert(id, 0.0);
    }
    assert(core::evaluated_partition(geometry, cache).size() == 2);

    std::vector<double> level_values{-1.0, 1.0};
    const auto moments = cut::simplex_moments(1.0, level_values);
    assert(moments.volume > 0.0);

    return 0;
}
