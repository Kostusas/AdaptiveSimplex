#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/adaptive/dense_value.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;

struct VectorIntegrand {
    // DenseValue<double> is a small dynamic vector type for vector-valued
    // integrals. Here each vertex stores [x, x^2].
    using vertex_value_type = adaptive::DenseValue<double>;
    using value_type = adaptive::DenseValue<double>;

    core::VertexCache<vertex_value_type> &vertex_cache;

    // The adaptive loop owns missing-vertex scheduling, while the integrand owns
    // how those vertices are evaluated and interpreted.
    core::VertexCache<vertex_value_type> &cache() { return vertex_cache; }
    value_type zero_value() const { return value_type(2); }

    // Reduce a vector correction to one scalar stopping criterion.
    double error_norm(const value_type &correction) const { return correction.max_abs(); }

    // Evaluate both payload components at one mesh vertex.
    vertex_value_type evaluate_vertex(core::Geometry &geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        const double x = point[0];
        return vertex_value_type(std::vector<double>{x, x * x});
    }

    // Integrate one simplex by averaging cached vector values at its vertices.
    value_type simplex_value(const core::Geometry &geometry, core::SimplexId simplex_id) const {
        const auto &simplex = geometry.simplices().simplex(simplex_id);
        auto value = zero_value();
        for (const auto vertex_id : simplex.vertex_ids) {
            value += vertex_cache.get(vertex_id);
        }
        const double scale = simplex.volume / static_cast<double>(simplex.vertex_ids.size());
        for (auto index = size_t{0}; index < value.size(); ++index) {
            value[index] *= scale;
        }
        return value;
    }

    // Preview refinement gives a vector correction. The max absolute component
    // is used as the local refinement indicator.
    std::vector<adaptive::Estimate<value_type>> estimate_simplices(
        core::Geometry &geometry,
        std::span<const core::SimplexId> simplex_ids,
        std::uint32_t preview_depth
    ) const {
        std::vector<adaptive::Estimate<value_type>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            const auto coarse = simplex_value(geometry, simplex_id);
            auto preview = zero_value();
            for (const auto preview_id : geometry.preview_active(simplex_id, preview_depth)) {
                preview += simplex_value(geometry, preview_id);
            }
            auto correction = preview;
            correction -= coarse;
            const double indicator = correction.max_abs();
            estimates.push_back(adaptive::Estimate<value_type>{
                .value = std::move(preview),
                .correction = std::move(correction),
                .indicator = indicator,
            });
        }
        return estimates;
    }
};

int main() {
    // Start with a coarse 1D mesh over [0, 1].
    auto geometry = core::root_geometry(1, 2);
    auto cache = core::VertexCache<adaptive::DenseValue<double>>{};
    auto integrand = VectorIntegrand{cache};

    // adaptive::run works the same way for scalar and vector-valued integrals as
    // long as the integrand supplies zero_value and error_norm.
    const auto result = adaptive::run(geometry, integrand, adaptive::Options{
        .target_error = 1e-4,
        .max_refinements = 128,
        .preview_depth = 1,
    });

    std::cout << "integral[0] ~= " << result.value[0] << "\n";
    std::cout << "integral[1] ~= " << result.value[1] << "\n";
    std::cout << "estimated error = " << result.error_scalar << "\n";
    return result.converged ? 0 : 1;
}
