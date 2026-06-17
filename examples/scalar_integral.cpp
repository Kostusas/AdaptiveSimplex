#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;

struct ScalarIntegrand {
    // vertex_value_type is what gets cached at each mesh vertex.
    using vertex_value_type = double;

    // value_type is the accumulated integral type returned by adaptive::run.
    using value_type = double;

    core::VertexCache<double> &vertex_cache;

    // The adaptive loop asks the integrand for its cache so it can insert only
    // missing vertex evaluations.
    core::VertexCache<double> &cache() { return vertex_cache; }
    double zero_value() const { return 0.0; }

    // Convert a signed correction into one scalar error estimate.
    double error_norm(double correction) const { return std::abs(correction); }

    // Evaluate the integrand at one mesh vertex. Here the domain is 1D and
    // f(x) = x^2.
    double evaluate_vertex(core::Geometry &geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        const double x = point[0];
        return x * x;
    }

    // Approximate the integral over one simplex using the average of cached
    // vertex values times simplex volume.
    double simplex_value(const core::Geometry &geometry, core::SimplexId simplex_id) const {
        const auto &simplex = geometry.simplices().simplex(simplex_id);
        double sum = 0.0;
        for (const auto vertex_id : simplex.vertex_ids) {
            sum += vertex_cache.get(vertex_id);
        }
        return simplex.volume * sum / static_cast<double>(simplex.vertex_ids.size());
    }

    // Estimate each active simplex and compare a coarse value with a preview
    // refinement. The correction drives both the global error estimate and the
    // local refinement priority in this minimal example.
    std::vector<adaptive::Estimate<double>> estimate_simplices(
        core::Geometry &geometry,
        std::span<const core::SimplexId> simplex_ids,
        std::uint32_t preview_depth
    ) const {
        std::vector<adaptive::Estimate<double>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            const double coarse = simplex_value(geometry, simplex_id);
            double preview = 0.0;
            for (const auto preview_id : geometry.preview_active(simplex_id, preview_depth)) {
                preview += simplex_value(geometry, preview_id);
            }
            const double correction = preview - coarse;
            estimates.push_back(adaptive::Estimate<double>{
                .value = preview,
                .correction = correction,
                .indicator = std::abs(correction),
            });
        }
        return estimates;
    }
};

int main() {
    // Start with a coarse 1D mesh over [0, 1].
    auto geometry = core::root_geometry(1, 2);
    auto cache = core::VertexCache<double>{};
    auto integrand = ScalarIntegrand{cache};

    // adaptive::run evaluates missing vertices, refines high-indicator
    // simplices, and accumulates the integral estimate.
    const auto result = adaptive::run(geometry, integrand, adaptive::Options{
        .target_error = 1e-4,
        .max_refinements = 128,
        .preview_depth = 1,
    });

    std::cout << "integral ~= " << result.value << "\n";
    std::cout << "estimated error = " << result.error_scalar << "\n";
    return result.converged ? 0 : 1;
}
