#include "adaptive/adaptive_loop.h"
#include "core/root_mesh.h"
#include "core/vertex_cache.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;

    core::Geometry geometry = core::root_geometry(1, 0);
    core::VertexCache<double> cache;
    size_t vertex_eval_calls = 0;
    size_t vertex_eval_count = 0;

    struct FakeIntegrand {
        using value_type = double;

        core::VertexCache<double> &vertex_cache;
        size_t &vertex_eval_calls;
        size_t &vertex_eval_count;

        core::VertexCache<double> &cache() { return vertex_cache; }
        double zero_value() const { return 0.0; }
        double error_norm(double correction) const { return std::abs(correction); }

        std::vector<double> evaluate_vertices(
            core::Geometry &,
            std::span<const core::VertexId> vertex_ids
        ) {
            ++vertex_eval_calls;
            vertex_eval_count += vertex_ids.size();
            std::vector<double> values;
            values.reserve(vertex_ids.size());
            for (const auto vertex_id : vertex_ids) {
                values.push_back(static_cast<double>(vertex_id));
            }
            return values;
        }

        std::vector<adaptive::Estimate<double>> estimate_simplices(
            core::Geometry &,
            std::span<const core::SimplexId> simplex_ids,
            std::uint32_t
        ) {
            std::vector<adaptive::Estimate<double>> estimates;
            estimates.reserve(simplex_ids.size());
            for (const auto simplex_id : simplex_ids) {
                const double correction = simplex_id == 0 ? 1.0 : 0.1;
                estimates.push_back(adaptive::Estimate<double>{
                    .value = simplex_id == 0 ? 11.0 : 5.6,
                    .correction = correction,
                    .indicator = std::abs(correction),
                });
            }
            return estimates;
        }
    };

    auto integrand = FakeIntegrand{
        .vertex_cache = cache,
        .vertex_eval_calls = vertex_eval_calls,
        .vertex_eval_count = vertex_eval_count,
    };

    const auto result = adaptive::run(geometry, integrand, adaptive::Options{
        .target_error = 0.25,
        .max_refinements = 1,
        .preview_depth = 1,
    });

    assert(result.converged);
    assert(result.refinements == 1);
    assert(result.work == static_cast<std::int64_t>(vertex_eval_count));
    assert(vertex_eval_calls == 2);
    assert(cache.size() == vertex_eval_count);
    assert(std::abs(result.value - 11.2) < 1e-12);
    assert(std::abs(result.correction - 0.2) < 1e-12);
    assert(std::abs(result.error_scalar - 0.2) < 1e-12);

    return 0;
}
