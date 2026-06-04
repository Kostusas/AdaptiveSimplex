#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/adaptive/dense_value.h"
#include "adaptivesimplex/adaptive/refinement_queue.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;

    adaptive::RefinementQueue queue;
    queue.push(0, 10.0);
    queue.push(1, 1.0);
    queue.push(2, 0.5);
    const auto selected = queue.select_for_reduction(
        0.1,
        -1,
        2,
        100
    );
    assert(selected.size() == 2);

    core::Geometry geometry = core::root_geometry(1, 0);
    core::VertexCache<double> cache;
    size_t vertex_eval_calls = 0;
    size_t vertex_eval_count = 0;

    struct FakeIntegrand {
        using vertex_value_type = double;
        using value_type = double;

        core::VertexCache<double> &vertex_cache;
        size_t &vertex_eval_calls;
        size_t &vertex_eval_count;

        core::VertexCache<double> &cache() { return vertex_cache; }
        double zero_value() const { return 0.0; }
        double error_norm(double correction) const { return std::abs(correction); }

        double evaluate_vertex(
            core::Geometry &,
            core::VertexId vertex_id
        ) {
            ++vertex_eval_calls;
            ++vertex_eval_count;
            return static_cast<double>(vertex_id);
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
    assert(vertex_eval_calls == vertex_eval_count);
    assert(cache.size() == vertex_eval_count);
    assert(std::abs(result.value - 11.2) < 1e-12);
    assert(std::abs(result.correction - 0.2) < 1e-12);
    assert(std::abs(result.error_scalar - 0.2) < 1e-12);

    using VectorValue = adaptive::DenseValue<double>;
    core::Geometry vector_geometry = core::root_geometry(1, 0);
    core::VertexCache<VectorValue> vector_cache;

    struct VectorIntegrand {
        using vertex_value_type = VectorValue;
        using value_type = VectorValue;

        core::VertexCache<VectorValue> &vertex_cache;

        core::VertexCache<VectorValue> &cache() { return vertex_cache; }
        VectorValue zero_value() const { return VectorValue(2); }
        double error_norm(const VectorValue &correction) const { return correction.max_abs(); }

        VectorValue evaluate_vertex(core::Geometry &, core::VertexId vertex_id) {
            return VectorValue(std::vector<double>{
                static_cast<double>(vertex_id),
                2.0 * static_cast<double>(vertex_id),
            });
        }

        std::vector<adaptive::Estimate<VectorValue>> estimate_simplices(
            core::Geometry &,
            std::span<const core::SimplexId> simplex_ids,
            std::uint32_t
        ) {
            std::vector<adaptive::Estimate<VectorValue>> estimates;
            estimates.reserve(simplex_ids.size());
            for (const auto simplex_id : simplex_ids) {
                const double scale = simplex_id == 0 ? 1.0 : 0.1;
                auto value = VectorValue(std::vector<double>{scale, 2.0 * scale});
                auto correction = VectorValue(std::vector<double>{0.1 * scale, 0.2 * scale});
                const double indicator = correction.max_abs();
                estimates.push_back(adaptive::Estimate<VectorValue>{
                    .value = std::move(value),
                    .correction = std::move(correction),
                    .indicator = indicator,
                });
            }
            return estimates;
        }
    };

    auto vector_integrand = VectorIntegrand{vector_cache};
    const auto vector_result = adaptive::run(vector_geometry, vector_integrand, adaptive::Options{
        .target_error = 0.25,
        .max_refinements = 1,
        .preview_depth = 1,
    });
    assert(vector_result.converged);
    assert(vector_result.value.size() == 2);
    assert(vector_result.correction.size() == 2);

    return 0;
}
