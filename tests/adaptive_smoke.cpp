#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/adaptive/dense_value.h"
#include "adaptivesimplex/adaptive/refinement_queue.h"
#include "adaptivesimplex/adaptive/simplex_integrand.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;

struct VectorSignedCorrectionError {
    template <class IntegralValue> using state_type = IntegralValue;

    template <class IntegralValue> IntegralValue zero() const {
        return {};
    }

    template <class IntegralValue>
    IntegralValue contribution(const adaptive::SimplexEstimate<IntegralValue>& estimate) const {
        return estimate.correction;
    }

    template <class IntegralValue>
    void add(IntegralValue& state, const IntegralValue& contribution) const {
        state += contribution;
    }

    template <class IntegralValue>
    void remove(IntegralValue& state, const IntegralValue& contribution) const {
        state -= contribution;
    }

    template <class IntegralValue> double error(const IntegralValue& state) const {
        return state.max_abs();
    }
};

struct IntrinsicValue {
    double value = 0.0;
    double intrinsic_error = 0.0;

    IntrinsicValue& operator+=(const IntrinsicValue& other) noexcept {
        value += other.value;
        intrinsic_error += other.intrinsic_error;
        return *this;
    }

    IntrinsicValue& operator-=(const IntrinsicValue& other) noexcept {
        value -= other.value;
        intrinsic_error -= other.intrinsic_error;
        return *this;
    }
};

struct SumPreviewIntrinsicError {
    template <class IntegralValue> using state_type = double;

    template <class IntegralValue> double zero() const {
        return 0.0;
    }

    template <class IntegralValue>
    double contribution(const adaptive::SimplexEstimate<IntegralValue>& estimate) const {
        return estimate.preview.intrinsic_error;
    }

    template <class IntegralValue>
    void add(double& state, const double& contribution) const {
        state += contribution;
    }

    template <class IntegralValue>
    void remove(double& state, const double& contribution) const {
        state -= contribution;
    }

    template <class IntegralValue> double error(const double& state) const {
        return state;
    }
};

template <class StoppingGlobalError>
struct CancellationIntegrand {
    using vertex_value_type = double;
    using integral_value_type = double;

    core::VertexCache<double>& vertex_cache;
    StoppingGlobalError stopping_error;

    core::VertexCache<double>& cache() {
        return vertex_cache;
    }

    StoppingGlobalError stopping_global_error() const {
        return stopping_error;
    }

    double evaluate_vertex(core::Geometry&, core::VertexId vertex_id) const {
        return static_cast<double>(vertex_id);
    }

    std::vector<adaptive::SimplexEstimate<double>>
    estimate_simplices(core::Geometry&, std::span<const core::SimplexId> simplex_ids,
                       std::uint32_t) const {
        std::vector<adaptive::SimplexEstimate<double>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            const double correction = simplex_id == 0 ? 1.0 : -1.0;
            estimates.push_back(adaptive::SimplexEstimate<double>{
                .coarse = 0.0,
                .preview = correction,
                .correction = correction,
                .refinement_score = std::abs(correction),
            });
        }
        return estimates;
    }
};

int main() {

    adaptive::RefinementQueue queue;
    queue.push(0, 10.0);
    queue.push(1, 1.0);
    queue.push(2, 0.5);
    const auto selected = queue.select_for_reduction(0.1, -1, 2, 100);
    assert(selected.size() == 2);

    {
        core::Geometry geometry = core::root_geometry(1, 0);
        core::VertexCache<double> cache;
        std::atomic_size_t vertex_eval_calls = 0;
        std::atomic_size_t vertex_eval_count = 0;
        size_t parent_estimate_calls = 0;

        struct FakeIntegrand {
            using vertex_value_type = double;
            using integral_value_type = double;

            core::VertexCache<double>& vertex_cache;
            std::atomic_size_t& vertex_eval_calls;
            std::atomic_size_t& vertex_eval_count;
            size_t& parent_estimate_calls;

            core::VertexCache<double>& cache() {
                return vertex_cache;
            }

            adaptive::signed_correction_error stopping_global_error() const {
                return {};
            }

            double evaluate_vertex(core::Geometry&, core::VertexId vertex_id) {
                vertex_eval_calls.fetch_add(1, std::memory_order_relaxed);
                vertex_eval_count.fetch_add(1, std::memory_order_relaxed);
                return static_cast<double>(vertex_id);
            }

            std::vector<adaptive::SimplexEstimate<double>>
            estimate_simplices(core::Geometry&, std::span<const core::SimplexId> simplex_ids,
                               std::uint32_t) {
                std::vector<adaptive::SimplexEstimate<double>> estimates;
                estimates.reserve(simplex_ids.size());
                for (const auto simplex_id : simplex_ids) {
                    if (simplex_id == 0) {
                        ++parent_estimate_calls;
                    }
                    const double correction = simplex_id == 0 ? 1.0 : 0.1;
                    const double coarse = simplex_id == 0 ? 10.0 : 5.5;
                    estimates.push_back(adaptive::SimplexEstimate<double>{
                        .coarse = coarse,
                        .preview = coarse + correction,
                        .correction = correction,
                        .refinement_score = std::abs(correction),
                    });
                }
                return estimates;
            }
        };

        auto integrand = FakeIntegrand{
            .vertex_cache = cache,
            .vertex_eval_calls = vertex_eval_calls,
            .vertex_eval_count = vertex_eval_count,
            .parent_estimate_calls = parent_estimate_calls,
        };

        const auto result = adaptive::run(geometry, integrand, adaptive::Options{
            .target_error = 0.25,
            .max_refinements = 1,
            .preview_depth = 1,
        });

        assert(result.converged);
        assert(result.refinements == 1);
        const auto evaluated_vertices = vertex_eval_count.load(std::memory_order_relaxed);
        assert(result.evaluations == static_cast<std::int64_t>(evaluated_vertices));
        assert(vertex_eval_calls.load(std::memory_order_relaxed) == evaluated_vertices);
        assert(parent_estimate_calls == 1);
        assert(cache.size() == evaluated_vertices);
        assert(std::abs(result.integral - 11.2) < 1e-12);
        assert(std::abs(result.correction - 0.2) < 1e-12);
        assert(std::abs(result.stopping_error - 0.2) < 1e-12);
    }

    {
        auto geometry = core::root_geometry(1, 0);
        auto cache = core::VertexCache<double>{};
        auto simplex_rule_calls = size_t{0};
        auto initial_evaluations = std::int64_t{-1};

        auto integrand = adaptive::simplex_integrand(
            cache,
            [](std::span<const double> point) {
                return point[0];
            },
            [&simplex_rule_calls](const core::Geometry&, core::SimplexId simplex_id,
                                  const core::VertexCache<double>&) {
                ++simplex_rule_calls;
                if (simplex_id == 0) {
                    return IntrinsicValue{.value = 10.0, .intrinsic_error = 1.0};
                }
                if (simplex_id == 1) {
                    return IntrinsicValue{.value = 5.0, .intrinsic_error = 0.1};
                }
                return IntrinsicValue{.value = 6.0, .intrinsic_error = 0.1};
            },
            adaptive::estimation_policies{
                SumPreviewIntrinsicError{},
                [](const auto& local) {
                    assert(local.preview_ids.size() == 1);
                    assert(local.preview_ids.front() == local.simplex_id);
                    return local.preview.intrinsic_error;
                },
            }
        );

        const auto observer = [&initial_evaluations](const auto& event) {
            if (event.phase == adaptive::StepPhase::initial) {
                initial_evaluations = event.evaluations;
            }
        };
        const auto result = adaptive::run(geometry, integrand, adaptive::Options{
            .target_error = 0.25,
            .max_refinements = 1,
            .preview_depth = 0,
        }, observer);

        assert(result.converged);
        assert(result.refinements == 1);
        assert(initial_evaluations == 2);
        assert(result.evaluations == 3);
        assert(simplex_rule_calls == 3);
        assert(geometry.simplices().n_active() == 2);
        assert(std::abs(result.integral.value - 11.0) < 1e-12);
        assert(std::abs(result.integral.intrinsic_error - 0.2) < 1e-12);
        assert(std::abs(result.correction.value) < 1e-12);
        assert(std::abs(result.correction.intrinsic_error) < 1e-12);
        assert(std::abs(result.stopping_error - 0.2) < 1e-12);
    }

    {
        auto geometry = core::root_geometry(1, 1);
        auto cache = core::VertexCache<double>{};
        auto integrand = CancellationIntegrand<adaptive::signed_correction_error>{
            cache,
            adaptive::signed_correction_error{},
        };
        const auto result = adaptive::run(geometry, integrand, adaptive::Options{
            .target_error = 0.5,
            .max_refinements = 0,
            .preview_depth = 1,
        });
        assert(result.converged);
        assert(std::abs(result.stopping_error) < 1e-12);
    }

    {
        auto geometry = core::root_geometry(1, 1);
        auto cache = core::VertexCache<double>{};
        auto integrand = CancellationIntegrand<adaptive::unsigned_correction_error>{
            cache,
            adaptive::unsigned_correction_error{},
        };
        const auto result = adaptive::run(geometry, integrand, adaptive::Options{
            .target_error = 3.0,
            .max_refinements = 0,
            .preview_depth = 1,
        });
        assert(result.converged);
        assert(std::abs(result.stopping_error - 2.0) < 1e-12);
    }

    {
        auto geometry = core::root_geometry(1, 1);
        auto cache = core::VertexCache<double>{};
        std::vector<core::SimplexId> refined_parents;

        auto integrand = adaptive::simplex_integrand(
            cache,
            [](std::span<const double> point) {
                return point[0];
            },
            [](const core::Geometry&, core::SimplexId simplex_id,
               const core::VertexCache<double>&) {
                return simplex_id >= 2 ? -0.05 : 0.1;
            },
            adaptive::estimation_policies{
                adaptive::unsigned_correction_error{},
                [](const auto& local) {
                    return local.simplex_id == 1 ? 10.0 : 1.0;
                },
            }
        );

        const auto observer = [&](const adaptive::StepEvent<double>& event) {
            if (event.phase == adaptive::StepPhase::refined) {
                refined_parents.assign(event.refined_parent_ids.begin(),
                                       event.refined_parent_ids.end());
            }
        };

        const auto result = adaptive::run(geometry, integrand, adaptive::Options{
            .target_error = 0.35,
            .max_refinements = 1,
            .preview_depth = 1,
            .max_refinement_batch_size = 1,
        }, observer);
        assert(result.converged);
        assert(refined_parents.size() == 1);
        assert(refined_parents.front() == 1);
    }

    {
        using VectorValue = adaptive::DenseValue<double>;
        core::Geometry vector_geometry = core::root_geometry(1, 0);
        core::VertexCache<VectorValue> vector_cache;

        auto integrand = adaptive::simplex_integrand(
            vector_cache,
            [](std::span<const double> point) {
                return VectorValue(std::vector<double>{point[0], 2.0 * point[0]});
            },
            [](const core::Geometry&, core::SimplexId,
               const core::VertexCache<VectorValue>&) {
                return VectorValue(std::vector<double>{1.0, 2.0});
            },
            adaptive::estimation_policies{
                VectorSignedCorrectionError{},
                [](const auto& local) {
                    return local.correction.max_abs();
                },
            }
        );

        const auto active = vector_geometry.simplices().active_simplices();
        const auto active_ids = std::vector<core::SimplexId>(active.begin(), active.end());
        auto previewless_evaluations = std::int64_t{0};
        const auto previewless_estimates = adaptive::estimate_simplices(
            vector_geometry,
            integrand,
            active_ids,
            0,
            previewless_evaluations
        );
        assert(previewless_estimates.size() == 1);
        assert(previewless_evaluations == 2);
        assert(previewless_estimates.front().preview.size() == 2);
        assert(previewless_estimates.front().correction.size() == 2);
        assert(previewless_estimates.front().correction.max_abs() < 1e-12);

        const auto vector_result = adaptive::run(vector_geometry, integrand, adaptive::Options{
            .target_error = 3.0,
            .max_refinements = 1,
            .preview_depth = 1,
        });
        assert(vector_result.converged);
        assert(vector_result.integral.size() == 2);
        assert(vector_result.correction.size() == 2);
    }

    return 0;
}
