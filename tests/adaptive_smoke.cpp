#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/adaptive/dense_value.h"
#include "adaptivesimplex/adaptive/refinement_queue.h"
#include "adaptivesimplex/adaptive/simplex_integrand.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;

struct VectorSignedCorrectionError {
    template <class IntegralValue>
    using state_type = adaptive::empty_stopping_accumulator;

    template <class IntegralValue> state_type<IntegralValue> zero() const {
        return {};
    }

    template <class IntegralValue>
    void add_local_estimate(state_type<IntegralValue>&, const IntegralValue&) const {}

    template <class IntegralValue>
    void remove_local_estimate(state_type<IntegralValue>&, const IntegralValue&) const {}

    template <class IntegralValue>
    double error(const state_type<IntegralValue>&,
                 const IntegralValue& global_correction) const {
        return global_correction.max_abs();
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

struct SumIntrinsicError {
    template <class IntegralValue> using state_type = double;

    template <class IntegralValue> double zero() const {
        return 0.0;
    }

    template <class IntegralValue>
    void add_local_estimate(double& accumulator,
                            const IntegralValue& local_estimate) const {
        accumulator += local_estimate.intrinsic_error;
    }

    template <class IntegralValue>
    void remove_local_estimate(double& accumulator,
                               const IntegralValue& local_estimate) const {
        accumulator -= local_estimate.intrinsic_error;
    }

    template <class IntegralValue>
    double error(const double& accumulator, const IntegralValue&) const {
        return accumulator;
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

    adaptive::SimplexEstimate<double>
    estimate_simplex(core::Geometry&, core::SimplexId simplex_id,
                     std::uint32_t) const {
        const double correction = simplex_id == 0 ? 1.0 : -1.0;
        return adaptive::SimplexEstimate<double>{
            .coarse = 0.0,
            .correction = correction,
            .refinement_score = std::abs(correction),
        };
    }
};

struct TrackedValue {
    static inline size_t live_payloads = 0;
    static inline size_t peak_payloads = 0;

    struct Payload {
        double value = 0.0;

        explicit Payload(double initial = 0.0)
            : value(initial) {
            ++live_payloads;
            peak_payloads = std::max(peak_payloads, live_payloads);
        }

        Payload(const Payload& other)
            : Payload(other.value) {}

        ~Payload() {
            --live_payloads;
        }
    };

    std::unique_ptr<Payload> payload;

    TrackedValue() = default;

    explicit TrackedValue(double initial)
        : payload(std::make_unique<Payload>(initial)) {}

    TrackedValue(const TrackedValue& other)
        : payload(other.payload ? std::make_unique<Payload>(*other.payload) : nullptr) {}

    TrackedValue& operator=(const TrackedValue& other) {
        payload = other.payload ? std::make_unique<Payload>(*other.payload) : nullptr;
        return *this;
    }

    TrackedValue(TrackedValue&&) noexcept = default;
    TrackedValue& operator=(TrackedValue&&) noexcept = default;

    TrackedValue& operator+=(const TrackedValue& other) {
        if (other.payload) {
            if (!payload) {
                payload = std::make_unique<Payload>();
            }
            payload->value += other.payload->value;
        }
        return *this;
    }

    TrackedValue& operator-=(const TrackedValue& other) {
        if (other.payload) {
            if (!payload) {
                payload = std::make_unique<Payload>();
            }
            payload->value -= other.payload->value;
        }
        return *this;
    }

    friend double abs(const TrackedValue& tracked) {
        return tracked.payload ? std::abs(tracked.payload->value) : 0.0;
    }

    static void reset_counts() {
        assert(live_payloads == 0);
        peak_payloads = 0;
    }
};

struct TrackedIntegrand {
    using vertex_value_type = double;
    using integral_value_type = TrackedValue;

    core::VertexCache<double>& vertex_cache;

    core::VertexCache<double>& cache() {
        return vertex_cache;
    }

    adaptive::signed_correction_error stopping_global_error() const {
        return {};
    }

    double evaluate_vertex(core::Geometry&, core::VertexId vertex_id) const {
        return static_cast<double>(vertex_id);
    }

    adaptive::SimplexEstimate<TrackedValue>
    estimate_simplex(core::Geometry&, core::SimplexId, std::uint32_t) const {
        return adaptive::SimplexEstimate<TrackedValue>{
            .coarse = TrackedValue(1.0),
            .correction = TrackedValue(0.25),
            .refinement_score = 0.0,
        };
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

            adaptive::SimplexEstimate<double>
            estimate_simplex(core::Geometry&, core::SimplexId simplex_id,
                             std::uint32_t) {
                if (simplex_id == 0) {
                    ++parent_estimate_calls;
                }
                const double correction = simplex_id == 0 ? 1.0 : 0.1;
                const double coarse = simplex_id == 0 ? 10.0 : 5.5;
                return adaptive::SimplexEstimate<double>{
                    .coarse = coarse,
                    .correction = correction,
                    .refinement_score = std::abs(correction),
                };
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
                SumIntrinsicError{},
                [](const auto& local) {
                    assert(local.preview_ids.size() == 1);
                    assert(local.preview_ids.front() == local.simplex_id);
                    return local.coarse.intrinsic_error;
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
        adaptive::evaluate_vertices(
            vector_geometry,
            integrand,
            active_ids,
            0,
            previewless_evaluations
        );
        const auto previewless_estimate =
            integrand.estimate_simplex(vector_geometry, active_ids.front(), 0);
        assert(previewless_evaluations == 2);
        assert(previewless_estimate.coarse.size() == 2);
        assert(previewless_estimate.correction.size() == 2);
        assert(previewless_estimate.correction.max_abs() < 1e-12);

        const auto vector_result = adaptive::run(vector_geometry, integrand, adaptive::Options{
            .target_error = 3.0,
            .max_refinements = 1,
            .preview_depth = 1,
        });
        assert(vector_result.converged);
        assert(vector_result.integral.size() == 2);
        assert(vector_result.correction.size() == 2);
    }

    {
        TrackedValue::reset_counts();
        auto geometry = core::root_geometry(1, 6);
        const auto active_count = geometry.simplices().n_active();
        auto cache = core::VertexCache<double>{};
        auto integrand = TrackedIntegrand{cache};
        auto live_at_initial_observer = size_t{0};

        const auto observer = [&](const adaptive::StepEvent<TrackedValue>& event) {
            if (event.phase == adaptive::StepPhase::initial) {
                live_at_initial_observer = TrackedValue::live_payloads;
            }
        };

        {
            const auto result = adaptive::run(geometry, integrand, adaptive::Options{
                .target_error = 1e9,
                .max_refinements = 0,
                .preview_depth = 1,
            }, observer);
            assert(result.converged);
            assert(live_at_initial_observer == active_count + 2);
            assert(TrackedValue::peak_payloads <= active_count + 4);
            assert(TrackedValue::live_payloads == 2);
        }
        assert(TrackedValue::live_payloads == 0);
    }

    return 0;
}
