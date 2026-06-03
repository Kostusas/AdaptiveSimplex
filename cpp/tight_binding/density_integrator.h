#pragma once

#include "adaptive/adaptive_loop.h"
#include "core/geometry.h"
#include "tight_binding/density_components.h"
#include "tight_binding/types.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace adaptivesimplex::tight_binding {

template <class Evaluator>
class DensityIntegrator {
public:
    DensityIntegrator(core::Geometry &geometry, Evaluator &evaluator)
        : geometry_(geometry), evaluator_(evaluator) {}

    DensityResult integrate(
        double mu,
        const DensityComponents &components,
        const DensityOptions &options
    ) {
        DensityProblem problem(geometry_, evaluator_, mu, components);
        const auto adaptive = adaptive::refine_to_target(
            geometry_,
            problem,
            adaptive::AdaptiveLoopOptions{
                .target_error = options.density_atol,
                .max_refinements = options.max_refinements,
                .preview_depth = options.preview_depth,
            }
        );

        DensityResult result;
        result.estimate = adaptive.value;
        result.error_vector.assign(components.component_count(), 0.0);
        for (size_t comp = 0; comp < components.component_count(); ++comp) {
            result.error_vector[comp] = std::abs(adaptive.signed_error[comp]);
        }
        result.error_scalar = adaptive.error_scalar;
        result.evaluator_evals = adaptive.work;
        result.refinements = adaptive.refinements;
        result.n_active_simplices = static_cast<std::int64_t>(geometry_.simplices().n_active());
        result.n_active_vertices = static_cast<std::int64_t>(geometry_.n_active_vertices());
        result.converged = adaptive.converged;
        return result;
    }

private:
    class DensityProblem {
    public:
        using value_type = std::vector<std::complex<double>>;

        DensityProblem(
            core::Geometry &geometry,
            Evaluator &evaluator,
            double mu,
            const DensityComponents &components
        )
            : geometry_(geometry), evaluator_(evaluator), mu_(mu), components_(components) {}

        value_type zero() const {
            return value_type(components_.component_count(), std::complex<double>(0.0, 0.0));
        }

        void add_to(value_type &target, const value_type &value) const {
            for (size_t comp = 0; comp < components_.component_count(); ++comp) {
                target[comp] += value[comp];
            }
        }

        void subtract_from(value_type &target, const value_type &value) const {
            for (size_t comp = 0; comp < components_.component_count(); ++comp) {
                target[comp] -= value[comp];
            }
        }

        double error_scalar(const value_type &error_vector) const {
            double max_error = 0.0;
            for (const auto &error : error_vector) {
                max_error = std::max(max_error, std::abs(error));
            }
            return max_error;
        }

        adaptive::SimplexContribution<value_type> estimate_simplex(
            core::SimplexId simplex_id,
            std::uint32_t preview_depth
        ) {
            adaptive::SimplexContribution<value_type> result;
            const auto coarse = evaluator_.evaluate_density_simplex(simplex_id, mu_, components_);
            result.value = coarse.estimate;
            result.signed_error = zero();
            result.work = coarse.evaluator_evals;

            const auto preview_ids = geometry_.preview_active(simplex_id, preview_depth);
            auto preview_sum = zero();
            for (const auto preview_id : preview_ids) {
                const auto preview = evaluator_.evaluate_density_simplex(preview_id, mu_, components_);
                add_to(preview_sum, preview.estimate);
                result.work += preview.evaluator_evals;
            }

            for (size_t comp = 0; comp < components_.component_count(); ++comp) {
                result.signed_error[comp] = preview_sum[comp] - result.value[comp];
                result.error = std::max(result.error, std::abs(result.signed_error[comp]));
            }
            return result;
        }

    private:
        core::Geometry &geometry_;
        Evaluator &evaluator_;
        double mu_ = 0.0;
        const DensityComponents &components_;
    };

    core::Geometry &geometry_;
    Evaluator &evaluator_;
};

}  // namespace adaptivesimplex::tight_binding
