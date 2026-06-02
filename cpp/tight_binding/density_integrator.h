#pragma once

#include "tight_binding/density_components.h"
#include "core/geometry.h"
#include "core/refinement_queue.h"
#include "tight_binding/types.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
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
        DensityResult result;
        result.estimate.assign(components.component_count(), std::complex<double>(0.0, 0.0));
        std::vector<std::complex<double>> total_error_vector(
            components.component_count(),
            std::complex<double>(0.0, 0.0)
        );
        core::RefinementQueue queue;
        std::int64_t remaining = options.max_refinements;
        const std::int64_t preview_depth = std::max<std::int64_t>(options.preview_depth, 1);

        for (const auto simplex_id : geometry_.active_simplex_ids_vector()) {
            const auto leaf = build_leaf_contribution(simplex_id, mu, components, preview_depth);
            for (size_t comp = 0; comp < components.component_count(); ++comp) {
                result.estimate[comp] += leaf.preview_value[comp];
                total_error_vector[comp] += leaf.error_vector[comp];
            }
            queue.push(simplex_id, leaf.indicator);
            result.evaluator_evals += leaf.evaluator_evals;
        }

        while (true) {
            const double global_error = accumulated_error_scalar(total_error_vector);
            if (global_error <= options.density_atol) {
                result.converged = true;
                break;
            }
            if (remaining == 0) {
                throw std::runtime_error("Adaptive density integration did not converge");
            }

            const double target_reduction = global_error - options.density_atol;
            const auto selected_ids = queue.select_for_reduction(target_reduction, remaining);
            if (selected_ids.empty()) {
                throw std::runtime_error("Adaptive density integration did not converge");
            }

            for (const auto parent_id : selected_ids) {
                const auto parent = build_leaf_contribution(
                    parent_id,
                    mu,
                    components,
                    preview_depth
                );
                for (size_t comp = 0; comp < components.component_count(); ++comp) {
                    result.estimate[comp] -= parent.preview_value[comp];
                    total_error_vector[comp] -= parent.error_vector[comp];
                }
                result.evaluator_evals += parent.evaluator_evals;
            }

            const auto batch = geometry_.refine_simplices(selected_ids, preview_depth);
            result.refinements += batch.refinements;
            if (remaining > 0) {
                remaining -= batch.refinements;
                if (remaining < 0) {
                    throw std::runtime_error("Adaptive density integration did not converge");
                }
            }

            for (const auto child_id : batch.child_ids) {
                const auto leaf = build_leaf_contribution(child_id, mu, components, preview_depth);
                for (size_t comp = 0; comp < components.component_count(); ++comp) {
                    result.estimate[comp] += leaf.preview_value[comp];
                    total_error_vector[comp] += leaf.error_vector[comp];
                }
                queue.push(child_id, leaf.indicator);
                result.evaluator_evals += leaf.evaluator_evals;
            }
        }

        result.error_vector.assign(components.component_count(), 0.0);
        result.error_scalar = 0.0;
        for (size_t comp = 0; comp < components.component_count(); ++comp) {
            const double error = std::abs(total_error_vector[comp]);
            result.error_vector[comp] = error;
            result.error_scalar = std::max(result.error_scalar, error);
        }
        result.n_leaves = static_cast<std::int64_t>(geometry_.n_active());
        result.n_leaf_vertices = static_cast<std::int64_t>(geometry_.n_leaf_vertices());
        return result;
    }

private:
    struct LeafContribution {
        std::vector<std::complex<double>> coarse_value;
        std::vector<std::complex<double>> preview_value;
        std::vector<std::complex<double>> error_vector;
        double indicator = 0.0;
        std::int64_t evaluator_evals = 0;
    };

    LeafContribution build_leaf_contribution(
        std::int64_t simplex_id,
        double mu,
        const DensityComponents &components,
        std::int64_t preview_depth
    ) {
        LeafContribution leaf;
        const auto coarse = evaluator_.evaluate_density_simplex(simplex_id, mu, components);
        leaf.coarse_value = coarse.estimate;
        leaf.preview_value.assign(components.component_count(), std::complex<double>(0.0, 0.0));
        leaf.error_vector.assign(components.component_count(), std::complex<double>(0.0, 0.0));
        leaf.evaluator_evals = coarse.evaluator_evals;

        std::vector<std::int64_t> preview_ids;
        geometry_.descendant_leaves_into(simplex_id, preview_depth, preview_ids);
        for (const auto preview_id : preview_ids) {
            const auto preview_value =
                evaluator_.evaluate_density_simplex(preview_id, mu, components);
            for (size_t comp = 0; comp < components.component_count(); ++comp) {
                leaf.preview_value[comp] += preview_value.estimate[comp];
            }
            leaf.evaluator_evals += preview_value.evaluator_evals;
        }

        for (size_t comp = 0; comp < components.component_count(); ++comp) {
            leaf.error_vector[comp] = leaf.preview_value[comp] - leaf.coarse_value[comp];
            leaf.indicator = std::max(leaf.indicator, std::abs(leaf.error_vector[comp]));
        }
        return leaf;
    }

    static double accumulated_error_scalar(
        const std::vector<std::complex<double>> &total_error_vector
    ) {
        double max_error = 0.0;
        for (const auto &error : total_error_vector) {
            max_error = std::max(max_error, std::abs(error));
        }
        return max_error;
    }

    core::Geometry &geometry_;
    Evaluator &evaluator_;
};

}  // namespace adaptivesimplex::tight_binding
