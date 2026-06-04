#pragma once

#include "adaptive/refinement_queue.h"
#include "core/geometry.h"
#include "core/vertex_cache.h"
#include "tight_binding/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace adaptivesimplex::tight_binding {

template <class Evaluator, class Cache, class VertexEvaluator>
class ChargeIntegrator {
public:
    ChargeIntegrator(
        core::Geometry &geometry,
        Evaluator &evaluator,
        Cache &cache,
        VertexEvaluator evaluate_vertex
    )
        : geometry_(geometry),
          evaluator_(evaluator),
          cache_(cache),
          evaluate_vertex_(evaluate_vertex) {}

    ChargeResult solve(double filling, const ChargeOptions &options) {
        double bound = evaluator_.spectral_bound() + 1.0;
        double lower = -bound;
        double upper = bound;
        std::int64_t integration_calls = 0;
        std::int64_t evaluator_evals = 0;
        std::int64_t refinements = 0;
        std::int64_t remaining = options.max_refinements;
        const std::uint32_t preview_depth = std::max<std::uint32_t>(options.preview_depth, 1);

        expand_mu_bracket(
            filling,
            lower,
            upper,
            preview_depth,
            integration_calls,
            evaluator_evals
        );

        double mu = std::clamp(options.mu_guess, lower, upper);
        if (!(lower < mu && mu < upper)) {
            mu = 0.5 * (lower + upper);
        }

        ChargeResult result;
        result.mu = mu;
        const double charge_tol = std::max(options.charge_tol, std::numeric_limits<double>::epsilon());
        const double filling_tol = std::max(options.filling_tol, std::numeric_limits<double>::epsilon());

        while (true) {
            ChargeOptions root_options = options;
            root_options.filling_tol = std::max(
                0.25 * filling_tol,
                std::numeric_limits<double>::epsilon()
            );
            const auto root = solve_mu_on_preview(
                filling,
                mu,
                lower,
                upper,
                root_options,
                preview_depth,
                integration_calls,
                evaluator_evals
            );
            mu = root.mu;
            result.mu = mu;
            result.root_iterations = root.iterations;
            result.dcharge_dmu = root.derivative;

            const auto coarse = evaluate_charge_counted(
                mu,
                0,
                integration_calls,
                evaluator_evals
            );
            const auto preview = evaluate_charge_counted(
                mu,
                preview_depth,
                integration_calls,
                evaluator_evals
            );
            if (coarse.owner_ids != preview.owner_ids) {
                throw std::runtime_error("ChargeIntegrator: coarse/preview owner mismatch");
            }

            double signed_charge_error = 0.0;
            adaptive::RefinementQueue queue;
            for (size_t index = 0; index < preview.owner_ids.size(); ++index) {
                const double indicator = preview.owner_charges[index] - coarse.owner_charges[index];
                signed_charge_error += indicator;
                queue.push(preview.owner_ids[index], std::abs(indicator));
            }
            const double charge_error = std::abs(signed_charge_error);

            result.charge = preview.total_charge;
            result.charge_error = charge_error;

            if (
                std::abs(preview.total_charge - filling) <= filling_tol &&
                charge_error <= charge_tol
            ) {
                result.converged = true;
                break;
            }

            if (charge_error <= charge_tol || remaining == 0) {
                throw std::runtime_error("Adaptive charge integration did not converge");
            }

            const double target_reduction = charge_error - charge_tol;
            const auto selected_ids = queue.select_for_reduction(target_reduction, remaining);
            if (selected_ids.empty()) {
                throw std::runtime_error("Adaptive charge integration did not converge");
            }

            geometry_.refine_active(selected_ids);
            const auto refined_count = static_cast<std::int64_t>(selected_ids.size());
            refinements += refined_count;
            if (remaining > 0) {
                remaining -= refined_count;
                if (remaining < 0) {
                    throw std::runtime_error("Adaptive charge integration did not converge");
                }
            }
        }

        result.charge_integration_calls = integration_calls;
        result.evaluator_evals = evaluator_evals;
        result.refinements = refinements;
        result.n_active_simplices = static_cast<std::int64_t>(geometry_.simplices().n_active());
        result.n_active_vertices = static_cast<std::int64_t>(geometry_.n_active_vertices());
        return result;
    }

private:
    struct ChargeEvalResult {
        double total_charge = 0.0;
        double total_derivative = 0.0;
        bool derivative_exact = true;
        std::vector<core::SimplexId> owner_ids;
        std::vector<double> owner_charges;
        std::int64_t evaluator_evals = 0;
    };

    struct RootSolveResult {
        double mu = 0.0;
        double charge = 0.0;
        double derivative = 0.0;
        std::int64_t iterations = 0;
    };

    ChargeEvalResult evaluate_charge(double mu, std::uint32_t depth) {
        ChargeEvalResult result;
        const auto active_simplices = geometry_.simplices().active_simplices();
        result.owner_ids.assign(active_simplices.begin(), active_simplices.end());
        result.owner_charges.resize(result.owner_ids.size(), 0.0);
        ensure_vertices(result.owner_ids, depth);

        for (size_t owner_index = 0; owner_index < result.owner_ids.size(); ++owner_index) {
            double owner_charge = 0.0;
            double owner_derivative = 0.0;
            bool owner_exact = true;
            const auto descendant_ids = geometry_.preview_active(result.owner_ids[owner_index], depth);
            for (const auto descendant_id : descendant_ids) {
                evaluator_.evaluate_charge_simplex(
                    descendant_id,
                    mu,
                    owner_charge,
                    owner_derivative,
                    owner_exact
                );
                result.evaluator_evals += static_cast<std::int64_t>(evaluator_.ndof());
            }
            result.owner_charges[owner_index] = owner_charge;
            result.total_charge += owner_charge;
            result.total_derivative += owner_derivative;
            result.derivative_exact = result.derivative_exact && owner_exact;
        }
        return result;
    }

    void ensure_vertices(std::span<const core::SimplexId> simplex_ids, std::uint32_t depth) {
        const auto missing = geometry_.missing_vertices(simplex_ids, cache_, depth);
        if (missing.empty()) {
            return;
        }
        std::vector<typename Cache::value_type> values;
        values.reserve(missing.size());
        for (const auto vertex_id : missing) {
            values.push_back(evaluate_vertex_(geometry_, vertex_id));
        }
        cache_.insert_many(missing, std::move(values));
    }

    ChargeEvalResult evaluate_charge_counted(
        double mu,
        std::uint32_t depth,
        std::int64_t &integration_calls,
        std::int64_t &evaluator_evals
    ) {
        ++integration_calls;
        auto result = evaluate_charge(mu, depth);
        evaluator_evals += result.evaluator_evals;
        return result;
    }

    RootSolveResult solve_mu_on_preview(
        double filling,
        double mu_guess,
        double lower,
        double upper,
        const ChargeOptions &options,
        std::uint32_t preview_depth,
        std::int64_t &integration_calls,
        std::int64_t &evaluator_evals
    ) {
        auto lower_eval = evaluate_charge_counted(
            lower,
            preview_depth,
            integration_calls,
            evaluator_evals
        );
        auto upper_eval = evaluate_charge_counted(
            upper,
            preview_depth,
            integration_calls,
            evaluator_evals
        );
        double lower_charge = lower_eval.total_charge;
        double upper_charge = upper_eval.total_charge;
        double mu = std::clamp(mu_guess, lower, upper);
        if (!(lower < mu && mu < upper)) {
            mu = 0.5 * (lower + upper);
        }

        double last_derivative = std::numeric_limits<double>::quiet_NaN();
        RootSolveResult result;
        const std::int64_t max_iterations =
            options.max_mu_iterations < 0
                ? std::numeric_limits<std::int64_t>::max()
                : std::max<std::int64_t>(options.max_mu_iterations, 1);

        for (std::int64_t iteration = 1; iteration <= max_iterations; ++iteration) {
            const auto summary = evaluate_charge_counted(
                mu,
                preview_depth,
                integration_calls,
                evaluator_evals
            );
            const double residual = summary.total_charge - filling;
            if (std::abs(residual) <= options.filling_tol) {
                result.mu = mu;
                result.charge = summary.total_charge;
                result.derivative = last_derivative;
                result.iterations = iteration;
                return result;
            }

            if (residual < 0.0) {
                lower = mu;
                lower_charge = summary.total_charge;
            } else {
                upper = mu;
                upper_charge = summary.total_charge;
            }

            if (upper - lower <= options.mu_xtol) {
                result.mu = 0.5 * (lower + upper);
                result.charge = summary.total_charge;
                result.derivative = last_derivative;
                result.iterations = iteration;
                return result;
            }

            double slope =
                summary.derivative_exact && std::isfinite(summary.total_derivative) &&
                        summary.total_derivative > 0.0
                    ? summary.total_derivative
                    : std::numeric_limits<double>::quiet_NaN();
            if (!std::isfinite(slope) || slope <= 0.0) {
                slope = (upper_charge - lower_charge) / (upper - lower);
            }
            last_derivative = slope;

            double candidate = std::numeric_limits<double>::quiet_NaN();
            if (slope > 0.0 && std::isfinite(slope)) {
                candidate = mu - residual / slope;
            }
            if (!std::isfinite(candidate) || candidate <= lower || candidate >= upper) {
                candidate = 0.5 * (lower + upper);
            }
            mu = candidate;
        }

        const double midpoint = 0.5 * (lower + upper);
        const auto summary = evaluate_charge_counted(
            midpoint,
            preview_depth,
            integration_calls,
            evaluator_evals
        );
        double slope = last_derivative;
        if (!std::isfinite(slope) || slope <= 0.0) {
            slope = (upper_charge - lower_charge) / (upper - lower);
        }
        result.mu = midpoint;
        result.charge = summary.total_charge;
        result.derivative = slope;
        result.iterations = max_iterations;
        return result;
    }

    void expand_mu_bracket(
        double filling,
        double &lower,
        double &upper,
        std::uint32_t preview_depth,
        std::int64_t &integration_calls,
        std::int64_t &evaluator_evals
    ) {
        auto lower_eval = evaluate_charge_counted(
            lower,
            preview_depth,
            integration_calls,
            evaluator_evals
        );
        auto upper_eval = evaluate_charge_counted(
            upper,
            preview_depth,
            integration_calls,
            evaluator_evals
        );
        double lower_charge = lower_eval.total_charge;
        double upper_charge = upper_eval.total_charge;
        while (lower_charge > filling || upper_charge < filling) {
            lower *= 2.0;
            upper *= 2.0;
            lower_eval = evaluate_charge_counted(
                lower,
                preview_depth,
                integration_calls,
                evaluator_evals
            );
            upper_eval = evaluate_charge_counted(
                upper,
                preview_depth,
                integration_calls,
                evaluator_evals
            );
            lower_charge = lower_eval.total_charge;
            upper_charge = upper_eval.total_charge;
        }
    }

    core::Geometry &geometry_;
    Evaluator &evaluator_;
    Cache &cache_;
    VertexEvaluator evaluate_vertex_;
};

}  // namespace adaptivesimplex::tight_binding
