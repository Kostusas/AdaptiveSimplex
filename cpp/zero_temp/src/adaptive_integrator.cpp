#include "adaptive_integrator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <nanobind/stl/string.h>

namespace meanfi::zero_temp {

AdaptiveIntegrator::AdaptiveIntegrator(
    Geometry &geometry,
    VertexCache &vertex_cache,
    Float2D keys,
    Int1D component_rows,
    Int1D component_cols,
    Int1D component_key_indices,
    std::int64_t preview_depth,
    double tol
)
    : geometry_(&geometry),
      vertex_cache_(&vertex_cache),
      tol_(tol),
      ndim_(geometry.ndim()),
      ndof_(vertex_cache.ndof()),
      preview_depth_(std::max<std::int64_t>(preview_depth, 1)) {
    initialize_keys(keys);
    initialize_selected_components(component_rows, component_cols, component_key_indices);
}

void AdaptiveIntegrator::initialize_keys(Float2D keys) {
    n_keys_ = keys.shape(0);
    if (keys.shape(1) != ndim_) {
        throw std::runtime_error("AdaptiveIntegrator: key dimension mismatch");
    }
    keys_.assign(keys.data(), keys.data() + n_keys_ * ndim_);
    if (n_keys_ > 0) {
        phase_layout_id_ = vertex_cache_->register_phase_layout(keys_, n_keys_, ndim_);
    }
}

void AdaptiveIntegrator::initialize_selected_components(
    Int1D component_rows,
    Int1D component_cols,
    Int1D component_key_indices
) {
    const size_t count = component_rows.shape(0);
    if (component_cols.shape(0) != count || component_key_indices.shape(0) != count) {
        throw std::runtime_error("AdaptiveIntegrator: selected component arrays must have matching length");
    }

    ncomp_ = count;
    component_pair_groups_.clear();

    struct Component {
        size_t row = 0;
        size_t col = 0;
        size_t key_index = 0;
        size_t component_index = 0;
    };
    std::vector<Component> components;
    components.reserve(count);

    for (size_t index = 0; index < count; ++index) {
        const auto row = component_rows.data()[index];
        const auto col = component_cols.data()[index];
        const auto key_index = component_key_indices.data()[index];
        if (row < 0 || col < 0 || key_index < 0) {
            throw std::runtime_error("AdaptiveIntegrator: selected component indices must be non-negative");
        }
        if (static_cast<size_t>(row) >= ndof_ || static_cast<size_t>(col) >= ndof_) {
            throw std::runtime_error("AdaptiveIntegrator: selected row/column out of bounds");
        }
        if (static_cast<size_t>(key_index) >= n_keys_) {
            throw std::runtime_error("AdaptiveIntegrator: selected key index out of bounds");
        }
        components.push_back(Component{
            static_cast<size_t>(row),
            static_cast<size_t>(col),
            static_cast<size_t>(key_index),
            index
        });
    }

    std::sort(
        components.begin(),
        components.end(),
        [](const Component &lhs, const Component &rhs) {
            return std::tie(lhs.row, lhs.col, lhs.key_index, lhs.component_index) <
                   std::tie(rhs.row, rhs.col, rhs.key_index, rhs.component_index);
        }
    );
    for (const auto &component : components) {
        if (
            component_pair_groups_.empty() ||
            component_pair_groups_.back().row != component.row ||
            component_pair_groups_.back().col != component.col
        ) {
            PairComponentGroup group;
            group.row = component.row;
            group.col = component.col;
            component_pair_groups_.push_back(std::move(group));
        }
        auto &group = component_pair_groups_.back();
        group.key_indices.push_back(component.key_index);
        group.component_indices.push_back(component.component_index);
    }
}

void AdaptiveIntegrator::clear_mu_dependent_caches() {
    leaf_build_count_ = 0;
}

void AdaptiveIntegrator::clear() {
    clear_mu_dependent_caches();
    current_mu_ = std::numeric_limits<double>::quiet_NaN();
}

size_t AdaptiveIntegrator::phase_cache_size() const noexcept {
    if (phase_layout_id_ == std::numeric_limits<size_t>::max()) {
        return 0;
    }
    return vertex_cache_->phase_cache_size(phase_layout_id_);
}

void AdaptiveIntegrator::set_trace_enabled(bool enabled) {
    trace_enabled_ = enabled;
    if (!enabled) {
        clear_trace();
    }
}

void AdaptiveIntegrator::clear_trace() {
    trace_events_.clear();
}

nb::list AdaptiveIntegrator::trace_events() const {
    nb::list out;
    for (const auto &event : trace_events_) {
        nb::dict item;
        item["stage"] = event.stage;
        item["mu"] = event.mu;
        item["levels"] = event.levels;
        item["active_simplices"] = event.active_simplices;
        item["owner_count"] = event.owner_count;
        item["evaluator_evals"] = event.evaluator_evals;
        item["kernel_evals"] = event.kernel_evals;
        item["cached_nodes"] = event.cached_nodes;
        item["n_leaves"] = event.n_leaves;
        item["n_leaf_nodes"] = event.n_leaf_nodes;
        item["subdivisions"] = event.subdivisions;
        item["marked"] = event.marked;
        item["charge"] = event.charge;
        item["derivative"] = event.derivative;
        item["elapsed_s"] = event.elapsed_s;
        out.append(item);
    }
    return out;
}

void AdaptiveIntegrator::append_trace_event(
    const char *stage,
    double mu,
    std::int64_t levels,
    std::int64_t owner_count,
    std::int64_t evaluator_evals,
    std::int64_t subdivisions,
    std::int64_t marked,
    double charge,
    double derivative,
    double elapsed_s
) {
    if (!trace_enabled_) {
        return;
    }
    TraceEvent event;
    event.stage = stage;
    event.mu = mu;
    event.levels = levels;
    event.active_simplices = static_cast<std::int64_t>(geometry_->n_active());
    event.owner_count = owner_count;
    event.evaluator_evals = evaluator_evals;
    event.kernel_evals = static_cast<std::int64_t>(vertex_cache_->n_kernel_evals());
    event.cached_nodes = static_cast<std::int64_t>(vertex_cache_->size());
    event.n_leaves = static_cast<std::int64_t>(geometry_->n_active());
    event.n_leaf_nodes = static_cast<std::int64_t>(geometry_->n_leaf_vertices());
    event.subdivisions = subdivisions;
    event.marked = marked;
    event.charge = charge;
    event.derivative = derivative;
    event.elapsed_s = elapsed_s;
    trace_events_.push_back(std::move(event));
}

void AdaptiveIntegrator::ensure_mu(double mu) {
    if (std::isnan(current_mu_) || std::abs(mu - current_mu_) > tol_) {
        current_mu_ = mu;
        clear_mu_dependent_caches();
    }
}

void AdaptiveIntegrator::ensure_layout_capacity(std::int64_t simplex_id) {
    const size_t needed = static_cast<size_t>(simplex_id) + 1;
    if (layout_cache_.size() >= needed) {
        return;
    }
    layout_cache_.resize(needed);
    layout_ready_.resize(needed, 0);
}

void AdaptiveIntegrator::gather_vertex_entries(
    std::int64_t simplex_id,
    std::vector<const VertexCache::Entry *> &entries
) {
    const auto &vertex_ids = geometry_->simplex_vertex_ids_vector(simplex_id);
    entries.resize(vertex_ids.size());
    for (size_t vertex = 0; vertex < vertex_ids.size(); ++vertex) {
        entries[vertex] = &vertex_cache_->entry_for_vertex(*geometry_, vertex_ids[vertex]);
    }
}

const AdaptiveIntegrator::SimplexLayout &AdaptiveIntegrator::simplex_layout(
    std::int64_t simplex_id,
    const std::vector<const VertexCache::Entry *> &entries
) {
    ensure_layout_capacity(simplex_id);
    if (layout_ready_[static_cast<size_t>(simplex_id)]) {
        return layout_cache_[static_cast<size_t>(simplex_id)];
    }

    const size_t n_vertices = geometry_->simplex_vertex_ids_vector(simplex_id).size();
    SimplexLayout layout;
    layout.simplex_id = simplex_id;
    layout.bands.resize(ndof_);

    for (size_t band = 0; band < ndof_; ++band) {
        auto &band_layout = layout.bands[band];
        band_layout.order.resize(n_vertices);
        std::iota(band_layout.order.begin(), band_layout.order.end(), std::uint8_t{0});
        std::stable_sort(
            band_layout.order.begin(),
            band_layout.order.end(),
            [&](std::uint8_t left, std::uint8_t right) {
                return entries[left]->eigenvalues[band] < entries[right]->eigenvalues[band];
            }
        );
        band_layout.strictly_ordered = true;
        for (size_t pos = 1; pos < n_vertices; ++pos) {
            const double curr = entries[band_layout.order[pos]]->eigenvalues[band];
            const double prev = entries[band_layout.order[pos - 1]]->eigenvalues[band];
            if (curr - prev <= tol_) {
                band_layout.strictly_ordered = false;
                break;
            }
        }
    }

    layout_cache_[static_cast<size_t>(simplex_id)] = std::move(layout);
    layout_ready_[static_cast<size_t>(simplex_id)] = 1;
    return layout_cache_[static_cast<size_t>(simplex_id)];
}

AdaptiveIntegrator::SimplexOccupation AdaptiveIntegrator::simplex_occupation(
    std::int64_t simplex_id,
    double mu,
    const SimplexLayout &layout,
    const std::vector<const VertexCache::Entry *> &entries
) {
    SimplexOccupation occupation;
    occupation.simplex_id = simplex_id;
    occupation.layout = &layout;
    occupation.bands.resize(ndof_);

    for (size_t band = 0; band < ndof_; ++band) {
        const auto &order = layout.bands[band].order;
        const double band_min = entries[order.front()]->eigenvalues[band];
        const double band_max = entries[order.back()]->eigenvalues[band];
        bool half_mask = true;
        for (const auto local_vertex : order) {
            if (std::abs(entries[local_vertex]->eigenvalues[band] - mu) > tol_) {
                half_mask = false;
                break;
            }
        }

        auto &band_occ = occupation.bands[band];
        if (band_min > mu + tol_) {
            band_occ.classification = OccupancyClass::Empty;
        } else if (half_mask) {
            band_occ.classification = OccupancyClass::Half;
        } else if (band_max <= mu + tol_) {
            band_occ.classification = OccupancyClass::Full;
        } else {
            band_occ.classification = OccupancyClass::Cut;
        }
    }

    return occupation;
}

void AdaptiveIntegrator::collect_simplex_ids(
    std::int64_t owner_id,
    std::int64_t levels,
    std::vector<std::int64_t> &out
) {
    out.clear();
    geometry_->descendant_leaves_impl(owner_id, levels, out);
}

nb::tuple AdaptiveIntegrator::evaluate_charge(double mu, std::int64_t levels) {
    auto result = evaluate_charge_impl(mu, levels);
    return nb::make_tuple(
        result.total_charge,
        result.derivative_exact ? result.total_derivative : std::numeric_limits<double>::quiet_NaN(),
        result.derivative_exact,
        make_array(std::vector<std::int64_t>(result.owner_ids), {result.owner_ids.size()}),
        make_array(std::vector<double>(result.owner_charges), {result.owner_charges.size()}),
        result.evaluator_evals
    );
}

AdaptiveIntegrator::ChargeEvalResult AdaptiveIntegrator::evaluate_charge_impl(
    double mu,
    std::int64_t levels
) {
    ChargeEvalResult result;
    result.owner_ids = geometry_->active_simplex_ids_vector();
    result.owner_charges.resize(result.owner_ids.size(), 0.0);

    std::vector<std::int64_t> leaf_ids;
    for (size_t owner_index = 0; owner_index < result.owner_ids.size(); ++owner_index) {
        double owner_charge = 0.0;
        double owner_derivative = 0.0;
        bool owner_exact = true;
        collect_simplex_ids(result.owner_ids[owner_index], levels, leaf_ids);
        for (const auto leaf_id : leaf_ids) {
            evaluate_charge_simplex(leaf_id, mu, owner_charge, owner_derivative, owner_exact);
            result.evaluator_evals += static_cast<std::int64_t>(ndof_);
        }
        result.owner_charges[owner_index] = owner_charge;
        result.total_charge += owner_charge;
        result.total_derivative += owner_derivative;
        result.derivative_exact = result.derivative_exact && owner_exact;
    }
    return result;
}

AdaptiveIntegrator::ChargeEvalResult AdaptiveIntegrator::evaluate_charge_counted(
    double mu,
    std::int64_t levels,
    std::int64_t &integration_calls,
    std::int64_t &evaluator_evals,
    const char *stage
) {
    ++integration_calls;
    const auto t0 = std::chrono::steady_clock::now();
    auto result = evaluate_charge_impl(mu, levels);
    const auto t1 = std::chrono::steady_clock::now();
    evaluator_evals += result.evaluator_evals;
    append_trace_event(
        stage,
        mu,
        levels,
        static_cast<std::int64_t>(result.owner_ids.size()),
        result.evaluator_evals,
        0,
        0,
        result.total_charge,
        result.derivative_exact ? result.total_derivative : std::numeric_limits<double>::quiet_NaN(),
        std::chrono::duration<double>(t1 - t0).count()
    );
    return result;
}

void AdaptiveIntegrator::evaluate_charge_simplex(
    std::int64_t simplex_id,
    double mu,
    double &charge,
    double &derivative,
    bool &derivative_exact
) {
    std::vector<const VertexCache::Entry *> entries;
    gather_vertex_entries(simplex_id, entries);
    const auto &layout = simplex_layout(simplex_id, entries);
    const auto occupation = simplex_occupation(simplex_id, mu, layout, entries);
    const size_t n_vertices = entries.size();
    const double volume = geometry_->simplex_volume(simplex_id);

    std::vector<double> sorted_energies(n_vertices);
    std::vector<double> simplex_weights(n_vertices, 0.0);

    for (size_t band = 0; band < ndof_; ++band) {
        const auto classification = occupation.bands[band].classification;
        if (classification == OccupancyClass::Empty) {
            continue;
        }
        if (classification == OccupancyClass::Full) {
            charge += volume;
            continue;
        }
        if (classification == OccupancyClass::Half) {
            charge += 0.5 * volume;
            continue;
        }

        const auto &order = layout.bands[band].order;
        for (size_t pos = 0; pos < n_vertices; ++pos) {
            sorted_energies[pos] = entries[order[pos]]->eigenvalues[band];
        }

        if (layout.bands[band].strictly_ordered) {
            const double *weights = nullptr;
            if (ndim_ > 3) {
                std::fill(simplex_weights.begin(), simplex_weights.end(), 0.0);
                for (size_t vertex = 0; vertex < n_vertices; ++vertex) {
                    double denom = 1.0;
                    for (size_t other = 0; other < n_vertices; ++other) {
                        if (other == vertex) {
                            continue;
                        }
                        denom *= sorted_energies[vertex] - sorted_energies[other];
                    }
                    simplex_weights[vertex] = 1.0 / denom;
                }
                weights = simplex_weights.data();
            }
            const auto [fraction, dfraction] = simplex_rules::simplex_fraction_and_derivative(
                sorted_energies.data(),
                mu,
                ndim_,
                weights,
                tol_
            );
            charge += volume * fraction;
            derivative += volume * dfraction;
            continue;
        }

        derivative_exact = false;
        const auto fractions = simplex_rules::occupied_linear_moment_fractions(
            sorted_energies.data(),
            ndim_,
            mu,
            tol_
        );
        charge += volume * std::accumulate(fractions.begin(), fractions.end(), 0.0);
    }
}

AdaptiveIntegrator::RootSolveResult AdaptiveIntegrator::solve_mu_on_preview(
    double filling,
    double mu_guess,
    double lower,
    double upper,
    const ChargeSolveOptions &options,
    std::int64_t &integration_calls,
    std::int64_t &evaluator_evals
) {
    auto lower_eval = evaluate_charge_counted(
        lower,
        preview_depth_,
        integration_calls,
        evaluator_evals,
        "root_preview_bound"
    );
    auto upper_eval = evaluate_charge_counted(
        upper,
        preview_depth_,
        integration_calls,
        evaluator_evals,
        "root_preview_bound"
    );
    double lower_charge = lower_eval.total_charge;
    double upper_charge = upper_eval.total_charge;
    double mu = std::clamp(mu_guess, lower, upper);
    if (!(lower < mu && mu < upper)) {
        mu = 0.5 * (lower + upper);
    }

    double last_derivative = std::numeric_limits<double>::quiet_NaN();
    RootSolveResult result;

    for (std::int64_t iteration = 1; iteration <= options.max_mu_iterations; ++iteration) {
        const auto summary = evaluate_charge_counted(
            mu,
            preview_depth_,
            integration_calls,
            evaluator_evals,
            "root_preview_trial"
        );
        const double residual = summary.total_charge - filling;
        if (std::abs(residual) <= options.charge_tol) {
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
        preview_depth_,
        integration_calls,
        evaluator_evals,
        "root_preview_final"
    );
    double slope = last_derivative;
    if (!std::isfinite(slope) || slope <= 0.0) {
        slope = (upper_charge - lower_charge) / (upper - lower);
    }
    result.mu = midpoint;
    result.charge = summary.total_charge;
    result.derivative = slope;
    result.iterations = options.max_mu_iterations;
    return result;
}

void AdaptiveIntegrator::expand_mu_bracket(
    double filling,
    double &lower,
    double &upper,
    std::int64_t &integration_calls,
    std::int64_t &evaluator_evals
) {
    auto lower_eval = evaluate_charge_counted(
        lower,
        preview_depth_,
        integration_calls,
        evaluator_evals,
        "bracket_preview"
    );
    auto upper_eval = evaluate_charge_counted(
        upper,
        preview_depth_,
        integration_calls,
        evaluator_evals,
        "bracket_preview"
    );
    double lower_charge = lower_eval.total_charge;
    double upper_charge = upper_eval.total_charge;
    while (lower_charge > filling || upper_charge < filling) {
        lower *= 2.0;
        upper *= 2.0;
        lower_eval = evaluate_charge_counted(
            lower,
            preview_depth_,
            integration_calls,
            evaluator_evals,
            "bracket_preview"
        );
        upper_eval = evaluate_charge_counted(
            upper,
            preview_depth_,
            integration_calls,
            evaluator_evals,
            "bracket_preview"
        );
        lower_charge = lower_eval.total_charge;
        upper_charge = upper_eval.total_charge;
    }
}

std::vector<std::int64_t> AdaptiveIntegrator::bulk_mark(
    const std::vector<std::int64_t> &owner_ids,
    const std::vector<double> &indicators,
    double max_indicator,
    double bulk_theta
) {
    if (owner_ids.empty() || max_indicator <= 0.0) {
        return {};
    }
    std::vector<std::int64_t> marked;
    const double threshold = bulk_theta * max_indicator;
    size_t best_index = 0;
    for (size_t index = 0; index < owner_ids.size(); ++index) {
        if (indicators[index] > indicators[best_index]) {
            best_index = index;
        }
        if (indicators[index] >= threshold && indicators[index] > 0.0) {
            marked.push_back(owner_ids[index]);
        }
    }
    if (marked.empty() && indicators[best_index] > 0.0) {
        marked.push_back(owner_ids[best_index]);
    }
    return marked;
}

ChargeSolveResult AdaptiveIntegrator::solve_mu_and_refine(
    double filling,
    const ChargeSolveOptions &options
) {
    double bound = vertex_cache_->spectral_bound() + 1.0;
    double lower = -bound;
    double upper = bound;
    std::int64_t integration_calls = 0;
    std::int64_t evaluator_evals = 0;
    std::int64_t refinements = 0;
    std::int64_t remaining = options.max_subdivisions;

    expand_mu_bracket(filling, lower, upper, integration_calls, evaluator_evals);

    double mu = std::clamp(options.mu_guess, lower, upper);
    if (!(lower < mu && mu < upper)) {
        mu = 0.5 * (lower + upper);
    }

    ChargeSolveResult result;
    result.mu = mu;
    result.converged = false;

    while (true) {
        ChargeSolveOptions root_options = options;
        root_options.charge_tol = std::max(
            0.25 * options.charge_tol,
            std::numeric_limits<double>::epsilon()
        );
        const auto root = solve_mu_on_preview(
            filling,
            mu,
            lower,
            upper,
            root_options,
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
            evaluator_evals,
            "error_coarse"
        );
        const auto preview = evaluate_charge_counted(
            mu,
            preview_depth_,
            integration_calls,
            evaluator_evals,
            "error_preview"
        );
        if (coarse.owner_ids != preview.owner_ids) {
            throw std::runtime_error("AdaptiveIntegrator: coarse/preview owner mismatch");
        }

        std::vector<double> indicators(preview.owner_ids.size(), 0.0);
        double indicator_max = 0.0;
        for (size_t index = 0; index < preview.owner_ids.size(); ++index) {
            indicators[index] = std::abs(preview.owner_charges[index] - coarse.owner_charges[index]);
            indicator_max = std::max(indicator_max, indicators[index]);
        }

        result.charge = preview.total_charge;
        result.charge_error = indicator_max;
        result.error_estimate_available = true;

        if (std::abs(preview.total_charge - filling) <= options.charge_tol &&
            indicator_max <= options.charge_tol) {
            result.converged = true;
            break;
        }

        if (remaining == 0) {
            throw std::runtime_error("Adaptive zero-temperature charge integration did not converge");
        }

        const auto marked = bulk_mark(
            preview.owner_ids,
            indicators,
            indicator_max,
            options.bulk_theta
        );
        if (marked.empty()) {
            break;
        }

        const auto refine_t0 = std::chrono::steady_clock::now();
        const auto batch = geometry_->refine_marked(marked);
        const auto refine_t1 = std::chrono::steady_clock::now();
        refinements += batch.refinements;
        append_trace_event(
            "charge_refine",
            mu,
            0,
            static_cast<std::int64_t>(preview.owner_ids.size()),
            0,
            batch.refinements,
            static_cast<std::int64_t>(marked.size()),
            preview.total_charge,
            root.derivative,
            std::chrono::duration<double>(refine_t1 - refine_t0).count()
        );
        if (remaining > 0) {
            remaining -= batch.refinements;
            if (remaining < 0) {
                throw std::runtime_error("Adaptive zero-temperature charge integration did not converge");
            }
        }
    }

    result.charge_integration_calls = integration_calls;
    result.evaluator_evals = evaluator_evals;
    result.subdivisions = refinements;
    result.n_leaves = static_cast<std::int64_t>(geometry_->n_active());
    result.n_leaf_nodes = static_cast<std::int64_t>(geometry_->n_leaf_vertices());
    return result;
}

nb::tuple AdaptiveIntegrator::evaluate_density(double mu, std::int64_t levels) {
    ensure_mu(mu);
    const auto result = evaluate_density_impl(mu, levels);
    return nb::make_tuple(
        make_array(
            std::move(std::vector<std::complex<double>>(result.total_estimate)),
            {ncomp_}
        ),
        make_array(std::move(std::vector<std::int64_t>(result.owner_ids)), {result.owner_ids.size()}),
        make_array(
            std::move(std::vector<std::complex<double>>(result.owner_estimates)),
            {result.owner_ids.size(), ncomp_}
        ),
        result.evaluator_evals
    );
}

AdaptiveIntegrator::DensityEvalResult AdaptiveIntegrator::evaluate_density_impl(
    double mu,
    std::int64_t levels
) {
    ensure_mu(mu);
    DensityEvalResult result;
    result.total_estimate.assign(ncomp_, std::complex<double>(0.0, 0.0));
    result.owner_ids = geometry_->active_simplex_ids_vector();
    result.owner_estimates.assign(
        result.owner_ids.size() * ncomp_,
        std::complex<double>(0.0, 0.0)
    );

    std::vector<std::int64_t> leaf_ids;
    for (size_t owner_index = 0; owner_index < result.owner_ids.size(); ++owner_index) {
        leaf_ids.clear();
        collect_simplex_ids(result.owner_ids[owner_index], levels, leaf_ids);
        const size_t base = owner_index * ncomp_;
        for (const auto leaf_id : leaf_ids) {
            const auto value = evaluate_density_simplex(leaf_id);
            for (size_t comp = 0; comp < ncomp_; ++comp) {
                result.owner_estimates[base + comp] += value.estimate[comp];
                result.total_estimate[comp] += value.estimate[comp];
            }
            result.evaluator_evals += value.evaluator_evals;
        }
    }
    return result;
}

AdaptiveIntegrator::LeafDensityContribution AdaptiveIntegrator::build_leaf_contribution(
    std::int64_t simplex_id
) {
    LeafDensityContribution leaf;
    const auto coarse = evaluate_density_simplex(simplex_id);
    leaf.coarse_value = coarse.estimate;
    leaf.preview_value.assign(ncomp_, std::complex<double>(0.0, 0.0));
    leaf.error_vector.assign(ncomp_, std::complex<double>(0.0, 0.0));
    leaf.evaluator_evals = coarse.evaluator_evals;

    std::vector<std::int64_t> preview_ids;
    collect_simplex_ids(simplex_id, preview_depth_, preview_ids);
    for (const auto preview_id : preview_ids) {
        const auto preview_value = evaluate_density_simplex(preview_id);
        for (size_t comp = 0; comp < ncomp_; ++comp) {
            leaf.preview_value[comp] += preview_value.estimate[comp];
        }
        leaf.evaluator_evals += preview_value.evaluator_evals;
    }

    for (size_t comp = 0; comp < ncomp_; ++comp) {
        leaf.error_vector[comp] = leaf.preview_value[comp] - leaf.coarse_value[comp];
        leaf.indicator = std::max(leaf.indicator, std::abs(leaf.error_vector[comp]));
    }

    ++leaf_build_count_;
    return leaf;
}

void AdaptiveIntegrator::accumulate_vertex_band_pair_major(
    std::vector<std::complex<double>> &out,
    std::vector<std::complex<double>> &beta,
    const std::complex<double> *phases,
    const std::complex<double> *eigenvectors,
    size_t band,
    double scale
) const {
    for (size_t key_index = 0; key_index < n_keys_; ++key_index) {
        beta[key_index] = scale * phases[key_index];
    }

    for (const auto &group : component_pair_groups_) {
        const std::complex<double> projector =
            eigenvectors[group.row * ndof_ + band] *
            std::conj(eigenvectors[group.col * ndof_ + band]);
        for (size_t index = 0; index < group.key_indices.size(); ++index) {
            out[group.component_indices[index]] += beta[group.key_indices[index]] * projector;
        }
    }
}

AdaptiveIntegrator::SimplexDensityEstimate AdaptiveIntegrator::evaluate_density_simplex(
    std::int64_t simplex_id
) {
    SimplexDensityEstimate result;
    result.estimate.assign(ncomp_, std::complex<double>(0.0, 0.0));

    std::vector<const VertexCache::Entry *> entries;
    gather_vertex_entries(simplex_id, entries);
    const auto &layout = simplex_layout(simplex_id, entries);
    const auto occupation = simplex_occupation(simplex_id, current_mu_, layout, entries);
    const auto &vertex_ids = geometry_->simplex_vertex_ids_vector(simplex_id);
    const size_t n_vertices = vertex_ids.size();
    const double volume = geometry_->simplex_volume(simplex_id);
    std::vector<double> weights(n_vertices, 0.0);
    std::vector<double> sorted_energies(n_vertices, 0.0);
    std::vector<double> vertex_band_weights(n_vertices * ndof_, 0.0);
    std::vector<std::complex<double>> beta(n_keys_);

    for (size_t band = 0; band < ndof_; ++band) {
        std::fill(weights.begin(), weights.end(), 0.0);
        const auto classification = occupation.bands[band].classification;
        if (classification == OccupancyClass::Empty) {
            continue;
        }

        if (classification == OccupancyClass::Full || classification == OccupancyClass::Half) {
            const double band_factor = classification == OccupancyClass::Half ? 0.5 : 1.0;
            const double weight = volume * band_factor / static_cast<double>(n_vertices);
            std::fill(weights.begin(), weights.end(), weight);
        } else {
            const auto &order = layout.bands[band].order;
            for (size_t pos = 0; pos < n_vertices; ++pos) {
                sorted_energies[pos] = entries[order[pos]]->eigenvalues[band];
            }
            const auto fractions = simplex_rules::occupied_linear_moment_fractions(
                sorted_energies.data(),
                ndim_,
                current_mu_,
                tol_
            );
            for (size_t pos = 0; pos < n_vertices; ++pos) {
                const auto local_vertex = static_cast<size_t>(order[pos]);
                weights[local_vertex] += volume * fractions[pos];
            }
        }

        bool has_nonzero_weight = false;
        for (size_t vertex = 0; vertex < n_vertices; ++vertex) {
            if (weights[vertex] != 0.0) {
                vertex_band_weights[vertex * ndof_ + band] = weights[vertex];
                has_nonzero_weight = true;
            }
        }
        if (has_nonzero_weight) {
            result.evaluator_evals += static_cast<std::int64_t>(n_vertices);
        }
    }

    for (size_t vertex = 0; vertex < n_vertices; ++vertex) {
        const double *band_weights = vertex_band_weights.data() + vertex * ndof_;
        const bool has_weights = std::any_of(
            band_weights,
            band_weights + ndof_,
            [](double weight) { return weight != 0.0; }
        );
        if (!has_weights) {
            continue;
        }
        const auto &phases =
            vertex_cache_->phases_for_vertex(*geometry_, vertex_ids[vertex], phase_layout_id_);
        for (size_t band = 0; band < ndof_; ++band) {
            if (band_weights[band] == 0.0) {
                continue;
            }
            accumulate_vertex_band_pair_major(
                result.estimate,
                beta,
                phases.data(),
                entries[vertex]->eigenvectors.data(),
                band,
                band_weights[band]
            );
        }
    }

    return result;
}

DensityIntegrateResult AdaptiveIntegrator::integrate_density(
    double mu,
    const DensityIntegrateOptions &options
) {
    ensure_mu(mu);
    leaf_build_count_ = 0;

    DensityIntegrateResult result;
    result.error_estimate_available = true;
    result.converged = false;
    result.estimate.assign(ncomp_, std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> total_error_vector(ncomp_, std::complex<double>(0.0, 0.0));

    std::vector<double> leaf_indicators;
    std::vector<std::uint8_t> leaf_indicator_ready;
    std::priority_queue<HeapEntry> leaf_heap;

    auto ensure_indicator_capacity = [&](std::int64_t simplex_id) {
        const size_t needed = static_cast<size_t>(simplex_id) + 1;
        if (leaf_indicators.size() < needed) {
            leaf_indicators.resize(needed, 0.0);
            leaf_indicator_ready.resize(needed, 0);
        }
    };
    auto remember_leaf_indicator = [&](std::int64_t simplex_id, double indicator) {
        ensure_indicator_capacity(simplex_id);
        leaf_indicators[static_cast<size_t>(simplex_id)] = indicator;
        leaf_indicator_ready[static_cast<size_t>(simplex_id)] = 1;
        leaf_heap.push(HeapEntry{indicator, simplex_id});
    };
    auto max_active_indicator = [&]() -> double {
        while (!leaf_heap.empty()) {
            const auto top = leaf_heap.top();
            const size_t index = static_cast<size_t>(top.simplex_id);
            if (
                index < leaf_indicator_ready.size() &&
                leaf_indicator_ready[index] &&
                leaf_indicators[index] == top.error
            ) {
                return top.error;
            }
            leaf_heap.pop();
        }
        return 0.0;
    };
    auto accumulated_error_scalar = [&]() -> double {
        double max_error = 0.0;
        for (const auto &error : total_error_vector) {
            max_error = std::max(max_error, std::abs(error));
        }
        return max_error;
    };

    std::int64_t remaining = options.max_subdivisions;
    std::int64_t initial_evaluator_evals = 0;
    const auto initial_t0 = std::chrono::steady_clock::now();
    for (const auto simplex_id : geometry_->active_simplex_ids_vector()) {
        const auto leaf = build_leaf_contribution(simplex_id);
        for (size_t comp = 0; comp < ncomp_; ++comp) {
            result.estimate[comp] += leaf.preview_value[comp];
            total_error_vector[comp] += leaf.error_vector[comp];
        }
        remember_leaf_indicator(simplex_id, leaf.indicator);
        result.evaluator_evals += leaf.evaluator_evals;
        initial_evaluator_evals += leaf.evaluator_evals;
    }
    const auto initial_t1 = std::chrono::steady_clock::now();
    append_trace_event(
        "density_initial",
        mu,
        preview_depth_,
        static_cast<std::int64_t>(geometry_->n_active()),
        initial_evaluator_evals,
        0,
        0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        std::chrono::duration<double>(initial_t1 - initial_t0).count()
    );

    while (true) {
        double estimate_max = 0.0;
        for (const auto &value : result.estimate) {
            estimate_max = std::max(estimate_max, std::abs(value));
        }

        const double max_indicator = max_active_indicator();
        const double global_error = accumulated_error_scalar();
        const double tolerance = options.density_atol + options.density_rtol * estimate_max;
        if (global_error <= tolerance) {
            result.converged = true;
            break;
        }
        if (remaining == 0) {
            throw std::runtime_error("Adaptive zero-temperature density integration did not converge");
        }

        const auto &active_ids = geometry_->active_simplex_ids_vector();
        std::vector<double> indicators(active_ids.size(), 0.0);
        for (size_t index = 0; index < active_ids.size(); ++index) {
            const auto simplex_id = active_ids[index];
            ensure_indicator_capacity(simplex_id);
            if (leaf_indicator_ready[static_cast<size_t>(simplex_id)]) {
                indicators[index] = leaf_indicators[static_cast<size_t>(simplex_id)];
            }
        }
        const auto marked = bulk_mark(active_ids, indicators, max_indicator, options.bulk_theta);
        if (marked.empty()) {
            break;
        }

        const auto refine_t0 = std::chrono::steady_clock::now();
        const auto evaluator_evals_before = result.evaluator_evals;
        for (const auto parent_id : marked) {
            const auto parent = build_leaf_contribution(parent_id);
            for (size_t comp = 0; comp < ncomp_; ++comp) {
                result.estimate[comp] -= parent.preview_value[comp];
                total_error_vector[comp] -= parent.error_vector[comp];
            }
            result.evaluator_evals += parent.evaluator_evals;
            ensure_indicator_capacity(parent_id);
            leaf_indicator_ready[static_cast<size_t>(parent_id)] = 0;
        }
        const auto batch = geometry_->refine_marked(marked, preview_depth_);
        result.subdivisions += batch.refinements;
        if (remaining > 0) {
            remaining -= batch.refinements;
            if (remaining < 0) {
                throw std::runtime_error("Adaptive zero-temperature density integration did not converge");
            }
        }

        for (const auto child_id : batch.child_ids) {
            const auto leaf = build_leaf_contribution(child_id);
            for (size_t comp = 0; comp < ncomp_; ++comp) {
                result.estimate[comp] += leaf.preview_value[comp];
                total_error_vector[comp] += leaf.error_vector[comp];
            }
            remember_leaf_indicator(child_id, leaf.indicator);
            result.evaluator_evals += leaf.evaluator_evals;
        }
        const auto refine_t1 = std::chrono::steady_clock::now();
        append_trace_event(
            "density_refine",
            mu,
            preview_depth_,
            static_cast<std::int64_t>(geometry_->n_active()),
            result.evaluator_evals - evaluator_evals_before,
            batch.refinements,
            static_cast<std::int64_t>(marked.size()),
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN(),
            std::chrono::duration<double>(refine_t1 - refine_t0).count()
        );
    }

    const auto finalize_t0 = std::chrono::steady_clock::now();
    result.error_vector.assign(ncomp_, 0.0);
    result.error_scalar = 0.0;
    for (size_t comp = 0; comp < ncomp_; ++comp) {
        const double error = std::abs(total_error_vector[comp]);
        result.error_vector[comp] = error;
        result.error_scalar = std::max(result.error_scalar, error);
    }

    result.n_leaves = static_cast<std::int64_t>(geometry_->n_active());
    result.n_leaf_nodes = static_cast<std::int64_t>(geometry_->n_leaf_vertices());
    const auto finalize_t1 = std::chrono::steady_clock::now();
    append_trace_event(
        "density_finalize",
        mu,
        0,
        static_cast<std::int64_t>(geometry_->n_active()),
        0,
        0,
        0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        std::chrono::duration<double>(finalize_t1 - finalize_t0).count()
    );
    return result;
}

}  // namespace meanfi::zero_temp
