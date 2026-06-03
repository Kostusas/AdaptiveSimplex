#pragma once

#include "tight_binding/density_components.h"
#include "core/geometry.h"
#include "core/types.h"
#include "tight_binding/types.h"
#include "core/vertex_cache.h"
#include "tight_binding/integrals/linear_simplex_integral.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace adaptivesimplex::tight_binding {

template <class Provider>
class SimplexEvaluator {
public:
    struct DensityEstimate {
        std::vector<std::complex<double>> estimate;
        std::int64_t evaluator_evals = 0;
    };

    SimplexEvaluator(
        core::Geometry &geometry,
        core::VertexCache<Provider> &cache,
        size_t ndof,
        double spectral_bound,
        double tol = 1e-14
    )
        : geometry_(geometry),
          cache_(cache),
          spectral_bound_(spectral_bound),
          tol_(tol),
          ndim_(geometry.ndim()),
          ndof_(ndof) {}

    size_t ndim() const noexcept { return ndim_; }
    size_t ndof() const noexcept { return ndof_; }
    double spectral_bound() const { return spectral_bound_; }

    void evaluate_charge_simplex(
        core::SimplexId simplex_id,
        double mu,
        double &charge,
        double &derivative,
        bool &derivative_exact
    ) {
        std::vector<const Eigensystem *> entries;
        gather_vertex_entries(simplex_id, entries);
        const auto layout = build_simplex_layout(simplex_id, entries);
        const auto occupation = simplex_occupation(mu, layout, entries);
        const size_t n_vertices = entries.size();
        const auto &simplex = geometry_.simplices().simplex(simplex_id);
        const double volume = simplex.volume;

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
                std::span<const double> weights;
                if (ndim_ > 3) {
                    std::fill(simplex_weights.begin(), simplex_weights.end(), 0.0);
                    for (size_t vertex = 0; vertex < n_vertices; ++vertex) {
                        double denom = 1.0;
                        for (size_t other = 0; other < n_vertices; ++other) {
                            if (other != vertex) {
                                denom *= sorted_energies[vertex] - sorted_energies[other];
                            }
                        }
                        simplex_weights[vertex] = 1.0 / denom;
                    }
                    weights = simplex_weights;
                }
                const auto [fraction, dfraction] = linear_simplex_integral::fraction_and_derivative(
                    sorted_energies,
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
            const auto fractions = linear_simplex_integral::occupied_moment_fractions(
                sorted_energies,
                ndim_,
                mu,
                tol_
            );
            charge += volume * std::accumulate(fractions.begin(), fractions.end(), 0.0);
        }
    }

    DensityEstimate evaluate_density_simplex(
        core::SimplexId simplex_id,
        double mu,
        const DensityComponents &components
    ) {
        DensityEstimate result;
        result.estimate.assign(components.component_count(), std::complex<double>(0.0, 0.0));
        if (components.component_count() == 0) {
            return result;
        }

        std::vector<const Eigensystem *> entries;
        gather_vertex_entries(simplex_id, entries);
        const auto layout = build_simplex_layout(simplex_id, entries);
        const auto occupation = simplex_occupation(mu, layout, entries);
        const auto &simplex = geometry_.simplices().simplex(simplex_id);
        const auto &vertex_ids = simplex.vertex_ids;
        const size_t n_vertices = vertex_ids.size();
        const double volume = simplex.volume;

        std::vector<double> weights(n_vertices, 0.0);
        std::vector<double> sorted_energies(n_vertices, 0.0);
        std::vector<double> vertex_band_weights(n_vertices * ndof_, 0.0);
        std::vector<std::complex<double>> phases(components.key_count());
        std::vector<std::complex<double>> beta(components.key_count());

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
                const auto fractions = linear_simplex_integral::occupied_moment_fractions(
                    sorted_energies,
                    ndim_,
                    mu,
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

            compute_vertex_phases(vertex_ids[vertex], components, phases);
            for (size_t band = 0; band < ndof_; ++band) {
                if (band_weights[band] == 0.0) {
                    continue;
                }
                accumulate_vertex_band_pair_major(
                    result.estimate,
                    beta,
                    components,
                    phases.data(),
                    entries[vertex]->eigenvectors.data(),
                    band,
                    band_weights[band]
                );
            }
        }

        return result;
    }

private:
    enum class OccupancyClass : std::uint8_t { Empty, Full, Half, Cut };

    struct BandLayout {
        std::vector<size_t> order;
        bool strictly_ordered = true;
    };

    struct SimplexLayout {
        std::vector<BandLayout> bands;
    };

    struct BandOccupation {
        OccupancyClass classification = OccupancyClass::Empty;
    };

    struct SimplexOccupation {
        std::vector<BandOccupation> bands;
    };

    void gather_vertex_entries(
        core::SimplexId simplex_id,
        std::vector<const Eigensystem *> &entries
    ) {
        const auto &vertex_ids = geometry_.simplices().simplex(simplex_id).vertex_ids;
        entries.resize(vertex_ids.size());
        for (size_t vertex = 0; vertex < vertex_ids.size(); ++vertex) {
            entries[vertex] = &cache_.entry_for_vertex(geometry_, vertex_ids[vertex]);
        }
    }

    SimplexLayout build_simplex_layout(
        core::SimplexId simplex_id,
        const std::vector<const Eigensystem *> &entries
    ) const {
        const size_t n_vertices = geometry_.simplices().simplex(simplex_id).vertex_ids.size();
        SimplexLayout layout;
        layout.bands.resize(ndof_);

        for (size_t band = 0; band < ndof_; ++band) {
            auto &band_layout = layout.bands[band];
            band_layout.order.resize(n_vertices);
            std::iota(band_layout.order.begin(), band_layout.order.end(), 0);
            std::stable_sort(
                band_layout.order.begin(),
                band_layout.order.end(),
                [&](size_t left, size_t right) {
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

        return layout;
    }

    SimplexOccupation simplex_occupation(
        double mu,
        const SimplexLayout &layout,
        const std::vector<const Eigensystem *> &entries
    ) const {
        SimplexOccupation occupation;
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

    void compute_vertex_phases(
        core::VertexId vertex_id,
        const DensityComponents &components,
        std::vector<std::complex<double>> &phases
    ) const {
        phases.resize(components.key_count());
        const auto point = geometry_.vertices().dyadic_vertex(vertex_id).to_point();
        for (size_t key_index = 0; key_index < components.key_count(); ++key_index) {
            double phase_arg = 0.0;
            for (size_t axis = 0; axis < ndim_; ++axis) {
                phase_arg += (2.0 * core::kPi * point[axis] - core::kPi) *
                             components.key_value(key_index, axis);
            }
            phases[key_index] = std::exp(std::complex<double>(0.0, phase_arg));
        }
    }

    void accumulate_vertex_band_pair_major(
        std::vector<std::complex<double>> &out,
        std::vector<std::complex<double>> &beta,
        const DensityComponents &components,
        const std::complex<double> *phases,
        const std::complex<double> *eigenvectors,
        size_t band,
        double scale
    ) const {
        for (size_t key_index = 0; key_index < components.key_count(); ++key_index) {
            beta[key_index] = scale * phases[key_index];
        }

        for (const auto &group : components.pair_groups()) {
            const std::complex<double> projector =
                eigenvectors[band * ndof_ + group.row] *
                std::conj(eigenvectors[band * ndof_ + group.col]);
            for (size_t index = 0; index < group.key_indices.size(); ++index) {
                out[group.component_indices[index]] += beta[group.key_indices[index]] * projector;
            }
        }
    }

    core::Geometry &geometry_;
    core::VertexCache<Provider> &cache_;
    double spectral_bound_ = 0.0;
    double tol_ = 1e-14;
    size_t ndim_ = 0;
    size_t ndof_ = 0;
};

}  // namespace adaptivesimplex::tight_binding
