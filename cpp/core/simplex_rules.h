#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace adaptivesimplex::core::simplex_rules {

double simplex_volume_from_flat(std::span<const double> points, size_t n_vertices, size_t ndim);

std::pair<double, double> simplex_fraction_and_derivative(
    std::span<const double> energies,
    double mu,
    size_t dimension,
    std::span<const double> weights,
    double tol
);

std::vector<std::vector<double>> occupied_subsimplices_from_flat(
    std::span<const double> simplex_points,
    std::span<const double> energies,
    size_t n_vertices,
    size_t ndim,
    double mu,
    double tol
);

std::vector<double> occupied_linear_moment_fractions(
    std::span<const double> sorted_energies,
    size_t ndim,
    double mu,
    double tol
);

}  // namespace adaptivesimplex::core::simplex_rules
