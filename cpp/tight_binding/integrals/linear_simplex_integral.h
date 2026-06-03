#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace adaptivesimplex::tight_binding::linear_simplex_integral {

std::pair<double, double> fraction_and_derivative(
    std::span<const double> energies,
    double mu,
    size_t dimension,
    std::span<const double> weights,
    double tol
);

std::vector<double> occupied_moment_fractions(
    std::span<const double> sorted_energies,
    size_t ndim,
    double mu,
    double tol
);

}  // namespace adaptivesimplex::tight_binding::linear_simplex_integral
