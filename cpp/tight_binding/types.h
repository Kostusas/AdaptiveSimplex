#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace adaptivesimplex::tight_binding {

struct ChargeOptions {
    double mu_guess = 0.0;
    double charge_tol = 1e-6;
    double filling_tol = 1e-6;
    double mu_xtol = 1e-6;
    std::int64_t max_mu_iterations = 64;
    std::int64_t max_refinements = -1;
    std::uint32_t preview_depth = 1;
};

struct DensityOptions {
    double density_atol = 1e-6;
    std::int64_t max_refinements = -1;
    std::uint32_t preview_depth = 1;
};

struct ChargeResult {
    double mu = 0.0;
    double charge = 0.0;
    double charge_error = 0.0;
    double dcharge_dmu = 0.0;
    std::int64_t root_iterations = 0;
    std::int64_t charge_integration_calls = 0;
    std::int64_t evaluator_evals = 0;
    std::int64_t refinements = 0;
    std::int64_t n_active_simplices = 0;
    std::int64_t n_active_vertices = 0;
    bool converged = false;
};

struct DensityResult {
    std::vector<std::complex<double>> estimate;
    std::vector<double> error_vector;
    double error_scalar = 0.0;
    std::int64_t evaluator_evals = 0;
    std::int64_t refinements = 0;
    std::int64_t n_active_simplices = 0;
    std::int64_t n_active_vertices = 0;
    bool converged = false;
};

struct Eigensystem {
    std::vector<double> eigenvalues;
    std::vector<std::complex<double>> eigenvectors;
};

}  // namespace adaptivesimplex::tight_binding
