#include "tight_binding/adaptive_simplex.h"
#include "tight_binding/density_components.h"
#include "tight_binding/provider.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <utility>
#include <vector>

int main() {
    namespace tb = adaptivesimplex::tight_binding;
    using complex = std::complex<double>;

    const std::vector<std::int64_t> keys{0, 1, -1};
    const std::vector<complex> matrices{
        complex(0.2, 0.0), complex(1.0, 0.0), complex(1.0, 0.0), complex(-0.2, 0.0),
        complex(0.0, 0.0), complex(0.0, 0.0), complex(1.0, 0.0), complex(0.0, 0.0),
        complex(0.0, 0.0), complex(1.0, 0.0), complex(0.0, 0.0), complex(0.0, 0.0),
    };

    tb::TightBindingProvider provider(1, 2, keys, matrices);
    tb::TightBindingAdaptiveSimplex solver(std::move(provider));

    tb::ChargeOptions charge_options;
    charge_options.mu_guess = 0.0;
    charge_options.charge_tol = 5e-2;
    charge_options.filling_tol = 5e-2;
    charge_options.mu_xtol = 1e-5;
    charge_options.max_mu_iterations = 32;
    charge_options.max_refinements = 128;
    charge_options.preview_depth = 1;

    const auto charge = solver.solve_charge(1.0, charge_options);
    assert(charge.converged);
    assert(std::isfinite(charge.mu));
    assert(std::abs(charge.charge - 1.0) <= charge_options.filling_tol);
    assert(solver.cache_size() > 0);

    adaptivesimplex::charge::Options charge_at_mu_options;
    charge_at_mu_options.atol = 5e-2;
    charge_at_mu_options.max_refinements = 128;
    charge_at_mu_options.preview_depth = 1;
    const auto charge_at_mu = solver.integrate_charge(charge.mu, charge_at_mu_options);
    assert(charge_at_mu.converged);
    assert(std::isfinite(charge_at_mu.value));
    assert(charge_at_mu.error <= charge_at_mu_options.atol);

    const std::vector<double> density_keys{0.0, 1.0};
    const std::vector<std::int64_t> rows{0, 1};
    const std::vector<std::int64_t> cols{0, 1};
    const std::vector<std::int64_t> key_indices{0, 1};
    tb::DensityComponents components(
        1,
        2,
        density_keys,
        2,
        rows,
        cols,
        key_indices
    );

    tb::DensityOptions density_options;
    density_options.density_atol = 2e-1;
    density_options.max_refinements = 128;
    density_options.preview_depth = 1;
    const auto density = solver.integrate_density(charge.mu, components, density_options);
    assert(density.converged);
    assert(density.estimate.size() == 2);
    assert(density.error_vector.size() == 2);
    assert(std::isfinite(density.error_scalar));

    return 0;
}
