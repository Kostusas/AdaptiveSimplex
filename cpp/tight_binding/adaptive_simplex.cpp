#include "tight_binding/adaptive_simplex.h"

#include <utility>

namespace adaptivesimplex::tight_binding {

TightBindingAdaptiveSimplex::TightBindingAdaptiveSimplex(
    TightBindingProvider provider,
    std::int64_t root_subcells_per_axis,
    double tol
)
    : geometry_(provider.ndim(), root_subcells_per_axis, tol),
      ndof_(provider.ndof()),
      spectral_bound_(provider.spectral_bound()),
      cache_(std::move(provider)),
      evaluator_(geometry_, cache_, ndof_, spectral_bound_, tol) {}

ChargeResult TightBindingAdaptiveSimplex::solve_charge(
    double filling,
    const ChargeOptions &options
) {
    ChargeIntegrator<Evaluator> charge(geometry_, evaluator_);
    return charge.solve(filling, options);
}

DensityResult TightBindingAdaptiveSimplex::integrate_density(
    double mu,
    const DensityComponents &components,
    const DensityOptions &options
) {
    DensityIntegrator<Evaluator> density(geometry_, evaluator_);
    return density.integrate(mu, components, options);
}

}  // namespace adaptivesimplex::tight_binding
